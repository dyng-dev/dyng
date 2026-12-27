// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file graph.cpp
 * @brief graph<V,E,W> member functions and their explicit instantiations.
 */
#include "core/budget_counters.hpp"
#include "core/drain_on_exception.hpp"
#include "core/resources_access.hpp"
#include "core/staging.hpp"
#include "graph/apply_common.hpp"
#include "graph/apply_host.hpp"
#include "graph/graph_impl.hpp"
#include "graph/instantiate.hpp"
#include "graph/slotted_rows.hpp"
#include "util/allocation.hpp"
#include "util/device_error_flags.hpp"

#include <dyng/config.hpp>
#include <dyng/core/backend.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/profiler.hpp>
#include <dyng/graph/graph.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace dyng {

namespace {

/// Threads for the host-side work (transposition, apply, CSR checks).
int host_threads(const resources& res) {
  return detail::resources_access::host_threads(res);
}

/// Record the placement of a new graph (PLAN Section 4.6 rule 5).
template <typename impl_t>
void set_home(impl_t& impl, const resources& res) {
  impl.home = res.get_backend();
  impl.home_device = res.get_backend() == backend::cuda ? res.device() : -1;
}

void expect_supported_layout(const graph_properties& props) {
  if (props.layout == row_layout::slotted || props.layout == row_layout::slack) {
    throw not_supported_error(detail::concat_message(
        "dyng: a graph with row_layout::", to_string(props.layout),
        " is built by graph::with_capacity() (its rows receive vertex batches); from_edges(), "
        "from_csr() and the empty graph have compact rows"));
  }
  if (props.semantics.as_net_effect) {
    throw not_supported_error(
        "dyng: batch_semantics::net_effect() (vertex batches) needs row_layout::slotted or "
        "row_layout::slack; build the graph with graph::with_capacity()");
  }
  detail::expect_supported_semantics(props);  // e.g. as_sets with upsert: fail here, not at apply
}

/// The device merge of batch_semantics::as_sets: 32-bit vertex ids, graphs of 0.1-0.3's weight
/// types (the float graphs of 0.4 carry weight columns, which the merge does not handle).
template <typename vertex_t, typename weight_t>
inline constexpr bool device_merge_types_v =
    detail::device_set_apply_supported_v<vertex_t> && !std::is_same_v<weight_t, float>;

}  // namespace

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t>::graph(const graph_properties& props) try
    : impl_(std::make_unique<impl_type>()) {
  expect_supported_layout(props);
  DYNG_EXPECTS(props.num_weights >= 0, "graph_properties::num_weights must be >= 0, got ",
               props.num_weights);
  impl_->props = props;
  impl_->host_edges_for_write().row_ptr.assign(1, edge_t{0});
  impl_->host_edges_for_write().num_weights = props.num_weights;
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph (empty graph)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t>::graph(std::unique_ptr<impl_type> impl) noexcept
    : impl_(std::move(impl)) {}

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t>::graph(graph&& other) noexcept = default;

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t>& graph<vertex_t, edge_t, weight_t>::operator=(
    graph&& other) noexcept = default;

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t>::~graph() = default;

template <typename vertex_t, typename edge_t, typename weight_t>
typename graph<vertex_t, edge_t, weight_t>::impl_type& graph<vertex_t, edge_t, weight_t>::impl() {
  DYNG_EXPECTS(impl_ != nullptr, "use of a moved-from graph");
  return *impl_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
const typename graph<vertex_t, edge_t, weight_t>::impl_type&
graph<vertex_t, edge_t, weight_t>::impl() const {
  DYNG_EXPECTS(impl_ != nullptr, "use of a moved-from graph");
  return *impl_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::from_edges(
    const resources& res, edge_list_view<vertex_t, weight_t> edges,
    const graph_properties& props) try {
  expect_supported_layout(props);
  scoped_stage stage(res, "graph.build");
  auto impl = std::make_unique<impl_type>();
  impl->props = props;
  impl->build_threads = host_threads(res);
  set_home(*impl, res);
  // Built on the host on every backend: arrays in device memory are copied once (copy policy).
  const detail::host_input<vertex_t> src(res, edges.src, "graph::from_edges: edge_list_view::src");
  const detail::host_input<vertex_t> dst(res, edges.dst, "graph::from_edges: edge_list_view::dst");
  const detail::host_input<weight_t> weights(res, edges.weights,
                                             "graph::from_edges: edge_list_view::weights");
  edge_list_view<vertex_t, weight_t> host_edges = edges;
  host_edges.src = src.view();
  host_edges.dst = dst.view();
  host_edges.weights = weights.view();
  detail::build_from_edges_host(host_edges, props, impl->host_edges_for_write());
  impl->props.num_weights = impl->num_weights();
  return graph(std::move(impl));
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::from_edges (", edges.num_vertices, " vertices, ",
                                  edges.num_edges(), " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::from_csr(
    const resources& res, csr_view<vertex_t, edge_t, weight_t> csr,
    const graph_properties& props) try {
  expect_supported_layout(props);
  scoped_stage stage(res, "graph.build");
  auto impl = std::make_unique<impl_type>();
  impl->props = props;
  impl->build_threads = host_threads(res);
  set_home(*impl, res);
  // Built on the host on every backend: arrays in device memory are copied once (copy policy).
  const detail::host_input<edge_t> row_ptr(res, csr.row_ptr, "graph::from_csr: csr_view::row_ptr");
  const detail::host_input<vertex_t> col_ind(res, csr.col_ind,
                                             "graph::from_csr: csr_view::col_ind");
  const detail::host_input<weight_t> weights(res, csr.weights,
                                             "graph::from_csr: csr_view::weights");
  csr_view<vertex_t, edge_t, weight_t> host_csr = csr;
  host_csr.row_ptr = row_ptr.view();
  host_csr.col_ind = col_ind.view();
  host_csr.weights = weights.view();
  detail::build_from_csr_host(host_csr, props, impl->host_edges_for_write(), impl->build_threads);
  impl->props.num_weights = impl->num_weights();
  return graph(std::move(impl));
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::from_csr (", csr.num_vertices(), " vertices, ",
                                  csr.num_edges(), " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::from_csr(
    const resources& res, csr_type&& csr, const graph_properties& props) try {
  expect_supported_layout(props);
  scoped_stage stage(res, "graph.build");
  auto impl = std::make_unique<impl_type>();
  impl->props = props;
  impl->build_threads = host_threads(res);
  set_home(*impl, res);
  detail::build_from_csr_host(csr.view(), props, impl->host_edges_for_write(), impl->build_threads,
                              &csr);
  impl->props.num_weights = impl->num_weights();
  return graph(std::move(impl));
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::from_csr (", csr.num_vertices(), " vertices, ",
                                  csr.num_edges(), " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::with_capacity(
    const resources& res, vertex_t vertex_capacity, array_view<const edge_t> row_capacity,
    const graph_properties& props) try {
  detail::expect_slotted_properties(props);
  const detail::drain_on_exception drain(res);  // an upload may be under way
  scoped_stage stage(res, "graph.build");
  auto impl = std::make_unique<impl_type>();
  impl->props = props;
  impl->props.store_transposed = false;  // the rows are symmetric: no in-edges are kept
  impl->build_threads = host_threads(res);
  set_home(*impl, res);
  const detail::host_input<edge_t> capacity(res, row_capacity,
                                            "graph::with_capacity: row_capacity");
  // On CUDA (ADR 0074) the rows are built on the device only (createDeviceGraph): the host keeps
  // the slot ranges and the states, and its slots stay unfilled until something reads them.
  const bool on_device = res.get_backend() == backend::cuda && DYNG_HAS_CUDA &&
                         detail::device_slotted_supported_v<vertex_t>;
  if (props.layout == row_layout::slack) {
    detail::build_slack(static_cast<std::int64_t>(vertex_capacity), capacity.view(),
                        props.num_weights, props, impl->host_edges_for_write(), impl->slotted,
                        !on_device);
  } else {
    detail::build_slotted(static_cast<std::int64_t>(vertex_capacity), capacity.view(),
                          props.num_weights, impl->host_edges_for_write(), impl->slotted,
                          !on_device);
  }
  if constexpr (detail::device_slotted_supported_v<vertex_t>) {
    if (on_device) {
      auto d = std::make_unique<typename impl_type::slotted_device_type>();
      if (props.layout == row_layout::slack) {
        detail::build_device_slack(res, impl->host_storage().row_ptr, impl->slotted.row_limit,
                                   props.num_weights, *d);
      } else {
        detail::build_device_slotted(res, impl->host_storage().row_ptr, props.num_weights, *d);
        res.synchronize();  // the end of the call (@sync); slack rows have waited already
      }
      impl->adopt_slotted_device(std::move(d));
    }
  }
  return graph(std::move(impl));
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::with_capacity (", vertex_capacity, " vertices, ",
                                  row_capacity.size(), " row capacities)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::clone(
    const resources& res) const try {
  auto copy = std::make_unique<impl_type>(impl());
  copy->build_threads = host_threads(res);
  set_home(*copy, res);  // the copy belongs to the backend of `res` (its device copy is rebuilt)
  return graph(std::move(copy));
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::clone (", num_vertices(), " vertices, ", num_edges(),
                                  " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
graph<vertex_t, edge_t, weight_t> graph<vertex_t, edge_t, weight_t>::to_backend(
    const resources& res) const {
  return clone(res);
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph<vertex_t, edge_t, weight_t>::reserve(const resources& res, edge_t edge_capacity) try {
  (void)res;  // the host storage (also of a CUDA graph, whose device copy is rebuilt per state)
  DYNG_EXPECTS(edge_capacity >= 0, "graph::reserve: negative capacity ", edge_capacity);
  auto& state = impl();
  if (state.is_slotted()) {
    // The slots are fixed by with_capacity(); on CUDA the device scratch of a vertex batch of up
    // to edge_capacity edges is sized now (ADR 0074).
    if constexpr (detail::device_slotted_supported_v<vertex_t>) {
      if (state.slotted_on_device(res)) {
        const detail::container_scope container;
        const detail::drain_on_exception drain(res);
        detail::reserve_device_slotted(res, state.slotted_device(res),
                                       static_cast<std::int64_t>(edge_capacity));
        res.synchronize();  // the end of the call (@sync)
      }
    }
    return;
  }
  const auto m = static_cast<std::size_t>(edge_capacity);
  auto& out = state.host_edges_for_write();
  const auto k = static_cast<std::size_t>(out.num_weights);
  out.col_ind.reserve(m);
  out.weights.reserve(m * k);
  if (state.props.store_transposed) {
    state.in_storage().col_ind.reserve(m);
    state.in_storage().weights.reserve(m * k);
  }
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::reserve (", edge_capacity, " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
vertex_t graph<vertex_t, edge_t, weight_t>::num_vertices() const noexcept {
  return impl_ ? impl_->num_vertices() : vertex_t{0};
}

template <typename vertex_t, typename edge_t, typename weight_t>
vertex_t graph<vertex_t, edge_t, weight_t>::num_active_vertices() const noexcept {
  if (!impl_) {
    return vertex_t{0};
  }
  return impl_->is_slotted() ? impl_->slotted.active_vertices : impl_->num_vertices();
}

template <typename vertex_t, typename edge_t, typename weight_t>
edge_t graph<vertex_t, edge_t, weight_t>::num_edges() const noexcept {
  return impl_ ? impl_->num_edges() : edge_t{0};
}

template <typename vertex_t, typename edge_t, typename weight_t>
int graph<vertex_t, edge_t, weight_t>::num_weights() const noexcept {
  return impl_ ? impl_->num_weights() : 0;
}

template <typename vertex_t, typename edge_t, typename weight_t>
const graph_properties& graph<vertex_t, edge_t, weight_t>::properties() const noexcept {
  static const graph_properties moved_from{};
  return impl_ ? impl_->props : moved_from;
}

template <typename vertex_t, typename edge_t, typename weight_t>
bool graph<vertex_t, edge_t, weight_t>::is_directed() const noexcept {
  return properties().directed;
}

template <typename vertex_t, typename edge_t, typename weight_t>
bool graph<vertex_t, edge_t, weight_t>::has_transposed() const noexcept {
  return properties().store_transposed;
}

template <typename vertex_t, typename edge_t, typename weight_t>
memory_space graph<vertex_t, edge_t, weight_t>::space() const noexcept {
  return impl_ && impl_->home == backend::cuda ? memory_space::device : memory_space::host;
}

template <typename vertex_t, typename edge_t, typename weight_t>
std::uint64_t graph<vertex_t, edge_t, weight_t>::version() const noexcept {
  return impl_ ? impl_->version : 0;
}

template <typename vertex_t, typename edge_t, typename weight_t>
typename graph<vertex_t, edge_t, weight_t>::view_type graph<vertex_t, edge_t, weight_t>::view()
    const try {
  const auto& state = impl();
  view_type out;
  out.out = state.host_edges().view();
  if (state.is_slotted()) {
    out.status = host_view(state.slotted.status);
    out.row_end = host_view(state.slotted.row_end);
  }
  if (state.props.store_transposed) {
    out.in = state.in_edges(state.build_threads).view();
  }
  out.has_transposed = state.props.store_transposed;
  out.directed = state.props.directed;
  out.layout = state.props.layout;
  out.version = state.version;
  return out;
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::view (the in-edges of ", num_edges(), " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
apply_summary graph<vertex_t, edge_t, weight_t>::apply(
    const resources& res, const edge_batch_view<vertex_t, weight_t>& batch) {
  const detail::drain_on_exception drain(res);  // an upload may be under way
  // Applied on the host on every backend in this release: device arrays are copied once.
  const detail::host_batch<vertex_t, weight_t> staged(res, batch, "graph::apply");
  apply_summary summary = detail::graph_access::apply(
      res, *this, staged.view(), static_cast<detail::apply_delta<vertex_t>*>(nullptr));
  // A device apply of slotted rows (ADR 0074): one synchronization, then its report.
  detail::graph_access::finish_device_apply(res, *this, summary);
  return summary;
}

template <typename vertex_t, typename edge_t, typename weight_t>
typename graph<vertex_t, edge_t, weight_t>::csr_type graph<vertex_t, edge_t, weight_t>::to_csr(
    const resources& res) const try {
  (void)res;  // the host CSR (downloaded first if a device apply left it stale)
  const auto& state = impl();
  if (state.is_slotted()) {
    csr_type out;
    detail::compact_slotted(state.host_edges(), state.slotted, out);
    return out;
  }
  return state.host_edges();
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::to_csr (", num_edges(), " edges)")

template <typename vertex_t, typename edge_t, typename weight_t>
void graph<vertex_t, edge_t, weight_t>::check_integrity(const resources& res) const try {
  (void)res;  // checks the host storage (downloaded first if a device apply left it stale)
  (void)impl().host_edges();  // settles a pending device apply (which may poison the graph)
  if (impl().is_slotted() && impl().slotted.poisoned) {
    DYNG_FAIL(
        "graph integrity: a vertex batch overflowed a row on the device (its appends past "
        "the end of the row were dropped): the graph is poisoned");
  }
  const std::string violation =
      impl().is_slack()     ? detail::slack_integrity_violation(impl().host_edges(), impl().slotted,
                                                                impl().props.num_weights)
      : impl().is_slotted() ? detail::slotted_integrity_violation(
                                  impl().host_edges(), impl().slotted, impl().props.num_weights)
                            : detail::integrity_violation(impl());
  if (!violation.empty()) {
    DYNG_FAIL("graph integrity: ", violation);
  }
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::check_integrity")

namespace detail {

#if !DYNG_HAS_CUDA
namespace {
[[noreturn]] void throw_no_cuda() {
  throw not_supported_error(
      "dyng: the cuda backend is not built (configure with "
      "DYNG_ENABLE_CUDA=ON)");
}
}  // namespace

template <typename vertex_t, typename edge_t, typename weight_t>
void build_device_graph(const resources& /*res*/, const csr<vertex_t, edge_t, weight_t>& /*host*/,
                        device_graph<vertex_t, edge_t, weight_t>& /*out*/) {
  throw_no_cuda();
}

template <typename vertex_t, typename edge_t, typename weight_t>
void build_device_in_edges(const resources& /*res*/,
                           device_graph<vertex_t, edge_t, weight_t>& /*g*/) {
  throw_no_cuda();
}

template <typename vertex_t, typename edge_t, typename weight_t>
void download_device_graph(const device_graph<vertex_t, edge_t, weight_t>& /*g*/,
                           csr<vertex_t, edge_t, weight_t>& /*host*/) {
  throw_no_cuda();
}

template <typename vertex_t, typename edge_t, typename weight_t>
void apply_set_batch_device(const resources& /*res*/,
                            const device_graph<vertex_t, edge_t, weight_t>& /*base*/,
                            const normalized_batch<vertex_t>& /*normalized*/,
                            device_graph<vertex_t, edge_t, weight_t>& /*next*/) {
  throw_no_cuda();
}

template <typename vertex_t>
const std::uint32_t* upload_normalized_batch(const resources& /*res*/,
                                             const normalized_batch<vertex_t>& /*nb*/) {
  throw_no_cuda();
}
template const std::uint32_t* upload_normalized_batch<std::int32_t>(
    const resources&, const normalized_batch<std::int32_t>&);

template <typename vertex_t, typename edge_t, typename weight_t>
void build_device_slotted(const resources& /*res*/, const std::vector<edge_t>& /*row_ptr*/,
                          int /*num_weights*/,
                          device_slotted<vertex_t, edge_t, weight_t>& /*out*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void build_device_slack(const resources& /*res*/, const std::vector<edge_t>& /*row_ptr*/,
                        const std::vector<edge_t>& /*row_limit*/, int /*num_weights*/,
                        device_slotted<vertex_t, edge_t, weight_t>& /*out*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void upload_device_slotted(const resources& /*res*/,
                           const csr<vertex_t, edge_t, weight_t>& /*slots*/,
                           const std::vector<edge_t>& /*row_end*/,
                           const std::vector<vertex_status>& /*status*/,
                           device_slotted<vertex_t, edge_t, weight_t>& /*out*/,
                           const std::vector<edge_t>* /*row_limit*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void compact_device_slack(const resources& /*res*/,
                          device_slotted<vertex_t, edge_t, weight_t>& /*g*/,
                          csr<vertex_t, edge_t, weight_t>& /*slots*/,
                          slotted_rows<vertex_t, edge_t>& /*rows*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
apply_summary apply_vertex_batch_slack_device(const resources& /*res*/,
                                              device_slotted<vertex_t, edge_t, weight_t>& /*g*/,
                                              csr<vertex_t, edge_t, weight_t>& /*slots*/,
                                              slotted_rows<vertex_t, edge_t>& /*rows*/,
                                              const edge_batch_view<vertex_t, weight_t>& /*batch*/,
                                              const normalized_batch<vertex_t>& /*normalized*/,
                                              apply_delta<vertex_t>* /*delta*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void reserve_device_slotted(const resources& /*res*/,
                            device_slotted<vertex_t, edge_t, weight_t>& /*g*/,
                            std::int64_t /*max_edges*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void upload_vertex_batch(const resources& /*res*/,
                         device_slotted<vertex_t, edge_t, weight_t>& /*g*/,
                         const edge_batch_view<vertex_t, weight_t>& /*batch*/,
                         const normalized_batch<vertex_t>& /*normalized*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void apply_vertex_batch_device(const resources& /*res*/,
                               device_slotted<vertex_t, edge_t, weight_t>& /*g*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
device_slotted_settled settle_device_slotted(
    const device_slotted<vertex_t, edge_t, weight_t>& /*g*/) {
  throw_no_cuda();
}
template <typename vertex_t, typename edge_t, typename weight_t>
void download_device_slotted(const device_slotted<vertex_t, edge_t, weight_t>& /*g*/,
                             csr<vertex_t, edge_t, weight_t>& /*slots*/,
                             std::vector<edge_t>& /*row_end*/) {
  throw_no_cuda();
}
#define DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(V, E, W)                                             \
  template void build_device_slotted<V, E, W>(const resources&, const std::vector<E>&, int,        \
                                              device_slotted<V, E, W>&);                           \
  template void upload_device_slotted<V, E, W>(                                                    \
      const resources&, const csr<V, E, W>&, const std::vector<E>&,                                \
      const std::vector<vertex_status>&, device_slotted<V, E, W>&, const std::vector<E>*);         \
  template void build_device_slack<V, E, W>(const resources&, const std::vector<E>&,               \
                                            const std::vector<E>&, int, device_slotted<V, E, W>&); \
  template apply_summary apply_vertex_batch_slack_device<V, E, W>(                                 \
      const resources&, device_slotted<V, E, W>&, csr<V, E, W>&, slotted_rows<V, E>&,              \
      const edge_batch_view<V, W>&, const normalized_batch<V>&, apply_delta<V>*);                  \
  template void compact_device_slack<V, E, W>(const resources&, device_slotted<V, E, W>&,          \
                                              csr<V, E, W>&, slotted_rows<V, E>&);                 \
  template void reserve_device_slotted<V, E, W>(const resources&, device_slotted<V, E, W>&,        \
                                                std::int64_t);                                     \
  template void upload_vertex_batch<V, E, W>(const resources&, device_slotted<V, E, W>&,           \
                                             const edge_batch_view<V, W>&,                         \
                                             const normalized_batch<V>&);                          \
  template void apply_vertex_batch_device<V, E, W>(const resources&, device_slotted<V, E, W>&);    \
  template device_slotted_settled settle_device_slotted<V, E, W>(const device_slotted<V, E, W>&);  \
  template void download_device_slotted<V, E, W>(const device_slotted<V, E, W>&, csr<V, E, W>&,    \
                                                 std::vector<E>&);
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int32_t, std::int32_t)
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int64_t, std::int32_t)
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int32_t, ::dyng::unweighted)
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int64_t, ::dyng::unweighted)
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int32_t, float)
DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS(std::int32_t, std::int64_t, float)
#undef DYNG_INSTANTIATE_DEVICE_SLOTTED_STUBS
#endif

std::uint64_t next_graph_state_id() noexcept {
  // Starts at 1, so the 0 of a moved-from graph or result never matches.
  static std::atomic<std::uint64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}

template <typename vertex_t, typename edge_t, typename weight_t>
apply_summary graph_access::apply(const resources& res, graph<vertex_t, edge_t, weight_t>& g,
                                  const edge_batch_view<vertex_t, weight_t>& batch,
                                  apply_delta<vertex_t>* delta,
                                  const normalized_batch<vertex_t>* normalized) try {
  auto& state = g.impl();
  scoped_stage stage(res, "graph.apply");
  if (state.is_slotted()) {
    // Vertex batches on slotted rows (ADR 0069): Step 0 (once per update: run_update passes it),
    // then the in-place host apply, which cannot fail once Step 0 passed.
    normalized_batch<vertex_t> local;
    if (normalized == nullptr || !normalized->vertex_step ||
        normalized->state_id != state.state_id) {
      normalize(res, g, batch, local);
      normalized = &local;
    }
    if constexpr (device_slotted_supported_v<vertex_t>) {
      if (state.slotted_on_device(res)) {
        // The device apply (ADR 0074): the rows change on the device (Step 0 uploaded the batch),
        // the states on both sides; the report is settled after the next synchronization.
        auto& dev = state.slotted_device(res);
        if (!dev.batch_current) {
          upload_vertex_batch(res, dev, batch, *normalized);
        }
        apply_summary summary;
        if (state.is_slack()) {
          // ADR 0103: the layout step on the host mirror and the device, then the appends.
          summary = apply_vertex_batch_slack_device(res, dev, state.host_storage_for_write(),
                                                    state.slotted, batch, *normalized, delta);
        } else {
          apply_vertex_batch_device(res, dev);
          summary =
              apply_vertex_states_host(state.slotted, batch.delete_vertices, *normalized, delta);
        }
        if (delta != nullptr) {
          delta->num_weights = state.num_weights();
        }
        summary.num_vertices_after = g.num_vertices();
        state.mark_slotted_host_stale();
        ++state.version;
        state.state_id = next_graph_state_id();
        return summary;
      }
    }
    const apply_summary summary =
        state.is_slack() ? apply_vertex_batch_slack_host(state.host_edges_for_write(),
                                                         state.slotted, batch, *normalized, delta)
                         : apply_vertex_batch_host(state.host_edges_for_write(), state.slotted,
                                                   batch, *normalized, delta);
    state.drop_slotted_device();  // the host rows changed: uploaded again on first device use
    ++state.version;
    state.state_id = next_graph_state_id();
    return summary;
  }
  if constexpr (device_merge_types_v<vertex_t, weight_t>) {
    // A resident CUDA graph under set semantics without weight columns: merge the batch on the
    // device and keep the graph there (CycleEnumeration-GPU's build_next_rows_kernel; ADR 0020).
    if (state.home == backend::cuda && res.get_backend() == backend::cuda &&
        res.device() == state.home_device && state.has_device_edges() &&
        state.props.semantics.as_sets && state.num_weights() == 0) {
      expect_compact_layout(state.props, "graph::apply (the device merge)");
      normalized_batch<vertex_t> local;
      if (normalized == nullptr) {
        normalize(res, g, batch, local);
        normalized = &local;
      }
      auto next = std::make_unique<device_graph<vertex_t, edge_t, weight_t>>();
      apply_set_batch_device(res, state.device_edges(res, false), *normalized, *next);
      if (delta != nullptr) {
        fill_set_delta(*normalized, *delta);
      }
      state.replace_device_edges(res, std::move(next));
      ++state.version;
      state.state_id = next_graph_state_id();
      return normalized->summary;
    }
  }
  csr<vertex_t, edge_t, weight_t> updated;
  const apply_summary summary = apply_batch_host(state.host_edges(), batch, state.props, updated,
                                                 delta, host_threads(res), normalized);
  state.host_edges_for_write() = std::move(updated);
  state.drop_in_edges();  // rebuilt on first use (graph_access::view, graph::view)
  // Uploaded again on first use (graph_access::device). The copy of G_t is released on the stream
  // of `res`, after what this call queued there (ADR 0120).
  state.drop_device_edges(res);
  ++state.version;
  state.state_id = next_graph_state_id();
  return summary;
}
DYNG_TRANSLATE_ALLOCATION_FAILURE("graph::apply (", g.num_vertices(), " vertices, ", g.num_edges(),
                                  " edges; batch of ", batch.num_insertions(), " insertions, ",
                                  batch.num_deletions(), " deletions)")

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::normalize(const resources& res, const graph<vertex_t, edge_t, weight_t>& g,
                             const edge_batch_view<vertex_t, weight_t>& batch,
                             normalized_batch<vertex_t>& out) {
  const auto& state = g.impl();
  if (state.props.semantics.as_net_effect) {
    if (state.is_slotted()) {
      (void)state.settle_slotted();  // a device apply not settled yet may poison the graph
    }
    if (state.is_slotted() && state.slotted.poisoned) {
      // On every resources, and in a clone or a moved copy too (the flag is host state).
      throw capacity_error(
          "dyng: graph::apply: an earlier vertex batch overflowed a row of this graph on the "
          "device (its appends past the end of the row were dropped); the graph is poisoned: "
          "build it again");
    }
    if constexpr (device_slotted_supported_v<vertex_t>) {
      if (state.is_slotted() && state.slotted_on_device(res)) {
        // ADR 0074: Step 0 on the host without the capacity check (the device records an
        // overflow), then the batch to the device, before any participant reads G_t there.
        auto& dev = state.slotted_device(res);
        dev.batch_current = false;
        if (state.is_slack()) {
          // The host mirror of the row starts, limits and ends is current (ADR 0103).
          normalize_vertex_batch_slack(state.host_storage(), state.slotted, batch, out);
        } else {
          normalize_vertex_batch(state.host_storage(), state.slotted, batch, out, false);
        }
        out.state_id = state.state_id;
        upload_vertex_batch(res, dev, batch, out);
        return;
      }
    }
    if (state.is_slack()) {
      normalize_vertex_batch_slack(state.host_edges(), state.slotted, batch, out);
    } else {
      normalize_vertex_batch(state.host_edges(), state.slotted, batch, out);
    }
    out.state_id = state.state_id;
    return;
  }
  if constexpr (device_merge_types_v<vertex_t, weight_t>) {
    if (!state.host_current() && state.home == backend::cuda &&
        res.get_backend() == backend::cuda && res.device() == state.home_device &&
        state.has_device_edges()) {
      normalize_set_batch_device(res, state.device_edges(res, false), batch, state.props, out);
      out.state_id = state.state_id;
      return;
    }
  }
  normalize_set_batch(state.host_edges(), batch, state.props, out);
  out.state_id = state.state_id;
}

template <typename vertex_t, typename edge_t, typename weight_t>
graph_impl<vertex_t, edge_t, weight_t>::graph_impl(const graph_impl& other)
    : props(other.props),
      version(other.version),
      state_id(other.state_id),
      build_threads(other.build_threads),
      home(other.home),
      home_device(other.home_device),
      slotted((static_cast<void>(other.host_edges()), other.slotted)),  // after the download
      out_(other.host_edges()) {
  const std::lock_guard<std::mutex> lock(other.in_mutex_);
  if (other.in_built_.load(std::memory_order_acquire)) {
    in_ = other.in_;
    in_built_.store(true, std::memory_order_release);
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
const typename graph_impl<vertex_t, edge_t, weight_t>::csr_type&
graph_impl<vertex_t, edge_t, weight_t>::in_edges(int threads) const {
  if (!in_built_.load(std::memory_order_acquire)) {
    const std::lock_guard<std::mutex> lock(in_mutex_);
    if (!in_built_.load(std::memory_order_relaxed)) {
      transpose_host(host_edges(), in_, threads);
      in_built_.store(true, std::memory_order_release);
    }
  }
  return in_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_impl<vertex_t, edge_t, weight_t>::drop_in_edges() noexcept {
  in_built_.store(false, std::memory_order_release);
  in_ = csr_type();
}

template <typename vertex_t, typename edge_t, typename weight_t>
const typename graph_impl<vertex_t, edge_t, weight_t>::device_type&
graph_impl<vertex_t, edge_t, weight_t>::device_edges(const resources& res, bool in_edges) const {
  expect_compact_layout(props, "the device copy of a graph (graph.upload)");  // ADR 0070
  if (!device_built_.load(std::memory_order_acquire) ||
      (in_edges && !device_in_built_.load(std::memory_order_acquire))) {
    const std::lock_guard<std::mutex> lock(device_mutex_);
    const container_scope container;  // the graph's own work (budgets, I9)
    if (!device_built_.load(std::memory_order_relaxed)) {
      scoped_stage stage(res, "graph.upload");
      auto built = std::make_unique<device_type>();
      build_device_graph(res, host_edges(), *built);
      // Complete before any stream reads it (read-only calls may run concurrently on other
      // streams; MOSP-CUDA's uploadDeviceGraph ends with a synchronization as well).
      res.synchronize();
      device_ = std::move(built);
      device_built_.store(true, std::memory_order_release);
    }
    if (in_edges && !device_in_built_.load(std::memory_order_relaxed)) {
      scoped_stage stage(res, "graph.transpose_device");
      build_device_in_edges(res, *device_);
      res.synchronize();
      device_in_built_.store(true, std::memory_order_release);
    }
  }
  return *device_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_impl<vertex_t, edge_t, weight_t>::release_device_on(const resources& res) noexcept {
  // ADR 0120: a call that drops G_t's copy may have queued work that reads it on its own stream
  // (cycle_count's delete phase, before the commit); released on the streams the copy was built
  // on, the memory could return to the pool before that work ran.
  if (device_ != nullptr && res.get_backend() == backend::cuda && res.device() == device_->device) {
    device_->release_on(res.stream());
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_impl<vertex_t, edge_t, weight_t>::drop_device_edges(const resources& res) noexcept {
  device_built_.store(false, std::memory_order_release);
  device_in_built_.store(false, std::memory_order_release);
  release_device_on(res);
  device_.reset();
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_impl<vertex_t, edge_t, weight_t>::replace_device_edges(
    const resources& res, std::unique_ptr<device_type> next) noexcept {
  host_current_.store(false, std::memory_order_release);
  drop_in_edges();
  release_device_on(res);
  device_ = std::move(next);
  device_in_built_.store(device_->has_in_edges, std::memory_order_release);
  device_built_.store(true, std::memory_order_release);
}

template <typename vertex_t, typename edge_t, typename weight_t>
const typename graph_impl<vertex_t, edge_t, weight_t>::csr_type&
graph_impl<vertex_t, edge_t, weight_t>::host_edges() const {
  if (!host_current_.load(std::memory_order_acquire)) {
    const std::lock_guard<std::mutex> lock(host_mutex_);
    if (!host_current_.load(std::memory_order_relaxed)) {
      const container_scope container;  // the graph's own work (budgets, I9)
      if (is_slotted()) {
        if constexpr (device_slotted_supported_v<vertex_t>) {
          download_device_slotted(*slotted_device_, out_, slotted.row_end);
          (void)settle_slotted();  // the download synchronized the stream of the apply
        }
      } else {
        download_device_graph(*device_, out_);
      }
      host_current_.store(true, std::memory_order_release);
    }
  }
  return out_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
vertex_t graph_impl<vertex_t, edge_t, weight_t>::num_vertices() const noexcept {
  if (is_slotted()) {
    return out_.num_vertices();  // the slot ranges stay current on the host (ADR 0074)
  }
  return host_current_.load(std::memory_order_acquire) ? out_.num_vertices()
                                                       : device_->num_vertices;
}

template <typename vertex_t, typename edge_t, typename weight_t>
edge_t graph_impl<vertex_t, edge_t, weight_t>::num_edges() const noexcept {
  if (is_slotted()) {
    return slotted.live_entries;
  }
  return host_current_.load(std::memory_order_acquire) ? out_.num_edges() : device_->num_edges;
}

template <typename vertex_t, typename edge_t, typename weight_t>
bool graph_impl<vertex_t, edge_t, weight_t>::slotted_on_device(
    const resources& res) const noexcept {
  return is_slotted() && device_slotted_supported_v<vertex_t> && home == backend::cuda &&
         res.get_backend() == backend::cuda && res.device() == home_device;
}

template <typename vertex_t, typename edge_t, typename weight_t>
typename graph_impl<vertex_t, edge_t, weight_t>::slotted_device_type&
graph_impl<vertex_t, edge_t, weight_t>::slotted_device(const resources& res) const {
  if (slotted_device_ == nullptr) {
    const std::lock_guard<std::mutex> lock(slotted_device_mutex_);
    if (slotted_device_ == nullptr) {
      if constexpr (device_slotted_supported_v<vertex_t>) {
        const container_scope container;  // the graph's own work (budgets, I9)
        scoped_stage stage(res, "graph.upload");
        auto d = std::make_unique<slotted_device_type>();
        upload_device_slotted(res, host_edges(), slotted.row_end, slotted.status, *d,
                              is_slack() ? &slotted.row_limit : nullptr);
        slotted_device_ = std::move(d);
      } else {
        DYNG_FAIL("graph: slotted rows on the device need 32-bit vertex ids");
      }
    }
  }
  return *slotted_device_;
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_impl<vertex_t, edge_t, weight_t>::adopt_slotted_device(
    std::unique_ptr<slotted_device_type> d) noexcept {
  slotted_device_ = std::move(d);
  host_current_.store(false, std::memory_order_release);
}

template <typename vertex_t, typename edge_t, typename weight_t>
device_slotted_settled graph_impl<vertex_t, edge_t, weight_t>::settle_slotted() const {
  device_slotted_settled s;
  if constexpr (device_slotted_supported_v<vertex_t>) {
    if (slotted_device_ == nullptr) {
      return s;
    }
    if (!slotted_device_->pending) {
      // Settled already: by an earlier participant of the same dyng::update() (every one reads
      // the apply's counts), or nothing was applied since the graph was built (all zero).
      return slotted_device_->last_settled;
    }
    s = settle_device_slotted(*slotted_device_);
    slotted.live_entries = static_cast<edge_t>(static_cast<std::int64_t>(slotted.live_entries) +
                                               s.appended - s.removed);
    if (s.error_bits != 0) {
      slotted.poisoned = true;
    }
    slotted_device_->last_settled = s;
  }
  return s;
}

namespace {

/// The message of a device apply's recorded error.
std::string describe_settled(const device_slotted_settled& s) {
  std::string out;
  if (s.overflow_row >= 0) {
    out =
        concat_message("a vertex batch appends more entries to the row of vertex ", s.overflow_row,
                       " than it has slots: an edge was delivered twice, or is not an edge of "
                       "the graph the capacities were made for (graph::with_capacity); the "
                       "appends past the end of the row were dropped and the graph is poisoned");
  } else if (s.reinserted >= 0) {
    out = concat_message("inserted vertex ", s.reinserted,
                         " was inserted before (vertex ids are single-use); the graph is poisoned");
  } else if (s.bad_endpoint >= 0) {
    out = concat_message("inserted edge ", s.bad_endpoint,
                         " has an endpoint out of range; the graph is poisoned");
  }
  return out;
}

}  // namespace

template <typename vertex_t, typename edge_t, typename weight_t>
device_slotted_settled graph_access::settle_device_apply(const graph<vertex_t, edge_t, weight_t>& g,
                                                         std::string& detail) {
  const device_slotted_settled s = g.impl().settle_slotted();
  detail = describe_settled(s);
  return s;
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::finish_device_apply(const resources& res,
                                       const graph<vertex_t, edge_t, weight_t>& g,
                                       apply_summary& summary) {
  const auto& state = g.impl();
  if (!state.is_slotted() || !state.has_slotted_device()) {
    return;
  }
  if constexpr (device_slotted_supported_v<vertex_t>) {
    const auto& dev = state.slotted_device(res);
    if (!dev.pending) {
      return;
    }
    res.synchronize();
    std::string detail;
    const device_slotted_settled s = settle_device_apply(g, detail);
    summary.inserted_edges = s.appended;
    summary.dropped_insertions = s.dropped;
    if (s.error_bits != 0) {
      throw_device_errors(s.error_bits, "graph::apply", detail);
    }
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
const device_slotted<vertex_t, edge_t, weight_t>& graph_access::slotted_device(
    const resources& res, const graph<vertex_t, edge_t, weight_t>& g) {
  const auto& state = g.impl();
  DYNG_EXPECTS(state.slotted_on_device(res),
               "graph (slotted device copy): the rows of this graph are not on the device of "
               "these resources");
  return state.slotted_device(res);
}

void expect_compact_layout(const graph_properties& props, std::string_view consumer) {
  if (props.layout == row_layout::compact) {
    return;
  }
  throw not_supported_error(concat_message(
      "dyng: ", consumer,
      " reads graphs with row_layout::compact only; this graph has row_layout::",
      to_string(props.layout),
      " (its rows serve label_propagation's vertex batches). Copy its edges into a compact graph: "
      "graph::from_csr(res, g.to_csr(res).view(), props) with props = g.properties(), "
      "props.layout = row_layout::compact and props.semantics = "
      "batch_semantics::upsert_last_wins() (or the consumer's: net_effect() needs slotted rows); "
      "g's row_order::append and multi_edges::allow, kept in props, keep every entry in slot "
      "order"));
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::expect_placement(const resources& res,
                                    const graph<vertex_t, edge_t, weight_t>& g, const char* what) {
  expect_placement_any_layout(res, g, what);
  expect_compact_layout(g.impl().props, what);  // AD11: the compact-only guard (ADR 0070)
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::compact_slack(const resources& res, graph<vertex_t, edge_t, weight_t>& g) {
  auto& state = g.impl();
  DYNG_EXPECTS(state.is_slack(), "graph_access::compact_slack: the rows are not slack rows");
  if constexpr (device_slotted_supported_v<vertex_t>) {
    if (state.slotted_on_device(res)) {
      (void)state.host_edges();  // settles a pending apply (one synchronization)
      compact_device_slack(res, state.slotted_device(res), state.host_storage_for_write(),
                           state.slotted);
      state.mark_slotted_host_stale();
      return;
    }
  }
  compact_slack_host(state.host_edges_for_write(), state.slotted);
  state.drop_slotted_device();
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::expect_placement_any_layout(const resources& res,
                                               const graph<vertex_t, edge_t, weight_t>& g,
                                               const char* what) {
  const auto& state = g.impl();
  const backend b = res.get_backend();
  if (b == backend::cuda) {
    DYNG_EXPECTS(state.home == backend::cuda && state.home_device == res.device(), what,
                 ": the graph was built for ", to_string(state.home),
                 state.home == backend::cuda ? " on CUDA device " : "",
                 state.home == backend::cuda ? std::to_string(state.home_device) : std::string(),
                 " but the resources are cuda on device ", res.device(),
                 "; build the graph with these resources or move it with g.to_backend(res)");
  } else {
    DYNG_EXPECTS(state.home != backend::cuda, what, ": the graph is resident on CUDA device ",
                 state.home_device, " but the resources are ", to_string(b),
                 "; move it with g.to_backend(res)");
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
const device_graph<vertex_t, edge_t, weight_t>& graph_access::device(
    const resources& res, const graph<vertex_t, edge_t, weight_t>& g) {
  expect_placement(res, g, "graph (device copy)");
  return g.impl().device_edges(res);
}

template <typename vertex_t, typename edge_t, typename weight_t>
const device_graph<vertex_t, edge_t, weight_t>& graph_access::device_out(
    const resources& res, const graph<vertex_t, edge_t, weight_t>& g) {
  expect_placement(res, g, "graph (device copy)");
  return g.impl().device_edges(res, false);
}

template <typename vertex_t, typename edge_t, typename weight_t>
void graph_access::prepare(const resources& res, const graph<vertex_t, edge_t, weight_t>& g) {
  if (res.get_backend() == backend::cuda) {
    (void)device(res, g);
  } else {
    (void)view(res, g);
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
graph_view<vertex_t, edge_t, weight_t> graph_access::view(
    const resources& res, const graph<vertex_t, edge_t, weight_t>& g) {
  const auto& state = g.impl();
  if (state.props.store_transposed && !state.has_in_edges()) {
    scoped_stage stage(res, "graph.transpose");
    (void)state.in_edges(host_threads(res));
  }
  return g.view();
}

}  // namespace detail

#define DYNG_INSTANTIATE_GRAPH(V, E, W)                                                           \
  template class detail::graph_impl<V, E, W>;                                                     \
  template graph_view<V, E, W> detail::graph_access::view<V, E, W>(const resources&,              \
                                                                   const graph<V, E, W>&);        \
  template const detail::device_graph<V, E, W>& detail::graph_access::device<V, E, W>(            \
      const resources&, const graph<V, E, W>&);                                                   \
  template const detail::device_graph<V, E, W>& detail::graph_access::device_out<V, E, W>(        \
      const resources&, const graph<V, E, W>&);                                                   \
  template void detail::graph_access::prepare<V, E, W>(const resources&, const graph<V, E, W>&);  \
  template void detail::graph_access::normalize<V, E, W>(const resources&, const graph<V, E, W>&, \
                                                         const edge_batch_view<V, W>&,            \
                                                         detail::normalized_batch<V>&);           \
  template void detail::graph_access::expect_placement<V, E, W>(                                  \
      const resources&, const graph<V, E, W>&, const char*);                                      \
  template void detail::graph_access::expect_placement_any_layout<V, E, W>(                       \
      const resources&, const graph<V, E, W>&, const char*);                                      \
  template class graph<V, E, W>;                                                                  \
  template apply_summary detail::graph_access::apply<V, E, W>(                                    \
      const resources&, graph<V, E, W>&, const edge_batch_view<V, W>&, detail::apply_delta<V>*,   \
      const detail::normalized_batch<V>*);                                                        \
  template void detail::graph_access::compact_slack<V, E, W>(const resources&, graph<V, E, W>&);  \
  template void detail::graph_access::finish_device_apply<V, E, W>(                               \
      const resources&, const graph<V, E, W>&, apply_summary&);                                   \
  template detail::device_slotted_settled detail::graph_access::settle_device_apply<V, E, W>(     \
      const graph<V, E, W>&, std::string&);                                                       \
  template const detail::device_slotted<V, E, W>& detail::graph_access::slotted_device<V, E, W>(  \
      const resources&, const graph<V, E, W>&);
DYNG_FOR_EACH_GRAPH_TYPE(DYNG_INSTANTIATE_GRAPH)
DYNG_FOR_EACH_UNWEIGHTED_GRAPH_TYPE(DYNG_INSTANTIATE_GRAPH)
DYNG_FOR_EACH_FLOAT_GRAPH_TYPE(DYNG_INSTANTIATE_GRAPH)
#undef DYNG_INSTANTIATE_GRAPH

}  // namespace dyng
