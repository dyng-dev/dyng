// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file code_start.cpp
 * @brief The start of the ordinary code of libdyng on a cache line.
 *
 * The linker lays out the code of a shared library in this order: the entries for calls through
 * the dynamic linker (.plt), the cold parts of all objects (.text.unlikely), their start-up code
 * (.text.startup), and then the ordinary code, object after object in the order of the link. One
 * more engine brings some of the first three, so it moves the ordinary code of every other object,
 * by any multiple of 16 bytes. The speed of a tight loop depends on where its instructions lie in
 * a cache line.
 *
 * This object is the first of the link and holds no code. It asks for an ordinary code section on
 * a 64-byte boundary, so what the linker puts in front no longer changes the place of the code
 * behind it within a cache line. Code behind an object that changes its size still moves. The test
 * code_start looks at the finished library. A static library does not need this object: the
 * program that links it decides the layout.
 */

#if defined(__ELF__) && defined(__GNUC__)
asm(".text\n\t.balign 64\ndyng_code_start:\n");
#endif
