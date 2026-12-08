#!/usr/bin/env python3
# Copyright (c) the JPEG XL Project Authors. All rights reserved.
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

import sys
import math

n = int(sys.argv[1])

assert n > 1
assert n <= 256
assert n & (n - 1) == 0

print(
    """\
// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.
"""
)

print("#![allow(unused)]")
print("#![allow(clippy::type_complexity)]")
print("#![allow(clippy::erasing_op)]")
print("#![allow(clippy::identity_op)]")

print("use jxl_simd::{F32SimdVec, FixedStridedF32Mut, SimdDescriptor};")
print()
print("use crate::*;")

print()

variables = list(range(n))

next_var = n


def next():
    global next_var
    next_var += 1
    return next_var - 1


def wc_multiplier(i, N):
    return 1.0 / (2 * math.cos((i + 0.5) * math.pi / N))


def forward_even_odd(variables):
    n = len(variables)
    ret = [0] * len(variables)
    for i in range(n // 2):
        ret[i] = variables[2 * i]
    for i in range(n // 2, n):
        ret[i] = variables[2 * (i - n // 2) + 1]
    return ret


def b_transpose(variables):
    n = len(variables)
    ret = [0] * len(variables)
    for i in range(1, n):
        ret[i] = next()
        print("let mut v%d = v%d + v%d;" % (ret[i], variables[i - 1], variables[i]))
    ret[0] = next()
    print(
        "let mut v%d = v%d * D::F32Vec::splat(d, std::f32::consts::SQRT_2);"
        % (ret[0], variables[0])
    )
    return ret


def multiply_and_add(variables):
    n = len(variables)
    ret = [0] * len(variables)
    for i in range(n // 2):
        print("let mul = D::F32Vec::splat(d, %.16f);" % wc_multiplier(i, n))
        ret[i] = next()
        print(
            "let mut v%d = v%d.mul_add(mul, v%d);"
            % (ret[i], variables[n // 2 + i], variables[i])
        )
        ret[n - i - 1] = next()
        print(
            "let mut v%d = v%d.neg_mul_add(mul, v%d);"
            % (ret[n - i - 1], variables[n // 2 + i], variables[i])
        )
    return ret


def call_idct(variables):
    n = len(variables)
    print("(")
    for i in variables:
        print("v%d," % i)
    print(") = idct_%d(d," % n)
    for i in variables:
        print("v%d," % i)
    print(");")


def d_call_idct(variables):
    print("d.call(#[inline(always)] |_| {")
    call_idct(variables)
    print("});")


def idct(variables):
    n = len(variables)
    ret = [0] * n
    if n == 2:
        ret[0] = next()
        print("let mut v%d = v%d + v%d;" % (ret[0], variables[0], variables[1]))
        ret[1] = next()
        print("let mut v%d = v%d - v%d;" % (ret[1], variables[0], variables[1]))
    elif n == 4:
        ret = forward_even_odd(variables)
        first_half = idct(ret[:2])
        second_half = idct(b_transpose(ret[2:]))
        ret = multiply_and_add(first_half + second_half)
    else:
        m = n // 2
        q = n // 4
        even = idct([variables[2 * k] for k in range(m)])
        u_in = [0] * q
        v_in = [0] * q
        u_in[0] = next()
        print(
            "let mut v%d = v%d * D::F32Vec::splat(d, std::f32::consts::SQRT_2);"
            % (u_in[0], variables[1])
        )
        v_in[0] = next()
        print(
            "let mut v%d = v%d * D::F32Vec::splat(d, std::f32::consts::SQRT_2);"
            % (v_in[0], variables[n - 1])
        )
        for j in range(1, q):
            u_in[j] = next()
            print(
                "let mut v%d = v%d + v%d;"
                % (u_in[j], variables[4 * j - 1], variables[4 * j + 1])
            )
            v_in[q - j] = next()
            print(
                "let mut v%d = v%d - v%d;"
                % (v_in[q - j], variables[4 * j - 1], variables[4 * j + 1])
            )
        u = idct(u_in)
        v = idct(v_in)
        for i in range(q):
            theta = (i + 0.5) * math.pi / n
            print("let t = D::F32Vec::splat(d, %.16f);" % math.tan(theta))
            print("let c = D::F32Vec::splat(d, %.16f);" % math.cos(theta))
            p = next()
            q_var = next()
            if i % 2 == 0:
                print("let mut v%d = v%d.mul_add(t, v%d);" % (p, v[i], u[i]))
                print("let mut v%d = v%d.neg_mul_add(t, v%d);" % (q_var, u[i], v[i]))
            else:
                print("let mut v%d = v%d.neg_mul_add(t, v%d);" % (p, v[i], u[i]))
                print("let mut v%d = v%d.mul_add(t, v%d);" % (q_var, u[i], v[i]))
            ret[i] = next()
            print("let mut v%d = v%d.mul_add(c, v%d);" % (ret[i], p, even[i]))
            ret[n - 1 - i] = next()
            print("let mut v%d = v%d.neg_mul_add(c, v%d);" % (ret[n - 1 - i], p, even[i]))
            ret[m - 1 - i] = next()
            ret[m + i] = next()
            if i % 2 == 0:
                print(
                    "let mut v%d = v%d.neg_mul_add(c, v%d);"
                    % (ret[m - 1 - i], q_var, even[m - 1 - i])
                )
                print(
                    "let mut v%d = v%d.mul_add(c, v%d);"
                    % (ret[m + i], q_var, even[m - 1 - i])
                )
            else:
                print(
                    "let mut v%d = v%d.mul_add(c, v%d);"
                    % (ret[m - 1 - i], q_var, even[m - 1 - i])
                )
                print(
                    "let mut v%d = v%d.neg_mul_add(c, v%d);"
                    % (ret[m + i], q_var, even[m - 1 - i])
                )

    return ret


def emit_split_idct(n, load_expr, store_stmt):
    m = n // 2
    q = n // 4
    print("let (")
    for k in range(m):
        print("e%d," % k)
    print(") = idct_%d(d," % m)
    for k in range(m):
        print("%s," % load_expr(2 * k))
    print(");")
    print("let sqrt2 = D::F32Vec::splat(d, std::f32::consts::SQRT_2);")
    print("let u0 = %s * sqrt2;" % load_expr(1))
    print("let v0 = %s * sqrt2;" % load_expr(n - 1))
    for j in range(1, q):
        print("let a = %s;" % load_expr(4 * j - 1))
        print("let b = %s;" % load_expr(4 * j + 1))
        print("let u%d = a + b;" % j)
        print("let v%d = a - b;" % (q - j))
    print("let (")
    for k in range(q):
        print("u%d," % k)
    print(") = idct_%d(d," % q)
    for k in range(q):
        print("u%d," % k)
    print(");")
    print("let (")
    for k in range(q):
        print("v%d," % k)
    print(") = idct_%d(d," % q)
    for k in range(q):
        print("v%d," % k)
    print(");")
    for i in range(q):
        theta = (i + 0.5) * math.pi / n
        print("let t = D::F32Vec::splat(d, %.16f);" % math.tan(theta))
        print("let c = D::F32Vec::splat(d, %.16f);" % math.cos(theta))
        if i % 2 == 0:
            print("let p = v%d.mul_add(t, u%d);" % (i, i))
            print("let q = u%d.neg_mul_add(t, v%d);" % (i, i))
            print(store_stmt(i, "p.mul_add(c, e%d)" % i))
            print(store_stmt(n - 1 - i, "p.neg_mul_add(c, e%d)" % i))
            print(store_stmt(m - 1 - i, "q.neg_mul_add(c, e%d)" % (m - 1 - i)))
            print(store_stmt(m + i, "q.mul_add(c, e%d)" % (m - 1 - i)))
        else:
            print("let p = v%d.neg_mul_add(t, u%d);" % (i, i))
            print("let q = u%d.mul_add(t, v%d);" % (i, i))
            print(store_stmt(i, "p.mul_add(c, e%d)" % i))
            print(store_stmt(n - 1 - i, "p.neg_mul_add(c, e%d)" % i))
            print(store_stmt(m - 1 - i, "q.mul_add(c, e%d)" % (m - 1 - i)))
            print(store_stmt(m + i, "q.neg_mul_add(c, e%d)" % (m - 1 - i)))


def emit_store_to_out_seq(n):
    print("let mut out = FixedStridedF32Mut::<D, %d>::new(out, out_stride);" % n)
    for i in range(n):
        print("out.store_row::<%d>(v%d);" % (i, i))


print("#[allow(clippy::too_many_arguments)]")
print("#[allow(clippy::excessive_precision)]")
print("#[inline(always)]")
print("pub(super) fn idct_%d<D: SimdDescriptor>(d: D," % n)
for v in variables:
    print("mut v%d: D::F32Vec," % v)
print(") -> (")
for _ in range(n):
    print("D::F32Vec,")
print(") {")

variables = idct(variables)

print("(")

for v in variables:
    print("v%d," % v)

print(")")

print("}")

if n >= 16:
    print()
    print("#[allow(clippy::excessive_precision)]")
    print("#[inline(always)]")
    print(
        "pub(super) fn idct_%d_array<D: SimdDescriptor>(d: D, data: &mut [D::F32Vec; %d]) {"
        % (n, n)
    )
    emit_split_idct(
        n,
        lambda i: "data[%d]" % i,
        lambda i, val: "data[%d] = %s;" % (i, val),
    )
    print("}")


print()
if n >= 16:
    print("#[allow(clippy::excessive_precision)]")
print("#[inline(always)]")
print(
    "pub(super) fn do_idct_%d<D: SimdDescriptor>(d: D, data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], stride: usize) {"
    % n
)

print("assert!(data.len() > %d * stride);" % (n - 1))
if n >= 16:
    emit_split_idct(
        n,
        lambda i: "D::F32Vec::load_array(d, &data[%d*stride])" % i,
        lambda i, val: "(%s).store_array(&mut data[%d*stride]);" % (val, i),
    )
else:
    for i in range(n):
        print("let mut v%d = D::F32Vec::load_array(d, &data[%d*stride]);" % (i, i))

    call_idct(list(range(n)))

    for i in range(n):
        print("v%d.store_array(&mut data[%d*stride]);" % (i, i))

print("}")

print()
if n >= 16:
    print("#[allow(clippy::excessive_precision)]")
print("#[inline(always)]")
print(
    "pub(super) fn do_idct_%d_to_out<D: SimdDescriptor>(d: D, data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray], stride: usize, out: &mut [f32], out_stride: usize) {"
    % n
)

print("assert!(data.len() > %d * stride);" % (n - 1))
if n >= 16:
    print("let mut out = FixedStridedF32Mut::<D, %d>::new(out, out_stride);" % n)
    emit_split_idct(
        n,
        lambda i: "D::F32Vec::load_array(d, &data[%d*stride])" % i,
        lambda i, val: "out.store_row::<%d>(%s);" % (i, val),
    )
else:
    for i in range(n):
        print("let mut v%d = D::F32Vec::load_array(d, &data[%d*stride]);" % (i, i))

    call_idct(list(range(n)))
    emit_store_to_out_seq(n)

print("}")

# IDCT on one row of KxK blocks, where K is the vector length.
print()
if n >= 16:
    print("#[allow(clippy::excessive_precision)]")
print("#[inline(always)]")
print(
    "pub(super) fn do_idct_%d_rowblock<D: SimdDescriptor>(d: D, data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray]) {"
    % n
)

print("assert!(data.len() >= %d);" % n)
print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % n)
print("let row_stride = %d / D::F32Vec::LEN;" % n)

if n >= 16:
    emit_split_idct(
        n,
        lambda i: "D::F32Vec::load_array(d, &data[row_stride*(%d %% D::F32Vec::LEN) + (%d / D::F32Vec::LEN)])"
        % (i, i),
        lambda i, val: "(%s).store_array(&mut data[row_stride*(%d %% D::F32Vec::LEN) + (%d / D::F32Vec::LEN)]);"
        % (val, i, i),
    )
else:
    for i in range(n):
        print(
            "let mut v%d = D::F32Vec::load_array(d, &data[row_stride*(%d %% D::F32Vec::LEN) + (%d / D::F32Vec::LEN)]);"
            % (i, i, i)
        )

    call_idct(list(range(n)))

    for i in range(n):
        print(
            "v%d.store_array(&mut data[row_stride*(%d %% D::F32Vec::LEN) + (%d / D::F32Vec::LEN)]);"
            % (i, i, i)
        )

print("}")


# n-IDCT + partial transpose of a n x (n/2) matrix
if n > 2:
    print()
    if n >= 16:
        print("#[allow(clippy::excessive_precision)]")
    print("#[inline(always)]")
    print(
        "pub(super) fn do_idct_%d_trh<D: SimdDescriptor>(d: D, data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray]) {"
        % n
    )

    print("let row_stride = %d / D::F32Vec::LEN;" % (n // 2))
    print("assert!(data.len() > %d * row_stride);" % (n - 1))
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % (n // 2))

    indices = forward_even_odd(list(range(n)))

    if n >= 16:
        emit_split_idct(
            n,
            lambda i: "D::F32Vec::load_array(d, &data[row_stride*%d])" % indices[i],
            lambda i, val: "(%s).store_array(&mut data[row_stride*%d]);" % (val, i),
        )
    else:
        for i in range(n):
            print(
                "let mut v%d = D::F32Vec::load_array(d, &data[row_stride*%d]);"
                % (i, indices[i])
            )

        call_idct(list(range(n)))

        for i in range(n):
            print("v%d.store_array(&mut data[row_stride*%d]);" % (i, i))

    print("}")

    print()
    if n >= 16:
        print("#[allow(clippy::excessive_precision)]")
    print("#[inline(always)]")
    print(
        "pub(super) fn do_idct_%d_trh_to_out<D: SimdDescriptor>(d: D, data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray], out: &mut [f32], out_stride: usize) {"
        % n
    )

    print("let row_stride = %d / D::F32Vec::LEN;" % (n // 2))
    print("assert!(data.len() > %d * row_stride);" % (n - 1))
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % (n // 2))

    if n >= 16:
        print("let mut out = FixedStridedF32Mut::<D, %d>::new(out, out_stride);" % n)
        emit_split_idct(
            n,
            lambda i: "D::F32Vec::load_array(d, &data[row_stride*%d])" % indices[i],
            lambda i, val: "out.store_row::<%d>(%s);" % (i, val),
        )
    else:
        for i in range(n):
            print(
                "let mut v%d = D::F32Vec::load_array(d, &data[row_stride*%d]);"
                % (i, indices[i])
            )

        call_idct(list(range(n)))
        emit_store_to_out_seq(n)

    print("}")

# 32-IDCT + partial transpose of a 32x8 matrix
if n == 32:
    print()
    print("#[allow(clippy::excessive_precision)]")
    print("#[inline(always)]")
    print(
        "pub(super) fn do_idct_32_trq<D: SimdDescriptor>(d: D, data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray]) {"
    )

    print("let row_stride = 8 / D::F32Vec::LEN;")
    print("assert!(data.len() > 31 * row_stride);")
    print("const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };")

    indices = [
        0,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        1,
        5,
        9,
        13,
        17,
        21,
        25,
        29,
        2,
        6,
        10,
        14,
        18,
        22,
        26,
        30,
        3,
        7,
        11,
        15,
        19,
        23,
        27,
        31,
    ]

    emit_split_idct(
        32,
        lambda i: "D::F32Vec::load_array(d, &data[row_stride*%d])" % indices[i],
        lambda i, val: "(%s).store_array(&mut data[row_stride*%d]);" % (val, i),
    )

    print("}")

    print()
    print("#[allow(clippy::excessive_precision)]")
    print("#[inline(always)]")
    print(
        "pub(super) fn do_idct_32_trq_to_out<D: SimdDescriptor>(d: D, data: &[<D::F32Vec as F32SimdVec>::UnderlyingArray], out: &mut [f32], out_stride: usize) {"
    )

    print("let row_stride = 8 / D::F32Vec::LEN;")
    print("assert!(data.len() > 31 * row_stride);")
    print("const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };")

    print("let mut out = FixedStridedF32Mut::<D, 32>::new(out, out_stride);")
    emit_split_idct(
        32,
        lambda i: "D::F32Vec::load_array(d, &data[row_stride*%d])" % indices[i],
        lambda i, val: "out.store_row::<%d>(%s);" % (i, val),
    )

    print("}")
