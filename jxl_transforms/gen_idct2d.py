#!/usr/bin/env python3
# Copyright (c) the JPEG XL Project Authors. All rights reserved.
#
# Use of this source code is governed by a BSD-style
# license that can be found in the LICENSE file.

HEADER = """\
// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.
"""

SIZES = [
    (2, 2),
    (4, 4),
    (4, 8),
    (8, 4),
    (8, 8),
    (8, 16),
    (8, 32),
    (16, 8),
    (16, 16),
    (16, 32),
    (32, 8),
    (32, 16),
    (32, 32),
]

print(HEADER)

print("use jxl_simd::{F32SimdVec, SimdDescriptor};")
print()
print("use crate::*;")


def maybe_wrap(n, call):
    print("%s;" % call)


def impl_r_less_c(ROWS, COLS, to_out=False):
    print("let data = D::F32Vec::make_array_slice_mut(data);")
    print("let column_chunks = %d / D::F32Vec::LEN;" % COLS)
    print("let row_chunks = %d / D::F32Vec::LEN;" % ROWS)
    # Step 1: do rowblock-DCTs on the first K rows, transposing KxK blocks first.
    print("for i in 0..row_chunks {")
    print("for j in 0..column_chunks {")
    print(
        "D::F32Vec::transpose_square(d, &mut data[i * %d + j..], column_chunks);" % COLS
    )
    print("}")
    maybe_wrap(COLS, "do_idct_%d_rowblock(d, &mut data[i * %d..])" % (COLS, COLS))
    print("}")
    # Step 2: do column-DCTs on groups of K columns, transposing KxK blocks back.
    print("for i in 0..column_chunks {")
    print("for j in 0..row_chunks {")
    print(
        "D::F32Vec::transpose_square(d, &mut data[j * %d + i..], column_chunks);" % COLS
    )
    print("}")
    if to_out:
        maybe_wrap(
            ROWS,
            "do_idct_%d_to_out(d, &data[i..], column_chunks, &mut out[i * D::F32Vec::LEN..], out_stride)"
            % ROWS,
        )
    else:
        maybe_wrap(ROWS, "do_idct_%d(d, &mut data[i..], column_chunks)" % ROWS)
    print("}")


def impl_square(N, to_out=False):
    print("let data = D::F32Vec::make_array_slice_mut(data);")
    print("let chunks = %d / D::F32Vec::LEN;" % N)
    # Step 1: do column-DCTs on the first K columns.
    print("for i in 0..chunks {")
    maybe_wrap(N, "do_idct_%d(d, &mut data[i..], chunks)" % N)
    print("}")
    # Step 2: do column-DCTs on groups of K columns, transposing KxK blocks and
    # swapping them in their final place as we do so.
    print("for i in 0..chunks {")
    print("D::F32Vec::transpose_square(d, &mut data[i * %d + i..], chunks);" % N)
    print("for j in i+1..chunks {")
    print("let (head, tail) = data.split_at_mut(j * %d);" % N)
    print(
        "D::F32Vec::transpose_square_swap(d, &mut head[i * %d + j..], &mut tail[i..], chunks);"
        % N
    )
    print("}")
    if to_out:
        maybe_wrap(
            N,
            "do_idct_%d_to_out(d, &data[i..], chunks, &mut out[i * D::F32Vec::LEN..], out_stride)"
            % N,
        )
    else:
        maybe_wrap(N, "do_idct_%d(d, &mut data[i..], chunks)" % N)
    print("}")


def impl_r_greater_c(ROWS, COLS, to_out=False):
    ratio = ROWS // COLS
    print("let data = D::F32Vec::make_array_slice_mut(data);")
    print("let column_chunks = %d / D::F32Vec::LEN;" % COLS)
    print("let row_chunks = %d / D::F32Vec::LEN;" % ROWS)
    # Note: input is transposed, so in the beginning it has ROWS *columns* and COLS *rows*.
    # Step 1: do column-DCTs on columns.
    print("for i in 0..row_chunks {")
    maybe_wrap(COLS, "do_idct_%d(d, &mut data[i..], row_chunks)" % COLS)
    print("}")
    # Step 2: Incrementally transpose each square sub-block of the matrix, then do a column-IDCT which also completes the transpose.
    print("for i in 0..column_chunks {")
    print(
        "let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {"
    )
    print(
        "D::F32Vec::transpose_square(d, &mut data[i * %d + j + l * column_chunks..], row_chunks)};"
        % ROWS
    )
    print("(0..%d).for_each(|l| tr_block(data, i, i, l));" % ratio)
    print("for j in i+1..column_chunks {")
    print("let (head, tail) = data.split_at_mut(j * %d);" % ROWS)
    print("for l in 0..%d {" % ratio)
    print(
        "D::F32Vec::transpose_square_swap(d, &mut head[i * %d + j + l * column_chunks..], &mut tail[i + l * column_chunks..], row_chunks);"
        % ROWS
    )
    print("}")
    print("}")
    if ratio == 2:
        if to_out:
            maybe_wrap(
                ROWS,
                "do_idct_%d_trh_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride)"
                % ROWS,
            )
        else:
            maybe_wrap(ROWS, "do_idct_%d_trh(d, &mut data[i..])" % ROWS)
    else:
        if to_out:
            maybe_wrap(
                ROWS,
                "do_idct_%d_trq_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride)"
                % ROWS,
            )
        else:
            maybe_wrap(ROWS, "do_idct_%d_trq(d, &mut data[i..])" % ROWS)
    print("}")


for ROWS, COLS in SIZES:
    print()
    SZ = ROWS * COLS
    print("#[inline(always)]")
    print(
        "fn idct2d_%d_%d_impl<D: SimdDescriptor>(d: D, data: &mut[f32]) {"
        % (ROWS, COLS)
    )
    print('assert_eq!(data.len(), %d, "Data length mismatch");' % SZ)
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % ROWS)
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % COLS)
    if ROWS < COLS:
        impl_r_less_c(ROWS, COLS, False)
    elif ROWS == COLS:
        impl_square(ROWS, False)
    else:
        impl_r_greater_c(ROWS, COLS, False)
    print("}")

    print()
    print("#[inline(always)]")
    print(
        "fn idct2d_%d_%d_to_out_impl<D: SimdDescriptor>(d: D, data: &mut[f32], out: &mut[f32], out_stride: usize) {"
        % (ROWS, COLS)
    )
    print('assert_eq!(data.len(), %d, "Data length mismatch");' % SZ)
    print("assert!(out_stride >= %d);" % COLS)
    if ROWS == 2:
        print("assert!(out.len() >= out_stride + %d);" % COLS)
    else:
        print("assert!(out.len() >= %d * out_stride + %d);" % (ROWS - 1, COLS))
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % ROWS)
    print("const { assert!(%dusize.is_multiple_of(D::F32Vec::LEN)) };" % COLS)
    if ROWS < COLS:
        impl_r_less_c(ROWS, COLS, True)
    elif ROWS == COLS:
        impl_square(ROWS, True)
    else:
        impl_r_greater_c(ROWS, COLS, True)
    print("}")

# Wrappers to reduce SIMD size.
for ROWS, COLS in SIZES:
    print()
    print("#[inline(always)]")
    print("#[allow(unused_variables)]")
    print(
        "pub fn idct2d_%d_%d<D: SimdDescriptor>(d: D, data: &mut[f32]) {" % (ROWS, COLS)
    )
    if ROWS < 4 or COLS < 4:
        descriptor = "jxl_simd::ScalarDescriptor"
        print("let d = %s::new().unwrap();" % descriptor)
    elif ROWS < 8 or COLS < 8:
        descriptor = "D::Descriptor128"
        print("let d = d.maybe_downgrade_128bit();")
    elif ROWS < 16 or COLS < 16:
        descriptor = "D::Descriptor256"
        print("let d = d.maybe_downgrade_256bit();")
    else:
        descriptor = "D"

    print("idct2d_%d_%d_impl(d, data)" % (ROWS, COLS))
    print("}")

    print()
    print("#[inline(always)]")
    print("#[allow(unused_variables)]")
    print(
        "pub fn idct2d_%d_%d_to_out<D: SimdDescriptor>(d: D, data: &mut[f32], out: &mut[f32], out_stride: usize) {"
        % (ROWS, COLS)
    )
    if ROWS < 4 or COLS < 4:
        print("let d = jxl_simd::ScalarDescriptor::new().unwrap();")
    elif ROWS < 8 or COLS < 8:
        print("let d = d.maybe_downgrade_128bit();")
    elif ROWS < 16 or COLS < 16:
        print("let d = d.maybe_downgrade_256bit();")
    print("idct2d_%d_%d_to_out_impl(d, data, out, out_stride)" % (ROWS, COLS))
    print("}")
