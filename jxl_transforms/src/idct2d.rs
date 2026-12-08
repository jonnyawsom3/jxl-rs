// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use jxl_simd::{F32SimdVec, SimdDescriptor};

use crate::*;

#[inline(always)]
fn idct2d_2_2_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 4, "Data length mismatch");
    const { assert!(2usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(2usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 2 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_2(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 2 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 2);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 2 + j..], &mut tail[i..], chunks);
        }
        do_idct_2(d, &mut data[i..], chunks);
    }
}

#[inline(always)]
fn idct2d_2_2_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 4, "Data length mismatch");
    assert!(out_stride >= 2);
    assert!(out.len() >= out_stride + 2);
    const { assert!(2usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(2usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 2 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_2(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 2 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 2);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 2 + j..], &mut tail[i..], chunks);
        }
        do_idct_2_to_out(
            d,
            &data[i..],
            chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_4_4_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 16, "Data length mismatch");
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 4 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_4(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 4 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 4);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 4 + j..], &mut tail[i..], chunks);
        }
        do_idct_4(d, &mut data[i..], chunks);
    }
}

#[inline(always)]
fn idct2d_4_4_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 16, "Data length mismatch");
    assert!(out_stride >= 4);
    assert!(out.len() >= 3 * out_stride + 4);
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 4 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_4(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 4 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 4);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 4 + j..], &mut tail[i..], chunks);
        }
        do_idct_4_to_out(
            d,
            &data[i..],
            chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_4_8_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 32, "Data length mismatch");
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 4 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 8 + j..], column_chunks);
        }
        do_idct_8_rowblock(d, &mut data[i * 8..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 8 + i..], column_chunks);
        }
        do_idct_4(d, &mut data[i..], column_chunks);
    }
}

#[inline(always)]
fn idct2d_4_8_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 32, "Data length mismatch");
    assert!(out_stride >= 8);
    assert!(out.len() >= 3 * out_stride + 8);
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 4 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 8 + j..], column_chunks);
        }
        do_idct_8_rowblock(d, &mut data[i * 8..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 8 + i..], column_chunks);
        }
        do_idct_4_to_out(
            d,
            &data[i..],
            column_chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_8_4_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 32, "Data length mismatch");
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 4 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_4(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 8 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 8);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 8 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_8_trh(d, &mut data[i..]);
    }
}

#[inline(always)]
fn idct2d_8_4_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 32, "Data length mismatch");
    assert!(out_stride >= 4);
    assert!(out.len() >= 7 * out_stride + 4);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(4usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 4 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_4(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 8 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 8);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 8 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_8_trh_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride);
    }
}

#[inline(always)]
fn idct2d_8_8_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 64, "Data length mismatch");
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 8 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_8(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 8 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 8);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 8 + j..], &mut tail[i..], chunks);
        }
        do_idct_8(d, &mut data[i..], chunks);
    }
}

#[inline(always)]
fn idct2d_8_8_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 64, "Data length mismatch");
    assert!(out_stride >= 8);
    assert!(out.len() >= 7 * out_stride + 8);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 8 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_8(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 8 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 8);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 8 + j..], &mut tail[i..], chunks);
        }
        do_idct_8_to_out(
            d,
            &data[i..],
            chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_8_16_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 128, "Data length mismatch");
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 16 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 16 + j..], column_chunks);
        }
        do_idct_16_rowblock(d, &mut data[i * 16..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 16 + i..], column_chunks);
        }
        do_idct_8(d, &mut data[i..], column_chunks);
    }
}

#[inline(always)]
fn idct2d_8_16_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 128, "Data length mismatch");
    assert!(out_stride >= 16);
    assert!(out.len() >= 7 * out_stride + 16);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 16 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 16 + j..], column_chunks);
        }
        do_idct_16_rowblock(d, &mut data[i * 16..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 16 + i..], column_chunks);
        }
        do_idct_8_to_out(
            d,
            &data[i..],
            column_chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_8_32_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 32 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j..], column_chunks);
        }
        do_idct_32_rowblock(d, &mut data[i * 32..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 32 + i..], column_chunks);
        }
        do_idct_8(d, &mut data[i..], column_chunks);
    }
}

#[inline(always)]
fn idct2d_8_32_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    assert!(out_stride >= 32);
    assert!(out.len() >= 7 * out_stride + 32);
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 32 / D::F32Vec::LEN;
    let row_chunks = 8 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j..], column_chunks);
        }
        do_idct_32_rowblock(d, &mut data[i * 32..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 32 + i..], column_chunks);
        }
        do_idct_8_to_out(
            d,
            &data[i..],
            column_chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_16_8_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 128, "Data length mismatch");
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 16 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_8(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 16 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 16);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 16 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_16_trh(d, &mut data[i..]);
    }
}

#[inline(always)]
fn idct2d_16_8_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 128, "Data length mismatch");
    assert!(out_stride >= 8);
    assert!(out.len() >= 15 * out_stride + 8);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 16 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_8(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 16 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 16);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 16 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_16_trh_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride);
    }
}

#[inline(always)]
fn idct2d_16_16_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 16 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_16(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 16 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 16);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 16 + j..], &mut tail[i..], chunks);
        }
        do_idct_16(d, &mut data[i..], chunks);
    }
}

#[inline(always)]
fn idct2d_16_16_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    assert!(out_stride >= 16);
    assert!(out.len() >= 15 * out_stride + 16);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 16 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_16(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 16 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 16);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 16 + j..], &mut tail[i..], chunks);
        }
        do_idct_16_to_out(
            d,
            &data[i..],
            chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_16_32_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 512, "Data length mismatch");
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 32 / D::F32Vec::LEN;
    let row_chunks = 16 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j..], column_chunks);
        }
        do_idct_32_rowblock(d, &mut data[i * 32..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 32 + i..], column_chunks);
        }
        do_idct_16(d, &mut data[i..], column_chunks);
    }
}

#[inline(always)]
fn idct2d_16_32_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 512, "Data length mismatch");
    assert!(out_stride >= 32);
    assert!(out.len() >= 15 * out_stride + 32);
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 32 / D::F32Vec::LEN;
    let row_chunks = 16 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        for j in 0..column_chunks {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j..], column_chunks);
        }
        do_idct_32_rowblock(d, &mut data[i * 32..]);
    }
    for i in 0..column_chunks {
        for j in 0..row_chunks {
            D::F32Vec::transpose_square(d, &mut data[j * 32 + i..], column_chunks);
        }
        do_idct_16_to_out(
            d,
            &data[i..],
            column_chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
fn idct2d_32_8_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 32 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_8(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j + l * column_chunks..], row_chunks)
        };
        (0..4).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            for l in 0..4 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 32 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_32_trq(d, &mut data[i..]);
    }
}

#[inline(always)]
fn idct2d_32_8_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 256, "Data length mismatch");
    assert!(out_stride >= 8);
    assert!(out.len() >= 31 * out_stride + 8);
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(8usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 8 / D::F32Vec::LEN;
    let row_chunks = 32 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_8(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j + l * column_chunks..], row_chunks)
        };
        (0..4).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            for l in 0..4 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 32 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_32_trq_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride);
    }
}

#[inline(always)]
fn idct2d_32_16_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 512, "Data length mismatch");
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 16 / D::F32Vec::LEN;
    let row_chunks = 32 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_16(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 32 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_32_trh(d, &mut data[i..]);
    }
}

#[inline(always)]
fn idct2d_32_16_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 512, "Data length mismatch");
    assert!(out_stride >= 16);
    assert!(out.len() >= 31 * out_stride + 16);
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(16usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let column_chunks = 16 / D::F32Vec::LEN;
    let row_chunks = 32 / D::F32Vec::LEN;
    for i in 0..row_chunks {
        do_idct_16(d, &mut data[i..], row_chunks);
    }
    for i in 0..column_chunks {
        let tr_block = |data: &mut [<D::F32Vec as F32SimdVec>::UnderlyingArray], i, j, l| {
            D::F32Vec::transpose_square(d, &mut data[i * 32 + j + l * column_chunks..], row_chunks)
        };
        (0..2).for_each(|l| tr_block(data, i, i, l));
        for j in i + 1..column_chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            for l in 0..2 {
                D::F32Vec::transpose_square_swap(
                    d,
                    &mut head[i * 32 + j + l * column_chunks..],
                    &mut tail[i + l * column_chunks..],
                    row_chunks,
                );
            }
        }
        do_idct_32_trh_to_out(d, &data[i..], &mut out[i * D::F32Vec::LEN..], out_stride);
    }
}

#[inline(always)]
fn idct2d_32_32_impl<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    assert_eq!(data.len(), 1024, "Data length mismatch");
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 32 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_32(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 32 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 32 + j..], &mut tail[i..], chunks);
        }
        do_idct_32(d, &mut data[i..], chunks);
    }
}

#[inline(always)]
fn idct2d_32_32_to_out_impl<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    assert_eq!(data.len(), 1024, "Data length mismatch");
    assert!(out_stride >= 32);
    assert!(out.len() >= 31 * out_stride + 32);
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    const { assert!(32usize.is_multiple_of(D::F32Vec::LEN)) };
    let data = D::F32Vec::make_array_slice_mut(data);
    let chunks = 32 / D::F32Vec::LEN;
    for i in 0..chunks {
        do_idct_32(d, &mut data[i..], chunks);
    }
    for i in 0..chunks {
        D::F32Vec::transpose_square(d, &mut data[i * 32 + i..], chunks);
        for j in i + 1..chunks {
            let (head, tail) = data.split_at_mut(j * 32);
            D::F32Vec::transpose_square_swap(d, &mut head[i * 32 + j..], &mut tail[i..], chunks);
        }
        do_idct_32_to_out(
            d,
            &data[i..],
            chunks,
            &mut out[i * D::F32Vec::LEN..],
            out_stride,
        );
    }
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_2_2<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = jxl_simd::ScalarDescriptor::new().unwrap();
    idct2d_2_2_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_2_2_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = jxl_simd::ScalarDescriptor::new().unwrap();
    idct2d_2_2_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_4_4<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_128bit();
    idct2d_4_4_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_4_4_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_128bit();
    idct2d_4_4_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_4_8<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_128bit();
    idct2d_4_8_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_4_8_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_128bit();
    idct2d_4_8_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_4<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_128bit();
    idct2d_8_4_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_4_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_128bit();
    idct2d_8_4_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_8<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_8_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_8_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_8_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_16<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_16_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_16_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_16_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_32<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_32_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_8_32_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_256bit();
    idct2d_8_32_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_8<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_256bit();
    idct2d_16_8_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_8_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_256bit();
    idct2d_16_8_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_16<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    idct2d_16_16_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_16_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    idct2d_16_16_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_32<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    idct2d_16_32_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_16_32_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    idct2d_16_32_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_8<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    let d = d.maybe_downgrade_256bit();
    idct2d_32_8_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_8_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let d = d.maybe_downgrade_256bit();
    idct2d_32_8_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_16<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    idct2d_32_16_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_16_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    idct2d_32_16_to_out_impl(d, data, out, out_stride)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_32<D: SimdDescriptor>(d: D, data: &mut [f32]) {
    idct2d_32_32_impl(d, data)
}

#[inline(always)]
#[allow(unused_variables)]
pub fn idct2d_32_32_to_out<D: SimdDescriptor>(
    d: D,
    data: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
) {
    idct2d_32_32_to_out_impl(d, data, out, out_stride)
}
