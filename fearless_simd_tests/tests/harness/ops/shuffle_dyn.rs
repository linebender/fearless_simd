// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn shuffle_dyn_u8x16<S: Simd>(simd: S) {
    let values: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u8; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u8; 16] = [2, 9, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result = u8x16::simd_from(simd, values).shuffle_dyn(u8x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i8x16<S: Simd>(simd: S) {
    let values: [i8; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u8; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i8; 16] = [
        -2, -9, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result = i8x16::simd_from(simd, values).shuffle_dyn(u8x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u8x32<S: Simd>(simd: S) {
    let values: [u8; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    let indices: [u8; 32] = [
        1, 8, 15, 22, 29, 4, 11, 18, 25, 0, 7, 14, 21, 28, 3, 10, 17, 24, 31, 6, 13, 20, 27, 2, 9,
        16, 23, 30, 5, 12, 19, 26,
    ];
    let expected: [u8; 32] = [
        2, 9, 16, 23, 30, 5, 12, 19, 26, 1, 8, 15, 22, 29, 4, 11, 18, 25, 32, 7, 14, 21, 28, 3, 10,
        17, 24, 31, 6, 13, 20, 27,
    ];

    let result = u8x32::simd_from(simd, values).shuffle_dyn(u8x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i8x32<S: Simd>(simd: S) {
    let values: [i8; 32] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32,
    ];
    let indices: [u8; 32] = [
        1, 8, 15, 22, 29, 4, 11, 18, 25, 0, 7, 14, 21, 28, 3, 10, 17, 24, 31, 6, 13, 20, 27, 2, 9,
        16, 23, 30, 5, 12, 19, 26,
    ];
    let expected: [i8; 32] = [
        -2, -9, -16, -23, -30, -5, -12, -19, -26, -1, -8, -15, -22, -29, -4, -11, -18, -25, -32,
        -7, -14, -21, -28, -3, -10, -17, -24, -31, -6, -13, -20, -27,
    ];

    let result = i8x32::simd_from(simd, values).shuffle_dyn(u8x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u8x64<S: Simd>(simd: S) {
    let values: [u8; 64] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    ];
    let indices: [u8; 64] = [
        1, 8, 15, 22, 29, 36, 43, 50, 57, 0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 6, 13, 20, 27, 34,
        41, 48, 55, 62, 5, 12, 19, 26, 33, 40, 47, 54, 61, 4, 11, 18, 25, 32, 39, 46, 53, 60, 3,
        10, 17, 24, 31, 38, 45, 52, 59, 2, 9, 16, 23, 30, 37, 44, 51, 58,
    ];
    let expected: [u8; 64] = [
        2, 9, 16, 23, 30, 37, 44, 51, 58, 1, 8, 15, 22, 29, 36, 43, 50, 57, 64, 7, 14, 21, 28, 35,
        42, 49, 56, 63, 6, 13, 20, 27, 34, 41, 48, 55, 62, 5, 12, 19, 26, 33, 40, 47, 54, 61, 4,
        11, 18, 25, 32, 39, 46, 53, 60, 3, 10, 17, 24, 31, 38, 45, 52, 59,
    ];

    let result = u8x64::simd_from(simd, values).shuffle_dyn(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i8x64<S: Simd>(simd: S) {
    let values: [i8; 64] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32, -33, -34, -35, -36, -37, -38,
        -39, -40, -41, -42, -43, -44, -45, -46, -47, -48, -49, -50, -51, -52, -53, -54, -55, -56,
        -57, -58, -59, -60, -61, -62, -63, -64,
    ];
    let indices: [u8; 64] = [
        1, 8, 15, 22, 29, 36, 43, 50, 57, 0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 6, 13, 20, 27, 34,
        41, 48, 55, 62, 5, 12, 19, 26, 33, 40, 47, 54, 61, 4, 11, 18, 25, 32, 39, 46, 53, 60, 3,
        10, 17, 24, 31, 38, 45, 52, 59, 2, 9, 16, 23, 30, 37, 44, 51, 58,
    ];
    let expected: [i8; 64] = [
        -2, -9, -16, -23, -30, -37, -44, -51, -58, -1, -8, -15, -22, -29, -36, -43, -50, -57, -64,
        -7, -14, -21, -28, -35, -42, -49, -56, -63, -6, -13, -20, -27, -34, -41, -48, -55, -62, -5,
        -12, -19, -26, -33, -40, -47, -54, -61, -4, -11, -18, -25, -32, -39, -46, -53, -60, -3,
        -10, -17, -24, -31, -38, -45, -52, -59,
    ];

    let result = i8x64::simd_from(simd, values).shuffle_dyn(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u16x8<S: Simd>(simd: S) {
    let values: [u16; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u16; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [u16; 8] = [2, 1, 8, 7, 6, 5, 4, 3];

    let result = u16x8::simd_from(simd, values).shuffle_dyn(u16x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i16x8<S: Simd>(simd: S) {
    let values: [i16; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u16; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [i16; 8] = [-2, -1, -8, -7, -6, -5, -4, -3];

    let result = i16x8::simd_from(simd, values).shuffle_dyn(u16x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u16x16<S: Simd>(simd: S) {
    let values: [u16; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u16; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u16; 16] = [2, 9, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result = u16x16::simd_from(simd, values).shuffle_dyn(u16x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i16x16<S: Simd>(simd: S) {
    let values: [i16; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u16; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i16; 16] = [
        -2, -9, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result = i16x16::simd_from(simd, values).shuffle_dyn(u16x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u16x32<S: Simd>(simd: S) {
    let values: [u16; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    let indices: [u16; 32] = [
        1, 8, 15, 22, 29, 4, 11, 18, 25, 0, 7, 14, 21, 28, 3, 10, 17, 24, 31, 6, 13, 20, 27, 2, 9,
        16, 23, 30, 5, 12, 19, 26,
    ];
    let expected: [u16; 32] = [
        2, 9, 16, 23, 30, 5, 12, 19, 26, 1, 8, 15, 22, 29, 4, 11, 18, 25, 32, 7, 14, 21, 28, 3, 10,
        17, 24, 31, 6, 13, 20, 27,
    ];

    let result = u16x32::simd_from(simd, values).shuffle_dyn(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i16x32<S: Simd>(simd: S) {
    let values: [i16; 32] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32,
    ];
    let indices: [u16; 32] = [
        1, 8, 15, 22, 29, 4, 11, 18, 25, 0, 7, 14, 21, 28, 3, 10, 17, 24, 31, 6, 13, 20, 27, 2, 9,
        16, 23, 30, 5, 12, 19, 26,
    ];
    let expected: [i16; 32] = [
        -2, -9, -16, -23, -30, -5, -12, -19, -26, -1, -8, -15, -22, -29, -4, -11, -18, -25, -32,
        -7, -14, -21, -28, -3, -10, -17, -24, -31, -6, -13, -20, -27,
    ];

    let result = i16x32::simd_from(simd, values).shuffle_dyn(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u32x4<S: Simd>(simd: S) {
    let values: [u32; 4] = [1, 2, 3, 4];
    let indices: [u32; 4] = [1, 0, 3, 2];
    let expected: [u32; 4] = [2, 1, 4, 3];

    let result = u32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i32x4<S: Simd>(simd: S) {
    let values: [i32; 4] = [-1, -2, -3, -4];
    let indices: [u32; 4] = [1, 0, 3, 2];
    let expected: [i32; 4] = [-2, -1, -4, -3];

    let result = i32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f32x4<S: Simd>(simd: S) {
    let values: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let indices: [u32; 4] = [1, 0, 3, 2];
    let expected: [f32; 4] = [2.0, 1.0, 4.0, 3.0];

    let result = f32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u32x8<S: Simd>(simd: S) {
    let values: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u32; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [u32; 8] = [2, 1, 8, 7, 6, 5, 4, 3];

    let result = u32x8::simd_from(simd, values).shuffle_dyn(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i32x8<S: Simd>(simd: S) {
    let values: [i32; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u32; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [i32; 8] = [-2, -1, -8, -7, -6, -5, -4, -3];

    let result = i32x8::simd_from(simd, values).shuffle_dyn(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f32x8<S: Simd>(simd: S) {
    let values: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let indices: [u32; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [f32; 8] = [2.0, 1.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0];

    let result = f32x8::simd_from(simd, values).shuffle_dyn(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u32x16<S: Simd>(simd: S) {
    let values: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u32; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u32; 16] = [2, 9, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result = u32x16::simd_from(simd, values).shuffle_dyn(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i32x16<S: Simd>(simd: S) {
    let values: [i32; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u32; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i32; 16] = [
        -2, -9, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result = i32x16::simd_from(simd, values).shuffle_dyn(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f32x16<S: Simd>(simd: S) {
    let values: [f32; 16] = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let indices: [u32; 16] = [1, 8, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [f32; 16] = [
        2.0, 9.0, 16.0, 7.0, 14.0, 5.0, 12.0, 3.0, 10.0, 1.0, 8.0, 15.0, 6.0, 13.0, 4.0, 11.0,
    ];

    let result = f32x16::simd_from(simd, values).shuffle_dyn(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u64x2<S: Simd>(simd: S) {
    let values: [u64; 2] = [1, 2];
    let indices: [u64; 2] = [1, 0];
    let expected: [u64; 2] = [2, 1];

    let result = u64x2::simd_from(simd, values).shuffle_dyn(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i64x2<S: Simd>(simd: S) {
    let values: [i64; 2] = [-1, -2];
    let indices: [u64; 2] = [1, 0];
    let expected: [i64; 2] = [-2, -1];

    let result = i64x2::simd_from(simd, values).shuffle_dyn(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f64x2<S: Simd>(simd: S) {
    let values: [f64; 2] = [1.0, 2.0];
    let indices: [u64; 2] = [1, 0];
    let expected: [f64; 2] = [2.0, 1.0];

    let result = f64x2::simd_from(simd, values).shuffle_dyn(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u64x4<S: Simd>(simd: S) {
    let values: [u64; 4] = [1, 2, 3, 4];
    let indices: [u64; 4] = [1, 0, 3, 2];
    let expected: [u64; 4] = [2, 1, 4, 3];

    let result = u64x4::simd_from(simd, values).shuffle_dyn(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i64x4<S: Simd>(simd: S) {
    let values: [i64; 4] = [-1, -2, -3, -4];
    let indices: [u64; 4] = [1, 0, 3, 2];
    let expected: [i64; 4] = [-2, -1, -4, -3];

    let result = i64x4::simd_from(simd, values).shuffle_dyn(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f64x4<S: Simd>(simd: S) {
    let values: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
    let indices: [u64; 4] = [1, 0, 3, 2];
    let expected: [f64; 4] = [2.0, 1.0, 4.0, 3.0];

    let result = f64x4::simd_from(simd, values).shuffle_dyn(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_u64x8<S: Simd>(simd: S) {
    let values: [u64; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u64; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [u64; 8] = [2, 1, 8, 7, 6, 5, 4, 3];

    let result = u64x8::simd_from(simd, values).shuffle_dyn(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i64x8<S: Simd>(simd: S) {
    let values: [i64; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u64; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [i64; 8] = [-2, -1, -8, -7, -6, -5, -4, -3];

    let result = i64x8::simd_from(simd, values).shuffle_dyn(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f64x8<S: Simd>(simd: S) {
    let values: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let indices: [u64; 8] = [1, 0, 7, 6, 5, 4, 3, 2];
    let expected: [f64; 8] = [2.0, 1.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0];

    let result = f64x8::simd_from(simd, values).shuffle_dyn(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i16x8_unsigned_indices<S: Simd>(simd: S) {
    let values = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices = [7, 0, 6, 1, 8, 32768, 65535, 3];

    let result = i16x8::simd_from(simd, values).shuffle_dyn(u16x8::simd_from(simd, indices));

    assert_eq!(result[0], 8);
    assert_eq!(result[1], 1);
    assert_eq!(result[2], 7);
    assert_eq!(result[3], 2);
    assert_eq!(result[7], 4);
}

#[simd_test]
fn shuffle_dyn_f32x4_crosses_lanes<S: Simd>(simd: S) {
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    let indices = [3_u32, 0, 2, 1];

    let result = f32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));

    assert_eq!(*result, [4.0, 1.0, 3.0, 2.0]);
}

#[simd_test]
fn shuffle_dyn_f32x16_wide<S: Simd>(simd: S) {
    let values: [f32; 16] = [
        16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0,
        31.0,
    ];
    let indices: [u32; 16] = [15, 5, 10, 15, 11, 9, 14, 3, 7, 13, 2, 7, 3, 1, 6, 11];
    let expected: [f32; 16] = [
        31.0, 21.0, 26.0, 31.0, 27.0, 25.0, 30.0, 19.0, 23.0, 29.0, 18.0, 23.0, 19.0, 17.0, 22.0,
        27.0,
    ];

    let result = f32x16::simd_from(simd, values).shuffle_dyn(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i8x16_preserves_bits<S: Simd>(simd: S) {
    let values = [
        i8::MIN,
        -1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        i8::MAX,
    ];
    let indices = [15_u8, 0, 14, 1, 16, 255, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6];

    let result = i8x16::simd_from(simd, values).shuffle_dyn(u8x16::simd_from(simd, indices));

    assert_eq!(result[0], i8::MAX);
    assert_eq!(result[1], i8::MIN);
    assert_eq!(result[2], 12);
    assert_eq!(result[3], -1);
    assert_eq!(result[6], 11);
    assert_eq!(result[7], 0);
    assert_eq!(result[8], 10);
    assert_eq!(result[9], 1);
    assert_eq!(result[10], 9);
    assert_eq!(result[11], 2);
    assert_eq!(result[12], 8);
    assert_eq!(result[13], 3);
    assert_eq!(result[14], 7);
    assert_eq!(result[15], 4);
}

#[simd_test]
fn shuffle_dyn_float_nan_bits<S: Simd>(simd: S) {
    let nan_bits = [0x7fc0_1234_u32, 0x7f80_0001, 0x8000_0000, 0x0000_0000];
    let values: [f32; 4] = nan_bits.map(f32::from_bits);
    let indices = [3_u32, 0, 1, 2];

    let result = f32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));
    let result_bits: u32x4<S> = result.bitcast();

    assert_eq!(
        *result_bits,
        [0x0000_0000, 0x7fc0_1234, 0x7f80_0001, 0x8000_0000]
    );
}

#[simd_test]
fn shuffle_dyn_generic_bounds<S: Simd>(simd: S) {
    fn shuffle_int<S: Simd, V: SimdInt<S>>(value: V, indices: V::Unsigned) -> V {
        value.shuffle_dyn(indices)
    }

    fn shuffle_base<S: Simd, V: SimdBase<S>>(value: V, indices: V::Uints) -> V {
        value.shuffle_dyn(indices)
    }

    let ints = i32x4::simd_from(simd, [1, 2, 3, 4]);
    assert_eq!(
        *shuffle_int(ints, u32x4::simd_from(simd, [3, 2, 1, 0])),
        [4, 3, 2, 1]
    );

    let bytes = u8x16::simd_from(simd, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let indices = u8x16::simd_from(simd, [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    assert_eq!(
        *shuffle_base(bytes, indices),
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    );
}
