// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn shuffle_dyn_precise_u8x16<S: Simd>(simd: S) {
    let values: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u8; 16] = [u8::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u8; 16] = [0, 0, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result =
        u8x16::simd_from(simd, values).shuffle_dyn_precise(u8x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i8x16<S: Simd>(simd: S) {
    let values: [i8; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u8; 16] = [u8::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i8; 16] = [
        0, 0, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result =
        i8x16::simd_from(simd, values).shuffle_dyn_precise(u8x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u8x32<S: Simd>(simd: S) {
    let values: [u8; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    let indices: [u8; 32] = [
        u8::MAX,
        32,
        15,
        22,
        29,
        4,
        11,
        18,
        25,
        0,
        7,
        14,
        21,
        28,
        3,
        10,
        17,
        24,
        31,
        6,
        13,
        20,
        27,
        2,
        9,
        16,
        23,
        30,
        5,
        12,
        19,
        26,
    ];
    let expected: [u8; 32] = [
        0, 0, 16, 23, 30, 5, 12, 19, 26, 1, 8, 15, 22, 29, 4, 11, 18, 25, 32, 7, 14, 21, 28, 3, 10,
        17, 24, 31, 6, 13, 20, 27,
    ];

    let result =
        u8x32::simd_from(simd, values).shuffle_dyn_precise(u8x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i8x32<S: Simd>(simd: S) {
    let values: [i8; 32] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32,
    ];
    let indices: [u8; 32] = [
        u8::MAX,
        32,
        15,
        22,
        29,
        4,
        11,
        18,
        25,
        0,
        7,
        14,
        21,
        28,
        3,
        10,
        17,
        24,
        31,
        6,
        13,
        20,
        27,
        2,
        9,
        16,
        23,
        30,
        5,
        12,
        19,
        26,
    ];
    let expected: [i8; 32] = [
        0, 0, -16, -23, -30, -5, -12, -19, -26, -1, -8, -15, -22, -29, -4, -11, -18, -25, -32, -7,
        -14, -21, -28, -3, -10, -17, -24, -31, -6, -13, -20, -27,
    ];

    let result =
        i8x32::simd_from(simd, values).shuffle_dyn_precise(u8x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u8x64<S: Simd>(simd: S) {
    let values: [u8; 64] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    ];
    let indices: [u8; 64] = [
        u8::MAX,
        64,
        15,
        22,
        29,
        36,
        43,
        50,
        57,
        0,
        7,
        14,
        21,
        28,
        35,
        42,
        49,
        56,
        63,
        6,
        13,
        20,
        27,
        34,
        41,
        48,
        55,
        62,
        5,
        12,
        19,
        26,
        33,
        40,
        47,
        54,
        61,
        4,
        11,
        18,
        25,
        32,
        39,
        46,
        53,
        60,
        3,
        10,
        17,
        24,
        31,
        38,
        45,
        52,
        59,
        2,
        9,
        16,
        23,
        30,
        37,
        44,
        51,
        58,
    ];
    let expected: [u8; 64] = [
        0, 0, 16, 23, 30, 37, 44, 51, 58, 1, 8, 15, 22, 29, 36, 43, 50, 57, 64, 7, 14, 21, 28, 35,
        42, 49, 56, 63, 6, 13, 20, 27, 34, 41, 48, 55, 62, 5, 12, 19, 26, 33, 40, 47, 54, 61, 4,
        11, 18, 25, 32, 39, 46, 53, 60, 3, 10, 17, 24, 31, 38, 45, 52, 59,
    ];

    let result =
        u8x64::simd_from(simd, values).shuffle_dyn_precise(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i8x64<S: Simd>(simd: S) {
    let values: [i8; 64] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32, -33, -34, -35, -36, -37, -38,
        -39, -40, -41, -42, -43, -44, -45, -46, -47, -48, -49, -50, -51, -52, -53, -54, -55, -56,
        -57, -58, -59, -60, -61, -62, -63, -64,
    ];
    let indices: [u8; 64] = [
        u8::MAX,
        64,
        15,
        22,
        29,
        36,
        43,
        50,
        57,
        0,
        7,
        14,
        21,
        28,
        35,
        42,
        49,
        56,
        63,
        6,
        13,
        20,
        27,
        34,
        41,
        48,
        55,
        62,
        5,
        12,
        19,
        26,
        33,
        40,
        47,
        54,
        61,
        4,
        11,
        18,
        25,
        32,
        39,
        46,
        53,
        60,
        3,
        10,
        17,
        24,
        31,
        38,
        45,
        52,
        59,
        2,
        9,
        16,
        23,
        30,
        37,
        44,
        51,
        58,
    ];
    let expected: [i8; 64] = [
        0, 0, -16, -23, -30, -37, -44, -51, -58, -1, -8, -15, -22, -29, -36, -43, -50, -57, -64,
        -7, -14, -21, -28, -35, -42, -49, -56, -63, -6, -13, -20, -27, -34, -41, -48, -55, -62, -5,
        -12, -19, -26, -33, -40, -47, -54, -61, -4, -11, -18, -25, -32, -39, -46, -53, -60, -3,
        -10, -17, -24, -31, -38, -45, -52, -59,
    ];

    let result =
        i8x64::simd_from(simd, values).shuffle_dyn_precise(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u16x8<S: Simd>(simd: S) {
    let values: [u16; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u16; 8] = [u16::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [u16; 8] = [0, 0, 8, 7, 6, 5, 4, 3];

    let result =
        u16x8::simd_from(simd, values).shuffle_dyn_precise(u16x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i16x8<S: Simd>(simd: S) {
    let values: [i16; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u16; 8] = [u16::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [i16; 8] = [0, 0, -8, -7, -6, -5, -4, -3];

    let result =
        i16x8::simd_from(simd, values).shuffle_dyn_precise(u16x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u16x16<S: Simd>(simd: S) {
    let values: [u16; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u16; 16] = [u16::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u16; 16] = [0, 0, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result =
        u16x16::simd_from(simd, values).shuffle_dyn_precise(u16x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i16x16<S: Simd>(simd: S) {
    let values: [i16; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u16; 16] = [u16::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i16; 16] = [
        0, 0, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result =
        i16x16::simd_from(simd, values).shuffle_dyn_precise(u16x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u16x32<S: Simd>(simd: S) {
    let values: [u16; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    let indices: [u16; 32] = [
        u16::MAX,
        32,
        15,
        22,
        29,
        4,
        11,
        18,
        25,
        0,
        7,
        14,
        21,
        28,
        3,
        10,
        17,
        24,
        31,
        6,
        13,
        20,
        27,
        2,
        9,
        16,
        23,
        30,
        5,
        12,
        19,
        26,
    ];
    let expected: [u16; 32] = [
        0, 0, 16, 23, 30, 5, 12, 19, 26, 1, 8, 15, 22, 29, 4, 11, 18, 25, 32, 7, 14, 21, 28, 3, 10,
        17, 24, 31, 6, 13, 20, 27,
    ];

    let result =
        u16x32::simd_from(simd, values).shuffle_dyn_precise(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i16x32<S: Simd>(simd: S) {
    let values: [i16; 32] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16, -17, -18, -19, -20,
        -21, -22, -23, -24, -25, -26, -27, -28, -29, -30, -31, -32,
    ];
    let indices: [u16; 32] = [
        u16::MAX,
        32,
        15,
        22,
        29,
        4,
        11,
        18,
        25,
        0,
        7,
        14,
        21,
        28,
        3,
        10,
        17,
        24,
        31,
        6,
        13,
        20,
        27,
        2,
        9,
        16,
        23,
        30,
        5,
        12,
        19,
        26,
    ];
    let expected: [i16; 32] = [
        0, 0, -16, -23, -30, -5, -12, -19, -26, -1, -8, -15, -22, -29, -4, -11, -18, -25, -32, -7,
        -14, -21, -28, -3, -10, -17, -24, -31, -6, -13, -20, -27,
    ];

    let result =
        i16x32::simd_from(simd, values).shuffle_dyn_precise(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u32x4<S: Simd>(simd: S) {
    let values: [u32; 4] = [1, 2, 3, 4];
    let indices: [u32; 4] = [u32::MAX, 4, 3, 2];
    let expected: [u32; 4] = [0, 0, 4, 3];

    let result =
        u32x4::simd_from(simd, values).shuffle_dyn_precise(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i32x4<S: Simd>(simd: S) {
    let values: [i32; 4] = [-1, -2, -3, -4];
    let indices: [u32; 4] = [u32::MAX, 4, 3, 2];
    let expected: [i32; 4] = [0, 0, -4, -3];

    let result =
        i32x4::simd_from(simd, values).shuffle_dyn_precise(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f32x4<S: Simd>(simd: S) {
    let values: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
    let indices: [u32; 4] = [u32::MAX, 4, 3, 2];
    let expected: [f32; 4] = [0.0, 0.0, 4.0, 3.0];

    let result =
        f32x4::simd_from(simd, values).shuffle_dyn_precise(u32x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u32x8<S: Simd>(simd: S) {
    let values: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u32; 8] = [u32::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [u32; 8] = [0, 0, 8, 7, 6, 5, 4, 3];

    let result =
        u32x8::simd_from(simd, values).shuffle_dyn_precise(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i32x8<S: Simd>(simd: S) {
    let values: [i32; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u32; 8] = [u32::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [i32; 8] = [0, 0, -8, -7, -6, -5, -4, -3];

    let result =
        i32x8::simd_from(simd, values).shuffle_dyn_precise(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f32x8<S: Simd>(simd: S) {
    let values: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let indices: [u32; 8] = [u32::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [f32; 8] = [0.0, 0.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0];

    let result =
        f32x8::simd_from(simd, values).shuffle_dyn_precise(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u32x16<S: Simd>(simd: S) {
    let values: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices: [u32; 16] = [u32::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [u32; 16] = [0, 0, 16, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11];

    let result =
        u32x16::simd_from(simd, values).shuffle_dyn_precise(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i32x16<S: Simd>(simd: S) {
    let values: [i32; 16] = [
        -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15, -16,
    ];
    let indices: [u32; 16] = [u32::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [i32; 16] = [
        0, 0, -16, -7, -14, -5, -12, -3, -10, -1, -8, -15, -6, -13, -4, -11,
    ];

    let result =
        i32x16::simd_from(simd, values).shuffle_dyn_precise(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f32x16<S: Simd>(simd: S) {
    let values: [f32; 16] = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
    ];
    let indices: [u32; 16] = [u32::MAX, 16, 15, 6, 13, 4, 11, 2, 9, 0, 7, 14, 5, 12, 3, 10];
    let expected: [f32; 16] = [
        0.0, 0.0, 16.0, 7.0, 14.0, 5.0, 12.0, 3.0, 10.0, 1.0, 8.0, 15.0, 6.0, 13.0, 4.0, 11.0,
    ];

    let result =
        f32x16::simd_from(simd, values).shuffle_dyn_precise(u32x16::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u64x2<S: Simd>(simd: S) {
    let values: [u64; 2] = [1, 2];
    let indices: [u64; 2] = [u64::MAX, 0];
    let expected: [u64; 2] = [0, 1];

    let result =
        u64x2::simd_from(simd, values).shuffle_dyn_precise(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i64x2<S: Simd>(simd: S) {
    let values: [i64; 2] = [-1, -2];
    let indices: [u64; 2] = [u64::MAX, 0];
    let expected: [i64; 2] = [0, -1];

    let result =
        i64x2::simd_from(simd, values).shuffle_dyn_precise(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u64x2_32bit_truncation<S: Simd>(simd: S) {
    let values: [u64; 2] = [10, 20];
    let indices: [u64; 2] = [4_294_967_297, 0];
    let expected: [u64; 2] = [0, 10];

    let result =
        u64x2::simd_from(simd, values).shuffle_dyn_precise(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f64x2<S: Simd>(simd: S) {
    let values: [f64; 2] = [1.0, 2.0];
    let indices: [u64; 2] = [u64::MAX, 0];
    let expected: [f64; 2] = [0.0, 1.0];

    let result =
        f64x2::simd_from(simd, values).shuffle_dyn_precise(u64x2::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u64x4<S: Simd>(simd: S) {
    let values: [u64; 4] = [1, 2, 3, 4];
    let indices: [u64; 4] = [u64::MAX, 4, 3, 2];
    let expected: [u64; 4] = [0, 0, 4, 3];

    let result =
        u64x4::simd_from(simd, values).shuffle_dyn_precise(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i64x4<S: Simd>(simd: S) {
    let values: [i64; 4] = [-1, -2, -3, -4];
    let indices: [u64; 4] = [u64::MAX, 4, 3, 2];
    let expected: [i64; 4] = [0, 0, -4, -3];

    let result =
        i64x4::simd_from(simd, values).shuffle_dyn_precise(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f64x4<S: Simd>(simd: S) {
    let values: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
    let indices: [u64; 4] = [u64::MAX, 4, 3, 2];
    let expected: [f64; 4] = [0.0, 0.0, 4.0, 3.0];

    let result =
        f64x4::simd_from(simd, values).shuffle_dyn_precise(u64x4::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u64x8<S: Simd>(simd: S) {
    let values: [u64; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices: [u64; 8] = [u64::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [u64; 8] = [0, 0, 8, 7, 6, 5, 4, 3];

    let result =
        u64x8::simd_from(simd, values).shuffle_dyn_precise(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i64x8<S: Simd>(simd: S) {
    let values: [i64; 8] = [-1, -2, -3, -4, -5, -6, -7, -8];
    let indices: [u64; 8] = [u64::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [i64; 8] = [0, 0, -8, -7, -6, -5, -4, -3];

    let result =
        i64x8::simd_from(simd, values).shuffle_dyn_precise(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f64x8<S: Simd>(simd: S) {
    let values: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let indices: [u64; 8] = [u64::MAX, 8, 7, 6, 5, 4, 3, 2];
    let expected: [f64; 8] = [0.0, 0.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0];

    let result =
        f64x8::simd_from(simd, values).shuffle_dyn_precise(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_u8x64_crosses_blocks<S: Simd>(simd: S) {
    let values: [u8; 64] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
    ];
    let indices = [
        63, 48, 32, 16, 0, 15, 31, 47, 62, 49, 33, 17, 1, 14, 30, 46, 45, 29, 13, 2, 18, 34, 50,
        61, 60, 44, 28, 12, 3, 19, 35, 51, 52, 36, 20, 4, 11, 27, 43, 59, 58, 42, 26, 10, 5, 21,
        37, 53, 64, 65, 127, 128, 255, 54, 38, 22, 6, 9, 25, 41, 57, 56, 40, 24,
    ];
    let expected: [u8; 64] = [
        64, 49, 33, 17, 1, 16, 32, 48, 63, 50, 34, 18, 2, 15, 31, 47, 46, 30, 14, 3, 19, 35, 51,
        62, 61, 45, 29, 13, 4, 20, 36, 52, 53, 37, 21, 5, 12, 28, 44, 60, 59, 43, 27, 11, 6, 22,
        38, 54, 0, 0, 0, 0, 0, 55, 39, 23, 7, 10, 26, 42, 58, 57, 41, 25,
    ];

    let result =
        u8x64::simd_from(simd, values).shuffle_dyn_precise(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_i16x32_wide<S: Simd>(simd: S) {
    let values: [i16; 32] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32,
    ];
    let indices: [u16; 32] = [
        32, 26, 23, 20, 17, 37, 11, 8, 5, 2, 42, 28, 25, 22, 19, 47, 13, 10, 7, 4, 52, 30, 27, 24,
        21, 57, 15, 12, 9, 6, 62, 0,
    ];
    let expected: [i16; 32] = [
        0, 27, 24, 21, 18, 0, 12, 9, 6, 3, 0, 29, 26, 23, 20, 0, 14, 11, 8, 5, 0, 31, 28, 25, 22,
        0, 16, 13, 10, 7, 0, 1,
    ];

    let result =
        i16x32::simd_from(simd, values).shuffle_dyn_precise(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f32x8_crosses_blocks<S: Simd>(simd: S) {
    let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let indices = [7_u32, 0, 6, 1, 8, u32::MAX, 5, 2];
    let expected = [8.0, 1.0, 7.0, 2.0, 0.0, 0.0, 6.0, 3.0];

    let result =
        f32x8::simd_from(simd, values).shuffle_dyn_precise(u32x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_precise_f64x2_high_index<S: Simd>(simd: S) {
    let values = [1.25_f64, 2.5];
    let indices = [1_u64, u64::MAX];

    let result =
        f64x2::simd_from(simd, values).shuffle_dyn_precise(u64x2::simd_from(simd, indices));

    assert_eq!(*result, [2.5, 0.0]);
}

#[simd_test]
fn shuffle_dyn_precise_generic_bounds<S: Simd>(simd: S) {
    fn shuffle_float<S: Simd, V: SimdFloat<S>>(value: V, indices: V::Bits) -> V {
        value.shuffle_dyn_precise(indices)
    }

    let floats = f32x4::simd_from(simd, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        *shuffle_float(floats, u32x4::simd_from(simd, [1, 0, 4, 2])),
        [2.0, 1.0, 0.0, 3.0]
    );
}

#[simd_test]
fn shuffle_dyn_precise_u64x8_wide<S: Simd>(simd: S) {
    let values: [u64; 8] = [100, 101, 102, 103, 104, 105, 106, 107];
    let indices = [7_u64, 0, 6, 1, 8, u64::MAX, 5, 2];
    let expected = [107, 100, 106, 101, 0, 0, 105, 102];

    let result =
        u64x8::simd_from(simd, values).shuffle_dyn_precise(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}
