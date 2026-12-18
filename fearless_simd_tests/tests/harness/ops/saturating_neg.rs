// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

// Saturating negation: for unsigned integers always returns zero,
// for signed integers negates normally except MIN maps to MAX.

#[simd_test]
fn saturating_neg_i8x16<S: Simd>(simd: S) {
    let data: [i8; 16] = [
        i8::MIN,
        i8::MAX,
        i8::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
    ];
    let a = i8x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i8::saturating_neg));
}

#[simd_test]
fn saturating_neg_i8x32<S: Simd>(simd: S) {
    let data: [i8; 32] = [
        i8::MIN,
        i8::MAX,
        i8::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        8,
        -8,
        9,
        -9,
        10,
        -10,
        11,
        -11,
        12,
        -12,
        13,
        -13,
        14,
        -14,
    ];
    let a = i8x32::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i8::saturating_neg));
}

#[simd_test]
fn saturating_neg_i8x64<S: Simd>(simd: S) {
    let data: [i8; 64] = [
        i8::MIN,
        i8::MAX,
        i8::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        8,
        -8,
        9,
        -9,
        10,
        -10,
        11,
        -11,
        12,
        -12,
        13,
        -13,
        14,
        -14,
        i8::MIN,
        i8::MAX,
        i8::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        8,
        -8,
        9,
        -9,
        10,
        -10,
        11,
        -11,
        12,
        -12,
        13,
        -13,
        14,
        -14,
    ];
    let a = i8x64::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i8::saturating_neg));
}

#[simd_test]
fn saturating_neg_i16x8<S: Simd>(simd: S) {
    let data: [i16; 8] = [i16::MIN, i16::MAX, i16::MIN + 1, 0, 1, -1, 2, -2];
    let a = i16x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i16::saturating_neg));
}

#[simd_test]
fn saturating_neg_i16x16<S: Simd>(simd: S) {
    let data: [i16; 16] = [
        i16::MIN,
        i16::MAX,
        i16::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
    ];
    let a = i16x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i16::saturating_neg));
}

#[simd_test]
fn saturating_neg_i16x32<S: Simd>(simd: S) {
    let data: [i16; 32] = [
        i16::MIN,
        i16::MAX,
        i16::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        8,
        -8,
        9,
        -9,
        10,
        -10,
        11,
        -11,
        12,
        -12,
        13,
        -13,
        14,
        -14,
    ];
    let a = i16x32::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i16::saturating_neg));
}

#[simd_test]
fn saturating_neg_i32x4<S: Simd>(simd: S) {
    let data: [i32; 4] = [i32::MIN, i32::MAX, i32::MIN + 1, 0];
    let a = i32x4::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i32::saturating_neg));
}

#[simd_test]
fn saturating_neg_i32x8<S: Simd>(simd: S) {
    let data: [i32; 8] = [i32::MIN, i32::MAX, i32::MIN + 1, 0, 1, -1, 2, -2];
    let a = i32x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i32::saturating_neg));
}

#[simd_test]
fn saturating_neg_i32x16<S: Simd>(simd: S) {
    let data: [i32; 16] = [
        i32::MIN,
        i32::MAX,
        i32::MIN + 1,
        0,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        4,
        -4,
        5,
        -5,
        6,
        -6,
    ];
    let a = i32x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i32::saturating_neg));
}

#[simd_test]
fn saturating_neg_i64x2<S: Simd>(simd: S) {
    let data: [i64; 2] = [i64::MIN, i64::MAX];
    let a = i64x2::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i64::saturating_neg));

    let data: [i64; 2] = [i64::MIN + 1, 0];
    let a = i64x2::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i64::saturating_neg));
}

#[simd_test]
fn saturating_neg_i64x4<S: Simd>(simd: S) {
    let data: [i64; 4] = [i64::MIN, i64::MAX, i64::MIN + 1, 0];
    let a = i64x4::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i64::saturating_neg));
}

#[simd_test]
fn saturating_neg_i64x8<S: Simd>(simd: S) {
    let data: [i64; 8] = [i64::MIN, i64::MAX, i64::MIN + 1, 0, 1, -1, 2, -2];
    let a = i64x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), data.map(i64::saturating_neg));
}

#[simd_test]
fn saturating_neg_u8x16<S: Simd>(simd: S) {
    let data: [u8; 16] = std::array::from_fn(|i| i as _);
    let a = u8x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 16]);
}

#[simd_test]
fn saturating_neg_u8x32<S: Simd>(simd: S) {
    let data: [u8; 32] = std::array::from_fn(|i| i as _);
    let a = u8x32::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 32]);
}

#[simd_test]
fn saturating_neg_u8x64<S: Simd>(simd: S) {
    let data: [u8; 64] = std::array::from_fn(|i| i as _);
    let a = u8x64::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 64]);
}

#[simd_test]
fn saturating_neg_u16x8<S: Simd>(simd: S) {
    let data: [u16; 8] = std::array::from_fn(|i| i as _);
    let a = u16x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 8]);
}

#[simd_test]
fn saturating_neg_u16x16<S: Simd>(simd: S) {
    let data: [u16; 16] = std::array::from_fn(|i| i as _);
    let a = u16x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 16]);
}

#[simd_test]
fn saturating_neg_u16x32<S: Simd>(simd: S) {
    let data: [u16; 32] = std::array::from_fn(|i| i as _);
    let a = u16x32::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 32]);
}

#[simd_test]
fn saturating_neg_u32x4<S: Simd>(simd: S) {
    let data: [u32; 4] = std::array::from_fn(|i| i as _);
    let a = u32x4::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 4]);
}

#[simd_test]
fn saturating_neg_u32x8<S: Simd>(simd: S) {
    let data: [u32; 8] = std::array::from_fn(|i| i as _);
    let a = u32x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 8]);
}

#[simd_test]
fn saturating_neg_u32x16<S: Simd>(simd: S) {
    let data: [u32; 16] = std::array::from_fn(|i| i as _);
    let a = u32x16::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 16]);
}

#[simd_test]
fn saturating_neg_u64x2<S: Simd>(simd: S) {
    let data: [u64; 2] = std::array::from_fn(|i| i as _);
    let a = u64x2::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 2]);
}

#[simd_test]
fn saturating_neg_u64x4<S: Simd>(simd: S) {
    let data: [u64; 4] = std::array::from_fn(|i| i as _);
    let a = u64x4::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 4]);
}

#[simd_test]
fn saturating_neg_u64x8<S: Simd>(simd: S) {
    let data: [u64; 8] = std::array::from_fn(|i| i as _);
    let a = u64x8::from_slice(simd, &data);
    assert_eq!(*a.saturating_neg(), [0; 8]);
}
