// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn swizzle_dyn_mask8x16<S: Simd>(simd: S) {
    let mask = mask8x16::from_bitmask(simd, 0xac35);
    let indices = u8x16::from_slice(
        simd,
        &[15, 0, 3, 2, 3, 16, 255, 127, 8, 7, 4, 1, 14, 13, 12, 128],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x7f1f, 0x240b);
    let lanes: [i8; 16] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask8x32<S: Simd>(simd: S) {
    let mask = mask8x32::from_bitmask(simd, 0xa5c3_5a3c);
    let indices = u8x32::from_slice(
        simd,
        &[
            31, 0, 3, 2, 3, 32, 255, 127, 8, 7, 4, 1, 30, 29, 28, 128, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 11, 10, 9,
        ],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0xffff_7f1f, 0xab86_241d);
    let lanes: [i8; 32] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask8x64<S: Simd>(simd: S) {
    let mask = mask8x64::from_bitmask(simd, 0x8123_4567_89ab_cdef);
    let indices = u8x64::from_slice(
        simd,
        &[
            63, 0, 3, 2, 3, 64, 255, 127, 8, 7, 4, 1, 62, 61, 60, 128, 15, 16, 17, 18, 19, 20, 21,
            22, 23, 24, 25, 26, 27, 11, 10, 9, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
            44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 5, 6, 7,
        ],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(
        result.to_bitmask() & 0xffff_ffff_ffff_7f1f,
        0xe246_8acf_7357_0b1f
    );
    let lanes: [i8; 64] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask16x8<S: Simd>(simd: S) {
    let mask = mask16x8::from_bitmask(simd, 0x96);
    let indices = u16x8::from_slice(simd, &[7, 0, 1, 8, u16::MAX, 3, 3, 32767]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x67, 0x5);
    let lanes: [i16; 8] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask16x16<S: Simd>(simd: S) {
    let mask = mask16x16::from_bitmask(simd, 0xa53c);
    let indices = u16x16::from_slice(
        simd,
        &[15, 0, 1, 16, u16::MAX, 3, 3, 32767, 8, 7, 6, 5, 4, 2, 2, 14],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0xff67, 0x7961);
    let lanes: [i16; 16] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask16x32<S: Simd>(simd: S) {
    let mask = mask16x32::from_bitmask(simd, 0x8123_4567);
    let indices = u16x32::from_slice(
        simd,
        &[
            31,
            0,
            3,
            2,
            3,
            32,
            u16::MAX,
            32767,
            8,
            7,
            4,
            1,
            30,
            29,
            28,
            32768,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            11,
            10,
            9,
        ],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0xffff_7f1f, 0x4246_090b);
    let lanes: [i16; 32] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask32x4<S: Simd>(simd: S) {
    let mask = mask32x4::from_bitmask(simd, 0xb);
    let indices = u32x4::from_slice(simd, &[3, 0, 4, u32::MAX]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x3, 0x3);
    let lanes: [i32; 4] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask32x8<S: Simd>(simd: S) {
    let mask = mask32x8::from_bitmask(simd, 0xb5);
    let indices = u32x8::from_slice(simd, &[7, 0, 6, 8, u32::MAX, 2, 2, 0x8000_0000]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x67, 0x63);
    let lanes: [i32; 8] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask32x16<S: Simd>(simd: S) {
    let mask = mask32x16::from_bitmask(simd, 0x8001);
    let indices = u32x16::from_slice(
        simd,
        &[
            15,
            0,
            14,
            16,
            u32::MAX,
            2,
            2,
            31,
            8,
            9,
            10,
            11,
            12,
            13,
            1,
            0x8000_0000,
        ],
    );
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x7f67, 0x3);
    let lanes: [i32; 16] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask64x2<S: Simd>(simd: S) {
    let mask = mask64x2::from_bitmask(simd, 0b10);
    let indices = u64x2::from_slice(simd, &[2, 1]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x2, 0x2);
    let lanes: [i64; 2] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));

    let swapped = mask.swizzle_dyn(u64x2::from_slice(simd, &[1, 0]));
    assert_eq!(swapped.to_bitmask(), 0x1);

    // A nonzero high dword is out of range; the result is arbitrary but canonical.
    let high_dword = mask.swizzle_dyn(u64x2::from_slice(simd, &[1_u64 << 32, u64::MAX]));
    let high_lanes: [i64; 2] = high_dword.into();
    assert!(high_lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask64x4<S: Simd>(simd: S) {
    let mask = mask64x4::from_bitmask(simd, 0b1010);
    let indices = u64x4::from_slice(simd, &[3, 0, 4, u64::MAX]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0x3, 0x1);
    let lanes: [i64; 4] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));

    // A nonzero high dword is out of range; out-of-range lanes are arbitrary,
    // but the in-range lanes still select lane zero.
    let high_dword = mask.swizzle_dyn(u64x4::from_slice(simd, &[1_u64 << 32, u64::MAX, 0, 0]));
    assert_eq!(high_dword.to_bitmask() & 0xc, 0);
    let high_lanes: [i64; 4] = high_dword.into();
    assert!(high_lanes.iter().all(|&lane| lane == 0 || lane == -1));
}

#[simd_test]
fn swizzle_dyn_mask64x8<S: Simd>(simd: S) {
    let mask = mask64x8::from_bitmask(simd, 0xa5);
    let indices = u64x8::from_slice(simd, &[7, 0, 8, 6, 63, u64::MAX, 2, 2]);
    let result = mask.swizzle_dyn(indices);
    // Out-of-range indices produce arbitrary lanes; check the in-range lanes.
    assert_eq!(result.to_bitmask() & 0xcb, 0xc3);
    let lanes: [i64; 8] = result.into();
    assert!(lanes.iter().all(|&lane| lane == 0 || lane == -1));
}
