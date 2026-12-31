// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn shuffle_dyn_u8x16<S: Simd>(simd: S) {
    let values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let indices = [15, 14, 0, 1, 16, 17, 31, 127, 128, 255, 8, 7, 6, 5, 4, 3];

    let result = u8x16::simd_from(simd, values).shuffle_dyn(u8x16::simd_from(simd, indices));

    for i in 0..16 {
        let index = indices[i] as usize;
        if index < 16 {
            assert_eq!(result[i], values[index], "output lane {i}");
        }
    }
}

#[simd_test]
fn shuffle_dyn_precise_u8x64_crosses_blocks<S: Simd>(simd: S) {
    let values = core::array::from_fn(|i| u8::try_from(i + 1).unwrap());
    let indices = [
        63, 48, 32, 16, 0, 15, 31, 47, 62, 49, 33, 17, 1, 14, 30, 46, 45, 29, 13, 2, 18, 34, 50,
        61, 60, 44, 28, 12, 3, 19, 35, 51, 52, 36, 20, 4, 11, 27, 43, 59, 58, 42, 26, 10, 5, 21,
        37, 53, 64, 65, 127, 128, 255, 54, 38, 22, 6, 9, 25, 41, 57, 56, 40, 24,
    ];
    let expected = core::array::from_fn(|i| {
        let index = indices[i] as usize;
        if index < 64 { values[index] } else { 0 }
    });

    let result =
        u8x64::simd_from(simd, values).shuffle_dyn_precise(u8x64::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_i16x8_unsigned_indices<S: Simd>(simd: S) {
    let values = [1, 2, 3, 4, 5, 6, 7, 8];
    let indices = [7, 0, 6, 1, 8, 32768, 65535, 3];

    let result = i16x8::simd_from(simd, values).shuffle_dyn(u16x8::simd_from(simd, indices));

    for i in 0..8 {
        let index = indices[i] as usize;
        if index < 8 {
            assert_eq!(result[i], values[index], "output lane {i}");
        }
    }
}

#[simd_test]
fn shuffle_dyn_precise_i16x32_wide<S: Simd>(simd: S) {
    let values = core::array::from_fn(|i| i16::try_from(i + 1).unwrap());
    let mut indices = [0_u16; 32];
    for (i, index) in indices.iter_mut().enumerate() {
        *index = if i % 5 == 0 {
            u16::try_from(32 + i).unwrap()
        } else {
            u16::try_from((31 - i) * 3 % 32).unwrap()
        };
    }
    let expected = core::array::from_fn(|i| {
        let index = indices[i] as usize;
        if index < 32 { values[index] } else { 0 }
    });

    let result =
        i16x32::simd_from(simd, values).shuffle_dyn_precise(u16x32::simd_from(simd, indices));

    assert_eq!(*result, expected);
}

#[simd_test]
fn shuffle_dyn_f32x4_crosses_lanes<S: Simd>(simd: S) {
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    let indices = [3_u32, 0, 2, 1];

    let result = f32x4::simd_from(simd, values).shuffle_dyn(u32x4::simd_from(simd, indices));

    assert_eq!(*result, [4.0, 1.0, 3.0, 2.0]);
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
fn shuffle_dyn_f32x16_wide<S: Simd>(simd: S) {
    let values = core::array::from_fn(|i| i as f32 + 16.0);
    let indices = core::array::from_fn(|i| {
        if i % 4 == 0 {
            15 - u32::try_from(i).unwrap()
        } else {
            u32::try_from((i * 5) % 16).unwrap()
        }
    });

    let result = f32x16::simd_from(simd, values).shuffle_dyn(u32x16::simd_from(simd, indices));

    for i in 0..16 {
        let index = indices[i] as usize;
        if index < 16 {
            assert_eq!(result[i], values[index], "output lane {i}");
        }
    }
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
fn shuffle_dyn_u64x4<S: Simd>(simd: S) {
    let values = [10_u64, 20, 30, 40];
    let indices = [3_u64, 1, 0, 2];

    let result = u64x4::simd_from(simd, values).shuffle_dyn(u64x4::simd_from(simd, indices));

    assert_eq!(*result, [40, 20, 10, 30]);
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

    for i in 0..16 {
        let index = indices[i] as usize;
        if index < 16 {
            assert_eq!(result[i], values[index], "output lane {i}");
        }
    }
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

    fn shuffle_float<S: Simd, V: SimdFloat<S>>(value: V, indices: V::Bits) -> V {
        value.shuffle_dyn_precise(indices)
    }

    fn shuffle_base<S: Simd, V: SimdBase<S>>(value: V, indices: V::Uints) -> V {
        value.shuffle_dyn(indices)
    }

    let ints = i32x4::simd_from(simd, [1, 2, 3, 4]);
    assert_eq!(
        *shuffle_int(ints, u32x4::simd_from(simd, [3, 2, 1, 0])),
        [4, 3, 2, 1]
    );

    let floats = f32x4::simd_from(simd, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        *shuffle_float(floats, u32x4::simd_from(simd, [1, 0, 4, 2])),
        [2.0, 1.0, 0.0, 3.0]
    );

    let bytes = u8x16::simd_from(simd, core::array::from_fn(|i| i as u8));
    let indices = u8x16::simd_from(simd, [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    assert_eq!(
        *shuffle_base(bytes, indices),
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    );
}

#[simd_test]
fn shuffle_dyn_precise_u64x8_wide<S: Simd>(simd: S) {
    let values = core::array::from_fn(|i| u64::try_from(i + 100).unwrap());
    let indices = [7_u64, 0, 6, 1, 8, u64::MAX, 5, 2];
    let expected = [107, 100, 106, 101, 0, 0, 105, 102];

    let result =
        u64x8::simd_from(simd, values).shuffle_dyn_precise(u64x8::simd_from(simd, indices));

    assert_eq!(*result, expected);
}
