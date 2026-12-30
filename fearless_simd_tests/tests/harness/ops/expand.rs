// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn expand_all_widths<S: Simd>(simd: S) {
    macro_rules! check_width {
        ($bytes:ident, $mask:ident, $lanes:literal, $expand:ident, $expand_merge:ident) => {{
            let values: [u8; $lanes] = core::array::from_fn(|lane| (lane * 3 + 1) as u8);
            let merge: [u8; $lanes] = core::array::from_fn(|lane| 0xe0_u8.wrapping_add(lane as u8));
            let patterned_mask: u64 = (0..$lanes)
                .filter(|lane| lane % 3 == 0 || lane % 7 == 2)
                .fold(0, |mask, lane| mask | (1_u64 << lane));
            let values_vec = $bytes::simd_from(simd, values);
            let merge_vec = $bytes::simd_from(simd, merge);
            let all_lanes = u64::MAX >> (64 - $lanes);

            let repeated_byte_masks = (0_u64..=255).map(|byte_mask| {
                (0..($lanes / 8)).fold(0, |mask, block| mask | (byte_mask << (block * 8)))
            });
            for mask_bits in [0, 1, patterned_mask, all_lanes]
                .into_iter()
                .chain(repeated_byte_masks)
            {
                let mask = $mask::from_bitmask(simd, mask_bits);
                let mut expected = [0; $lanes];
                let mut expected_merge = merge;
                let mut input_lane = 0;
                for lane in 0..$lanes {
                    if mask_bits & (1_u64 << lane) != 0 {
                        expected[lane] = values[input_lane];
                        expected_merge[lane] = values[input_lane];
                        input_lane += 1;
                    }
                }

                assert_eq!(*simd.$expand(values_vec, mask), expected);
                assert_eq!(
                    *simd.$expand_merge(values_vec, mask, merge_vec),
                    expected_merge
                );
            }
        }};
    }

    check_width!(u8x16, mask8x16, 16, expand_u8x16, expand_merge_u8x16);
    check_width!(u8x32, mask8x32, 32, expand_u8x32, expand_merge_u8x32);
    check_width!(u8x64, mask8x64, 64, expand_u8x64, expand_merge_u8x64);
}

#[simd_test]
fn expand_u8x16_exhaustive_masks<S: Simd>(simd: S) {
    let values = [
        0, 255, 128, 1, 127, 254, 2, 253, 3, 252, 4, 251, 5, 250, 6, 249,
    ];
    let merge = [
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116,
    ];
    let values_vec = u8x16::simd_from(simd, values);
    let merge_vec = u8x16::simd_from(simd, merge);
    for bits in 0..=u16::MAX {
        let mask = mask8x16::from_bitmask(simd, u64::from(bits));
        let mut expected = [0; 16];
        let mut expected_merge = merge;
        let mut selected = 0;
        for lane in 0..16 {
            if bits & (1 << lane) != 0 {
                expected[lane] = values[selected];
                expected_merge[lane] = values[selected];
                selected += 1;
            }
        }
        assert_eq!(*values_vec.expand(mask), expected, "mask {bits:#06x}");
        assert_eq!(
            *values_vec.expand_merge(mask, merge_vec),
            expected_merge,
            "mask {bits:#06x}"
        );
    }
}

#[simd_test]
fn expand_bitmask_high_bits_ignored<S: Simd>(simd: S) {
    let values = [
        10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160,
    ];
    let merge = [1u8; 16];
    let values_vec = u8x16::simd_from(simd, values);
    let merge_vec = u8x16::simd_from(simd, merge);
    let bits = 0x1235u64;
    let polluted = bits | (0xdead_beef_u64 << 16);
    assert_eq!(
        *values_vec.expand_bitmask(bits),
        *simd.expand_bitmask_u8x16(values_vec, bits)
    );
    assert_eq!(
        *values_vec.expand_bitmask(polluted),
        *values_vec.expand_bitmask(bits)
    );
    assert_eq!(
        *values_vec.expand_merge_bitmask(polluted, merge_vec),
        *values_vec.expand_merge_bitmask(bits, merge_vec)
    );
    assert_eq!(
        *simd.expand_merge_bitmask_u8x16(values_vec, polluted, merge_vec),
        *values_vec.expand_merge_bitmask(bits, merge_vec)
    );
}

#[simd_test]
fn expand_bitmask_typed_and_wide<S: Simd>(simd: S) {
    let values = [1u16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let values_vec = u16x16::simd_from(simd, values);
    let bits = 0x00f3u64;
    let polluted = bits | (0xffff_u64 << 16);
    assert_eq!(
        *values_vec.expand_bitmask(polluted),
        *values_vec.expand_bitmask(bits)
    );
    assert_eq!(
        *simd.expand_bitmask_u16x16(values_vec, bits),
        *values_vec.expand_bitmask(bits)
    );

    let signed = i32x4::simd_from(simd, [-1, 2, -3, 4]);
    assert_eq!(*simd.expand_bitmask_i32x4(signed, 0b1010), [0, -1, 0, 2]);

    let floats = f32x4::simd_from(simd, [1.0, -2.0, 3.5, -4.25]);
    let float_merge = f32x4::simd_from(simd, [9.0; 4]);
    let expanded = floats.expand_merge_bitmask(0b0101, float_merge);
    assert_eq!(*expanded, [1.0, 9.0, -2.0, 9.0]);
}
