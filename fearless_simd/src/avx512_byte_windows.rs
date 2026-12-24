// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#[cfg(target_arch = "x86")]
use core::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64 as arch;

use crate::{Avx512, ExtractToken, SimdInto, u8x64, u64x8};

/// Extract independent byte-sized bit windows from 64-bit lanes.
pub trait Avx512ByteWindows {
    /// Each output byte takes eight bits starting at the low six bits
    /// of its control byte, wrapping within the corresponding u64 lane.
    fn byte_windows(self, controls: u8x64<Avx512>) -> u8x64<Avx512>;
}

impl Avx512ByteWindows for u64x8<Avx512> {
    #[inline(always)]
    fn byte_windows(self, controls: u8x64<Avx512>) -> u8x64<Avx512> {
        // SAFETY: this register's Avx512 token proves AVX512F and AVX512VBMI.
        unsafe { byte_windows(self, controls) }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512vbmi")]
unsafe fn byte_windows(value: u64x8<Avx512>, controls: u8x64<Avx512>) -> u8x64<Avx512> {
    let s = value.token();
    arch::_mm512_multishift_epi64_epi8(controls.into(), value.into()).simd_into(s)
}

#[cfg(all(test, feature = "std"))]
#[test]
fn byte_windows_wrap_within_each_word() {
    use crate::{Level, SimdBase, SimdFrom};
    let Some(s) = Level::new().as_avx512() else {
        return;
    };
    let words = core::array::from_fn(|i| 0xfedc_ba98_7654_3210_u64 ^ (1_u64 << i));
    let shifts = core::array::from_fn(|i| [0, 1, 7, 8, 56, 63, 64, 255][i % 8]);
    let result = u64x8::simd_from(s, words).byte_windows(u8x64::simd_from(s, shifts));
    for (i, &byte) in result.as_slice().iter().enumerate() {
        let rotated = words[i / 8].rotate_right(u32::from(shifts[i]));
        assert_eq!(byte, rotated.to_le_bytes()[0]);
    }
}
