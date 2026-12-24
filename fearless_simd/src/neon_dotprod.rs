// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use core::arch::aarch64::{uint8x16_t, uint32x4_t};

use crate::{Neon, u8x16, u32x4};

/// NEON with the `AArch64` integer dot-product extension.
#[derive(Clone, Copy, Debug)]
pub struct NeonDotProd(Neon);

impl NeonDotProd {
    /// Prove support for the integer dot-product instruction.
    #[inline]
    pub fn new(base: Neon) -> Option<Self> {
        #[cfg(feature = "std")]
        let supported = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(feature = "std"))]
        let supported = cfg!(target_feature = "dotprod");
        supported.then_some(Self(base))
    }

    /// Run a kernel with the dot-product feature enabled.
    #[inline]
    pub fn vectorize<R>(self, f: impl FnOnce(Self) -> R) -> R {
        // SAFETY: the token proves NEON and dotprod.
        unsafe { with_dotprod(self, f) }
    }

    /// Add the sum of each four unsigned byte products to the corresponding lane.
    #[inline]
    pub fn dot_quads(self, acc: u32x4<Neon>, a: u8x16<Neon>, b: u8x16<Neon>) -> u32x4<Neon> {
        // SAFETY: the token proves NEON and dotprod.
        unsafe { dot_quads(self.0, acc, a, b) }
    }
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn with_dotprod<R>(token: NeonDotProd, f: impl FnOnce(NeonDotProd) -> R) -> R {
    f(token)
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
fn dot_quads(base: Neon, acc: u32x4<Neon>, a: u8x16<Neon>, b: u8x16<Neon>) -> u32x4<Neon> {
    let mut acc: uint32x4_t = acc.into();
    let a: uint8x16_t = a.into();
    let b: uint8x16_t = b.into();
    // SAFETY: dotprod is enabled and all inputs are 128-bit registers.
    // The instruction only changes its inout accumulator and uses no memory.
    unsafe {
        core::arch::asm!(
            "udot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    crate::SimdFrom::simd_from(base, acc)
}

#[cfg(all(test, feature = "std"))]
#[test]
fn unsigned_dots_accumulate_in_groups_of_four() {
    use crate::{Level, SimdBase, SimdFrom};
    let Some(s) = Level::new().as_neon() else {
        return;
    };
    let Some(dot) = NeonDotProd::new(s) else {
        return;
    };
    let a = u8x16::simd_from(s, [1, 2, 3, 4, 0, 0, 0, 0, 1, 1, 1, 1, 255, 1, 0, 0]);
    let b = u8x16::simd_from(s, [2; 16]);
    let acc = u32x4::simd_from(s, [1, 2, 3, 4]);
    assert_eq!(dot.dot_quads(acc, a, b).as_slice(), [21, 2, 11, 516]);
}
