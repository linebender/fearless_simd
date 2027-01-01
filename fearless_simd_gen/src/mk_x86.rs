// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::arch::x86::{
    self, cast_ident, coarse_type, extend_intrinsic, float_compare_method, intrinsic_ident,
    op_suffix, pack_intrinsic, set1_intrinsic, simple_intrinsic, simple_sign_unaware_intrinsic,
    unpack_intrinsic,
};
use crate::generic::{
    byte_compact_op, compact_128_op, compact_uses_unsigned_default,
    concat_swizzle_dyn_precise_body, count_zeros_method, fallback_method, generic_block_combine,
    generic_block_split, generic_clamp_int, generic_classify, generic_mask_from_bitmask,
    generic_mask_from_vector, generic_mask_set, generic_mask_to_vector, generic_op,
    generic_op_name, generic_round, generic_saturating_abs_neg, generic_to_degrees_radians,
    integer_lane_mask_rotate, integer_lane_mask_splat_arg, recursive_swizzle_dyn_precise_body,
    reverse_method, reverse_vector_mask_method, shuffle_to_swizzle_method,
};
use crate::level::Level;
use crate::ops::{
    ElementDirection, NarrowingMode, Op, OpSig, Quantifier, SaturatingOp, SlideGranularity,
    relaxed_narrow_assertion, relaxed_narrow_method,
};
use crate::types::{ScalarType, VecType};
use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::{ToTokens as _, format_ident, quote};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum X86 {
    Sse2,
    Sse4_2,
    Avx2,
    Avx512,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Precision {
    Approx,
    Precise,
}

pub(crate) const SSE2_FEATURES: &str = "fxsr,sse,sse2";
pub(crate) const SSE4_2_FEATURES: &str = "fxsr,sse4.2,cmpxchg16b,popcnt";
pub(crate) const AVX2_FEATURES: &str =
    "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave";
pub(crate) const AVX512_FEATURES: &str = "adx,aes,avx512bitalg,avx512bw,avx512cd,avx512dq,avx512f,avx512ifma,avx512vbmi,avx512vbmi2,avx512vl,avx512vnni,avx512vpopcntdq,bmi1,bmi2,cmpxchg16b,fma,fxsr,gfni,lzcnt,movbe,pclmulqdq,popcnt,rdrand,rdseed,sha,vaes,vpclmulqdq,xsave,xsavec,xsaveopt,xsaves";

impl Level for X86 {
    fn name(&self) -> &'static str {
        match self {
            Self::Sse2 => "Sse2",
            Self::Sse4_2 => "Sse4_2",
            Self::Avx2 => "Avx2",
            Self::Avx512 => "Avx512",
        }
    }

    fn native_width(&self) -> usize {
        match self {
            Self::Sse2 => 128,
            Self::Sse4_2 => 128,
            Self::Avx2 => 256,
            Self::Avx512 => 512,
        }
    }

    fn max_block_size(&self) -> usize {
        self.native_width()
    }

    fn enabled_target_features(&self) -> Option<&'static str> {
        Some(match self {
            Self::Sse2 => SSE2_FEATURES,
            Self::Sse4_2 => SSE4_2_FEATURES,
            Self::Avx2 => AVX2_FEATURES,
            Self::Avx512 => AVX512_FEATURES,
        })
    }

    fn arch_ty(&self, vec_ty: &VecType) -> TokenStream {
        // AVX-512 masks are compact predicate registers, not vector registers.
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let bits = avx512_mask_register_bits(vec_ty);
            let name = format!("__mmask{bits}");
            return Ident::new(&name, Span::call_site()).into_token_stream();
        }

        let suffix = match (vec_ty.scalar, vec_ty.scalar_bits) {
            (ScalarType::Float, 32) => "",
            (ScalarType::Float, 64) => "d",
            (ScalarType::Float, _) => unimplemented!(),
            (ScalarType::Unsigned | ScalarType::Int | ScalarType::Mask, _) => "i",
        };
        let name = format!("__m{}{}", vec_ty.scalar_bits * vec_ty.len, suffix);
        Ident::new(&name, Span::call_site()).into_token_stream()
    }

    fn arch_storage_ty(&self, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            self.arch_ty(vec_ty)
        } else {
            vec_ty.aligned_wrapper_ty(|vec_ty| self.arch_ty(vec_ty), self.max_block_size())
        }
    }

    fn custom_mask_array_conversion(&self, vec_ty: &VecType) -> Option<TokenStream> {
        if *self != Self::Avx512 || vec_ty.scalar != ScalarType::Mask {
            return None;
        }

        Some(self.avx512_mask_array_conversion(vec_ty))
    }

    fn custom_mask_cast(&self, from_ty: &VecType, to_ty: &VecType) -> Option<TokenStream> {
        if *self != Self::Avx512 {
            return None;
        }
        // AVX512 masks are bitmasks, so masks of the same length are all the same.
        // This makes mask casts no-ops.
        assert_eq!(from_ty.len, to_ty.len);
        let to_name = to_ty.rust();
        Some(quote! {
            #to_name {
                val: from.val,
                simd: from.simd,
            }
        })
    }

    fn token_doc(&self) -> &'static str {
        match self {
            Self::Sse2 => {
                "A token for SSE2 intrinsics on `x86` and `x86_64`, representing the x86-64 baseline."
            }
            Self::Sse4_2 => {
                "A token for SSE4.2 intrinsics on `x86` and `x86_64`, representing the x86-64-v2 level."
            }
            Self::Avx2 => {
                "A token for AVX2 intrinsics on `x86` and `x86_64`, representing the x86-64-v3 level."
            }
            Self::Avx512 => {
                "A token for AVX-512 intrinsics on `x86` and `x86_64`, representing an Ice Lake feature level."
            }
        }
    }

    fn make_module_prelude(&self) -> TokenStream {
        let float_ext = if matches!(self, Self::Sse2 | Self::Sse4_2) {
            crate::mk_fallback::float_ext_prelude()
        } else {
            TokenStream::new()
        };

        quote! {
            #[cfg(target_arch = "x86")]
            use core::arch::x86::*;
            #[cfg(target_arch = "x86_64")]
            use core::arch::x86_64::*;
            use core::ops::*;
            #float_ext
        }
    }

    fn make_module_attrs(&self) -> TokenStream {
        if *self != Self::Avx512 {
            return TokenStream::new();
        }

        quote! {
            #![allow(
                clippy::identity_op,
                reason = "AVX-512 mask code is generated uniformly for all __mmask widths"
            )]
            #![allow(
                clippy::useless_conversion,
                reason = "AVX-512 mask code is generated uniformly for all __mmask widths"
            )]
        }
    }

    fn make_module_footer(&self) -> TokenStream {
        let alignr_helpers = self.dyn_alignr_helpers();
        let slide_helpers = match self {
            Self::Sse2 | Self::Sse4_2 => Self::sse_slide_helpers(self.token()),
            Self::Avx2 => Self::avx2_slide_helpers(),
            Self::Avx512 => TokenStream::new(),
        };

        quote! {
            #alignr_helpers
            #slide_helpers
        }
    }

    fn make_level_body(&self) -> TokenStream {
        let level_tok = self.token();

        quote! {
            Level::#level_tok(self)
        }
    }

    fn should_impl_arch_type_conversion(&self, ty: &VecType) -> bool {
        if *self == Self::Sse4_2 {
            return false; // already covered by SSE2 which has the same vector widths
        }

        let n_bits = ty.n_bits();
        // AVX-512 masks are not 512-bit vectors and need special handling
        if *self == Self::Avx512 && ty.scalar == ScalarType::Mask {
            return n_bits <= self.max_block_size();
        }

        n_bits <= self.max_block_size() && n_bits >= self.native_width()
    }

    fn should_use_bitmask_arch_type_conversion(&self, ty: &VecType) -> bool {
        *self == Self::Avx512 && ty.scalar == ScalarType::Mask
    }

    fn custom_arch_type_conversion(&self, ty: &VecType) -> Option<TokenStream> {
        if *self == Self::Avx512 || ty.scalar != ScalarType::Mask {
            return None;
        }

        let simd = ty.rust();
        let arch = self.arch_ty(ty);
        let lane_ty = ScalarType::Int.rust(ty.scalar_bits);
        let len = ty.len;

        Some(quote! {
            impl<S: Simd> SimdFrom<#arch, S> for #simd<S> {
                #[inline(always)]
                fn simd_from(simd: S, arch: #arch) -> Self {
                    let lanes: [#lane_ty; #len] =
                        crate::transmute::checked_transmute_copy(&arch);
                    lanes.simd_into(simd)
                }
            }
            impl<S: Simd> From<#simd<S>> for #arch {
                #[inline(always)]
                fn from(value: #simd<S>) -> Self {
                    let lanes: [#lane_ty; #len] = value.into();
                    crate::transmute::checked_transmute_copy(&lanes)
                }
            }
        })
    }

    fn make_impl_body(&self) -> TokenStream {
        let features = self
            .enabled_target_features()
            .expect("x86 SIMD levels always enable target features");
        let description_doc = match self {
            Self::Sse2 => {
                "Create a SIMD token proving that SSE2 is available.\n\n\
                 This is the baseline on x86-64 and i686 targets. On i586 it needs runtime detection."
            }
            Self::Sse4_2 => {
                "Create a SIMD token proving that the x86-64-v2 features are available."
            }
            Self::Avx2 => "Create a SIMD token proving that the x86-64-v3 features are available.",
            Self::Avx512 => {
                "Create a SIMD token proving that the Ice Lake AVX-512 features are available."
            }
        };
        let required_features = features.replace(',', "`, `");
        let safety_doc = format!(
            "When invoking this function through an `unsafe` block, the caller must ensure \
             that the current CPU supports `{required_features}`."
        );

        quote! {
            #[doc = #description_doc]
            ///
            /// Most users should safely obtain the token from [`Level::new`] instead of calling this function.
            ///
            /// This function can be called without an `unsafe` block from a function
            /// with all the required target features enabled via the `#[target_feature]` annotation.
            ///
            /// # Safety
            ///
            #[doc = #safety_doc]
            #[inline]
            #[target_feature(enable = #features)]
            pub const fn assume_supported() -> Self {
                Self { _private: () }
            }
        }
    }

    fn should_use_generic_op(&self, op: &Op, vec_ty: &VecType) -> bool {
        if *self == Self::Avx512
            && matches!(
                op.sig,
                OpSig::Slide {
                    granularity: SlideGranularity::WithinBlocks,
                    ..
                }
            )
            && vec_ty.scalar == ScalarType::Mask
            && vec_ty.n_bits() > 128
        {
            return true;
        }

        let should_use_generic = op.sig.should_use_generic_op(vec_ty, self.native_width());
        if !should_use_generic {
            return false;
        }

        match op.sig {
            OpSig::MaskFromBitmask => !self.has_specialized_mask_from_bitmask(vec_ty),
            OpSig::MaskToBitmask => !self.has_specialized_mask_to_bitmask(vec_ty),
            OpSig::MaskFromVector | OpSig::MaskToVector => !matches!(self, Self::Avx512),
            _ => true,
        }
    }

    fn has_native_simd_ne(&self, vec_ty: &VecType) -> bool {
        *self == Self::Avx512 || vec_ty.scalar == ScalarType::Float
    }

    fn make_method(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let Op { sig, method, .. } = op;
        let method_sig = op.simd_trait_method_sig(vec_ty);

        match sig {
            OpSig::Splat => self.handle_splat(op, vec_ty),
            OpSig::Compare => self.handle_compare(op, method, vec_ty),
            OpSig::Unary => self.handle_unary(op, method_sig, method, vec_ty),
            OpSig::Reduce { lane_op } => match lane_op {
                "add" => self.handle_reduce_sum(op, vec_ty),
                "mul" => self.handle_reduce_product(op, vec_ty),
                _ => self.handle_reduce_min_max(op, vec_ty, lane_op),
            },
            OpSig::RotateElements { direction } => {
                self.handle_mask_rotate_elements(op, vec_ty, direction)
            }
            OpSig::PairwiseWideningAdd { target_ty } => {
                self.handle_pairwise_widening_add(op, vec_ty, target_ty)
            }
            OpSig::PairwiseDotProduct { .. } => {
                if vec_ty.scalar == ScalarType::Int && vec_ty.scalar_bits == 16 {
                    let madd = intrinsic_ident("madd", "epi16", vec_ty.n_bits());
                    self.kernel_method(op, vec_ty, |token| {
                        quote! { #madd(a.into(), b.into()).simd_into(#token) }
                    })
                } else {
                    crate::generic::pairwise_dot_product_method(op, vec_ty)
                }
            }
            OpSig::WideningBinary { target_ty } => {
                self.handle_widening_binary(op, vec_ty, target_ty)
            }
            OpSig::Widen { target_ty } => self.handle_widen(op, vec_ty, target_ty),
            OpSig::Narrow { target_ty, mode } => self.handle_narrow(op, vec_ty, target_ty, mode),
            OpSig::Binary => self.handle_binary(op, method, vec_ty),
            OpSig::Shift => self.handle_shift(op, method, vec_ty),
            OpSig::Ternary => self.handle_ternary(op, method_sig, method, vec_ty),
            OpSig::Select => self.handle_select(op, vec_ty),
            OpSig::Combine { combined_ty } => self.handle_combine(op, vec_ty, &combined_ty),
            OpSig::Split { half_ty } => self.handle_split(op, vec_ty, &half_ty),
            OpSig::Zip { select_low } => self.handle_zip(op, vec_ty, select_low),
            OpSig::Unzip { select_even } => self.handle_unzip(op, vec_ty, select_even),
            OpSig::Slide { granularity } => self.handle_slide(method_sig, vec_ty, granularity),
            OpSig::SwizzleDynWithinBlocks => self.handle_swizzle_dyn_within_blocks(op, vec_ty),
            OpSig::SwizzleDyn => self.handle_swizzle_dyn(op, vec_ty),
            OpSig::SwizzleDynPrecise => self.handle_swizzle_dyn_precise(op, vec_ty),
            OpSig::ShuffleDyn | OpSig::ShuffleDynPrecise => self.handle_shuffle_dyn(op, vec_ty),
            OpSig::ConcatSwizzleDyn => self.handle_concat_swizzle_dyn(op, vec_ty),
            OpSig::ConcatSwizzleDynPrecise => self.handle_concat_swizzle_dyn_precise(op, vec_ty),
            OpSig::Compress { .. } | OpSig::Expand { .. } => {
                if *self == Self::Avx512 {
                    self.handle_avx512_compact_op(op, vec_ty)
                } else if *self == Self::Avx2
                    && vec_ty.n_bits() == 512
                    && matches!(vec_ty.scalar_bits, 32 | 64)
                {
                    self.handle_avx2_wide_dword_compact(op, vec_ty)
                } else if *self == Self::Avx2
                    && vec_ty.n_bits() == 256
                    && matches!(vec_ty.scalar_bits, 32 | 64)
                {
                    self.handle_avx2_dword_compact(op, vec_ty)
                } else if matches!(*self, Self::Sse4_2 | Self::Avx2)
                    && vec_ty.n_bits() == 128
                    && matches!(vec_ty.scalar_bits, 16 | 32 | 64)
                {
                    compact_128_op(op, vec_ty, None)
                } else if *vec_ty != vec_ty.bytes_ty() {
                    byte_compact_op(op, vec_ty)
                } else if matches!(*self, Self::Sse4_2 | Self::Avx2) && vec_ty.len == 16 {
                    self.handle_x86_compact_16(op, vec_ty)
                } else if *self == Self::Avx2 && matches!(sig, OpSig::Compress { .. }) {
                    self.handle_avx2_shuffle_compact(op, vec_ty)
                } else if matches!(*self, Self::Sse4_2 | Self::Avx2) {
                    self.handle_x86_wide_compact(op, vec_ty)
                } else {
                    generic_op(&op, vec_ty)
                }
            }
            OpSig::Cvt {
                target_ty,
                scalar_bits,
                precise,
            } => self.handle_cvt(op, vec_ty, target_ty, scalar_bits, precise),
            OpSig::MaskReduce {
                quantifier,
                condition,
            } => self.handle_mask_reduce(op, vec_ty, quantifier, condition),
            OpSig::MaskFromBitmask => self.handle_mask_from_bitmask(op, vec_ty),
            OpSig::MaskToBitmask => self.handle_mask_to_bitmask(op, vec_ty),
            OpSig::MaskFromVector => self.handle_mask_from_vector(op, vec_ty),
            OpSig::MaskToVector => self.handle_mask_to_vector(op, vec_ty),
            OpSig::MaskSet if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask => {
                self.handle_avx512_mask_set(method_sig, vec_ty)
            }
            OpSig::MaskSet => generic_mask_set(method_sig, vec_ty),
            OpSig::UnaryClassify => self.handle_unary_to_mask(op, method_sig, vec_ty),
            OpSig::LoadInterleaved {
                block_size,
                block_count,
            } => self.handle_load_interleaved(op, vec_ty, block_size, block_count),
            OpSig::StoreInterleaved {
                block_size,
                block_count,
            } => self.handle_store_interleaved(op, vec_ty, block_size, block_count),
            OpSig::Interleave => self.handle_interleave(op, vec_ty),
            OpSig::Deinterleave => self.handle_deinterleave(op, vec_ty),
        }
    }
}

fn mask_from_bitmask_bytes(vec_ty: &VecType) -> TokenStream {
    let lane_count = vec_ty.len;
    let bit_mask_128 = mask_bit_pattern_128();

    if lane_count <= 8 {
        return quote! {
            {
                let bit_bytes = _mm_set1_epi8(bits as i8);
                let bit_mask = #bit_mask_128;
                _mm_cmpeq_epi8(_mm_and_si128(bit_bytes, bit_mask), bit_mask)
            }
        };
    }

    if lane_count <= 16 {
        let shuffle = mask_byte_shuffle_128(lane_count);
        return quote! {
            {
                let bit_bytes = _mm_cvtsi32_si128(bits as i32);
                let bit_bytes = _mm_shuffle_epi8(bit_bytes, #shuffle);
                let bit_mask = #bit_mask_128;
                _mm_cmpeq_epi8(_mm_and_si128(bit_bytes, bit_mask), bit_mask)
            }
        };
    }

    assert_eq!(
        (vec_ty.n_bits(), vec_ty.scalar_bits, lane_count),
        (256, 8, 32),
        "only 32-lane masks need a 256-bit inverse movemask"
    );

    let shuffle = mask_byte_shuffle_256();
    let bit_mask = mask_bit_pattern_256();
    quote! {
        {
            let bit_bytes = _mm256_broadcastsi128_si256(_mm_cvtsi32_si128(bits as i32));
            let bit_bytes = _mm256_shuffle_epi8(bit_bytes, #shuffle);
            let bit_mask = #bit_mask;
            _mm256_cmpeq_epi8(_mm256_and_si256(bit_bytes, bit_mask), bit_mask)
        }
    }
}

fn mask_from_bitmask_lanes(vec_ty: &VecType) -> TokenStream {
    let lane_count = vec_ty.len;
    let scalar_bits = vec_ty.scalar_bits;

    match (vec_ty.n_bits(), scalar_bits) {
        (128, 16) => {
            let lanes = (0..lane_count).map(|i| {
                let bit = 1_u16 << i;
                signed_literal(bit.into(), 16)
            });
            quote! {
                {
                    let bit_lanes = _mm_set1_epi16(bits as i16);
                    let bit_mask = _mm_setr_epi16(#(#lanes),*);
                    _mm_cmpeq_epi16(_mm_and_si128(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        (256, 16) => {
            let lanes = (0..lane_count).map(|i| {
                let bit = 1_u16 << i;
                signed_literal(bit.into(), 16)
            });
            quote! {
                {
                    let bit_lanes = _mm256_set1_epi16(bits as i16);
                    let bit_mask = _mm256_setr_epi16(#(#lanes),*);
                    _mm256_cmpeq_epi16(_mm256_and_si256(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        (128, 32) => {
            let lanes = (0..lane_count).map(|i| {
                let bit = 1_u32 << i;
                signed_literal(bit.into(), 32)
            });
            quote! {
                {
                    let bit_lanes = _mm_set1_epi32(bits as i32);
                    let bit_mask = _mm_setr_epi32(#(#lanes),*);
                    _mm_cmpeq_epi32(_mm_and_si128(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        (256, 32) => {
            let lanes = (0..lane_count).map(|i| {
                let bit = 1_u32 << i;
                signed_literal(bit.into(), 32)
            });
            quote! {
                {
                    let bit_lanes = _mm256_set1_epi32(bits as i32);
                    let bit_mask = _mm256_setr_epi32(#(#lanes),*);
                    _mm256_cmpeq_epi32(_mm256_and_si256(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        (128, 64) => {
            assert_eq!(lane_count, 2, "128-bit 64-bit masks must have two lanes");
            quote! {
                {
                    let bit_lanes = _mm_set1_epi64x(bits.cast_signed());
                    let bit_mask = _mm_set_epi64x(2, 1);
                    _mm_cmpeq_epi64(_mm_and_si128(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        (256, 64) => {
            assert_eq!(lane_count, 4, "256-bit 64-bit masks must have four lanes");
            quote! {
                {
                    let bit_lanes = _mm256_set1_epi64x(bits.cast_signed());
                    let bit_mask = _mm256_set_epi64x(8, 4, 2, 1);
                    _mm256_cmpeq_epi64(_mm256_and_si256(bit_lanes, bit_mask), bit_mask)
                }
            }
        }
        _ => unimplemented!(),
    }
}

fn mask_from_bitmask_wide_avx2(vec_ty: &VecType, simd: &Ident) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        512,
        "only 512-bit masks use direct wide AVX2 bitmask lowering"
    );
    assert!(
        matches!(vec_ty.scalar_bits, 32 | 64),
        "only 32-bit and 64-bit AVX2 masks use direct wide lowering"
    );

    let ty = vec_ty.rust();
    let lanes_per_chunk = 256 / vec_ty.scalar_bits;
    let chunks = (0..2).map(|chunk| {
        let chunk_start = chunk * lanes_per_chunk;
        match vec_ty.scalar_bits {
            32 => {
                let lanes = (0..lanes_per_chunk).map(|i| {
                    let bit = 1_u32 << (chunk_start + i);
                    signed_literal(bit.into(), 32)
                });
                quote! {
                    {
                        let bit_mask = _mm256_setr_epi32(#(#lanes),*);
                        _mm256_cmpeq_epi32(_mm256_and_si256(bit_lanes, bit_mask), bit_mask)
                    }
                }
            }
            64 => {
                let lanes = (0..lanes_per_chunk).rev().map(|i| {
                    let bit = 1_u64 << (chunk_start + i);
                    signed_literal(bit, 64)
                });
                quote! {
                    {
                        let bit_mask = _mm256_set_epi64x(#(#lanes),*);
                        _mm256_cmpeq_epi64(_mm256_and_si256(bit_lanes, bit_mask), bit_mask)
                    }
                }
            }
            _ => unreachable!(),
        }
    });
    let set1 = match vec_ty.scalar_bits {
        32 => quote! { _mm256_set1_epi32(bits as i32) },
        64 => quote! { _mm256_set1_epi64x(bits.cast_signed()) },
        _ => unreachable!(),
    };

    quote! {
        {
            let bit_lanes = #set1;
            #ty {
                val: crate::support::Aligned512([#(#chunks),*]),
                simd: #simd,
            }
        }
    }
}

fn mask_from_bitmask_wide_bytes(
    native_width: usize,
    vec_ty: &VecType,
    simd: &Ident,
) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        512,
        "only 512-bit masks use direct wide byte-mask lowering"
    );
    assert_eq!(
        vec_ty.scalar_bits, 8,
        "only mask8x64 uses direct wide byte-mask lowering"
    );

    let ty = vec_ty.rust();
    match native_width {
        128 => {
            let bit_mask = mask_bit_pattern_128();
            let chunks = (0..4).map(|chunk| {
                let shuffle = mask_byte_shuffle_128_offset(16, chunk * 2);
                quote! {
                    {
                        let bit_bytes = _mm_shuffle_epi8(bit_bytes, #shuffle);
                        _mm_cmpeq_epi8(_mm_and_si128(bit_bytes, bit_mask), bit_mask)
                    }
                }
            });

            quote! {
                {
                    let bit_bytes = _mm_set1_epi64x(bits.cast_signed());
                    let bit_mask = #bit_mask;
                    #ty {
                        val: crate::support::Aligned512([#(#chunks),*]),
                        simd: #simd,
                    }
                }
            }
        }
        256 => {
            let bit_mask = mask_bit_pattern_256();
            let chunks = (0..2).map(|chunk| {
                let shuffle = mask_byte_shuffle_256_offset(chunk * 4);
                quote! {
                    {
                        let bit_bytes = _mm256_shuffle_epi8(bit_bytes, #shuffle);
                        _mm256_cmpeq_epi8(_mm256_and_si256(bit_bytes, bit_mask), bit_mask)
                    }
                }
            });

            quote! {
                {
                    let bit_bytes = _mm256_set1_epi64x(bits.cast_signed());
                    let bit_mask = #bit_mask;
                    #ty {
                        val: crate::support::Aligned512([#(#chunks),*]),
                        simd: #simd,
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

fn mask_to_bitmask_words(native_width: usize, vec_ty: &VecType) -> TokenStream {
    assert_eq!(
        vec_ty.scalar_bits, 16,
        "only 16-bit masks use word packing to produce bitmasks"
    );

    match (native_width, vec_ty.n_bits()) {
        (128 | 256, 128) => quote! {
            {
                let packed = _mm_packs_epi16(a.into(), a.into());
                _mm_movemask_epi8(packed) as u8 as u64
            }
        },
        (128, 256) => quote! {
            {
                let packed = _mm_packs_epi16(a.val.0[0], a.val.0[1]);
                _mm_movemask_epi8(packed) as u32 as u64
            }
        },
        (128, 512) => quote! {
            {
                let lo = _mm_packs_epi16(a.val.0[0], a.val.0[1]);
                let hi = _mm_packs_epi16(a.val.0[2], a.val.0[3]);
                let lo = _mm_movemask_epi8(lo) as u32 as u64;
                let hi = _mm_movemask_epi8(hi) as u32 as u64;
                lo | (hi << 16usize)
            }
        },
        (256, 256) => quote! {
            {
                let halves: [__m128i; 2usize] = crate::transmute::checked_transmute_copy(&a.val.0);
                let packed = _mm_packs_epi16(halves[0], halves[1]);
                _mm_movemask_epi8(packed) as u32 as u64
            }
        },
        (256, 512) => quote! {
            {
                let lo = _mm256_movemask_epi8(a.val.0[0]) as u32;
                let hi = _mm256_movemask_epi8(a.val.0[1]) as u32;
                let lo = _pext_u32(lo, 0x5555_5555u32) as u64;
                let hi = _pext_u32(hi, 0x5555_5555u32) as u64;
                lo | (hi << 16usize)
            }
        },
        _ => unimplemented!(),
    }
}

fn mask_bit_pattern_128() -> TokenStream {
    let lanes = (0..16).map(|i| {
        let bit = 1_u8 << (i % 8);
        signed_literal(bit.into(), 8)
    });
    quote! { _mm_setr_epi8(#(#lanes),*) }
}

fn mask_bit_pattern_256() -> TokenStream {
    let lanes = (0..32).map(|i| {
        let bit = 1_u8 << (i % 8);
        signed_literal(bit.into(), 8)
    });
    quote! { _mm256_setr_epi8(#(#lanes),*) }
}

fn mask_byte_shuffle_128_offset(lane_count: usize, byte_offset: usize) -> TokenStream {
    let lanes = (0..16).map(|i| {
        let byte = u8::try_from(byte_offset + i.min(lane_count - 1) / 8)
            .expect("SSE byte shuffle index must fit in u8");
        signed_literal(byte.into(), 8)
    });
    quote! { _mm_setr_epi8(#(#lanes),*) }
}

fn mask_byte_shuffle_128(lane_count: usize) -> TokenStream {
    mask_byte_shuffle_128_offset(lane_count, 0)
}

fn mask_byte_shuffle_256_offset(byte_offset: usize) -> TokenStream {
    let lanes = (0..32).map(|i| {
        let byte =
            u8::try_from(byte_offset + i / 8).expect("AVX2 byte shuffle index must fit in u8");
        signed_literal(byte.into(), 8)
    });
    quote! { _mm256_setr_epi8(#(#lanes),*) }
}

fn mask_byte_shuffle_256() -> TokenStream {
    mask_byte_shuffle_256_offset(0)
}

fn signed_literal(value: u64, bits: u32) -> TokenStream {
    assert!(
        bits <= 64,
        "signed literal width must fit in a primitive integer"
    );
    let shift = 64 - bits;
    let value = (value << shift).cast_signed() >> shift;
    if value < 0 {
        let magnitude = Literal::u64_unsuffixed(value.unsigned_abs());
        quote! { -#magnitude }
    } else {
        let value = Literal::u64_unsuffixed(value as u64);
        quote! { #value }
    }
}

/// Invert an SSE2 mask expression.
///
/// SSE2 has no vector NOT intrinsic, so we XOR the mask with an all-ones vector.
fn sse2_not_mask_expr(mask: TokenStream) -> TokenStream {
    quote! {
        {
            let all_ones = _mm_set1_epi8(-1);
            _mm_xor_si128(#mask, all_ones)
        }
    }
}

/// Build a signed or unsigned integer `>` comparison using packed signed comparisons.
///
/// 64-bit lanes require SSE4.2, and 256-bit vectors require AVX2. Unsigned
/// comparisons flip the sign bit in both operands, which preserves unsigned
/// ordering when interpreted as signed.
fn int_cmpgt_expr(vec_ty: &VecType, lhs: TokenStream, rhs: TokenStream) -> TokenStream {
    let gt = simple_sign_unaware_intrinsic("cmpgt", vec_ty);
    if vec_ty.scalar != ScalarType::Unsigned {
        return quote! { #gt(#lhs, #rhs) };
    }

    let set = set1_intrinsic(vec_ty);
    let xor = intrinsic_ident("xor", coarse_type(vec_ty), vec_ty.n_bits());
    let sign = match vec_ty.scalar_bits {
        8 => quote! { 0x80u8 },
        16 => quote! { 0x8000u16 },
        32 => quote! { 0x80000000u32 },
        64 => quote! { 0x8000000000000000u64 },
        _ => unimplemented!(),
    };

    quote! {
        {
            let sign_bit = #set(#sign.cast_signed());
            let lhs_signed = #xor(#lhs, sign_bit);
            let rhs_signed = #xor(#rhs, sign_bit);
            #gt(lhs_signed, rhs_signed)
        }
    }
}

/// Build an integer comparison expression that stays within SSE2.
///
/// Later x86 levels have richer comparisons, but SSE2 needs comparisons like
/// `<`, `<=`, and `>=` expressed in terms of signed `>` plus operand swapping
/// or mask inversion. Equality for 64-bit lanes is also synthesized from
/// 32-bit equality because SSE2 has no `_mm_cmpeq_epi64`.
fn sse2_int_compare_expr(method: &str, vec_ty: &VecType) -> TokenStream {
    match method {
        "simd_eq" if vec_ty.scalar_bits == 64 => quote! {
            {
                let eq32 = _mm_cmpeq_epi32(a.into(), b.into());
                let swapped = _mm_shuffle_epi32::<0b10_11_00_01>(eq32);
                _mm_and_si128(eq32, swapped)
            }
        },
        "simd_eq" => {
            let eq = simple_sign_unaware_intrinsic("cmpeq", vec_ty);
            quote! { #eq(a.into(), b.into()) }
        }
        "simd_lt" => int_cmpgt_expr(vec_ty, quote! { b.into() }, quote! { a.into() }),
        "simd_gt" => int_cmpgt_expr(vec_ty, quote! { a.into() }, quote! { b.into() }),
        "simd_le" => {
            let gt = int_cmpgt_expr(vec_ty, quote! { a.into() }, quote! { b.into() });
            sse2_not_mask_expr(gt)
        }
        "simd_ge" => {
            let gt = int_cmpgt_expr(vec_ty, quote! { b.into() }, quote! { a.into() });
            sse2_not_mask_expr(gt)
        }
        _ => unreachable!(),
    }
}

/// Select between two vectors using an SSE2 mask.
///
/// SSE2 predates `blendv`, but these masks are represented as all-zero or
/// all-one bits, so selection can be implemented as `(mask & true) |
/// (!mask & false)`.
fn sse2_select_expr(
    vec_ty: &VecType,
    mask: TokenStream,
    if_true: TokenStream,
    if_false: TokenStream,
) -> TokenStream {
    let and = intrinsic_ident("and", coarse_type(vec_ty), vec_ty.n_bits());
    let andnot = intrinsic_ident("andnot", coarse_type(vec_ty), vec_ty.n_bits());
    let or = intrinsic_ident("or", coarse_type(vec_ty), vec_ty.n_bits());

    quote! {
        #or(#and(#mask, #if_true), #andnot(#mask, #if_false))
    }
}

/// Build an integer min/max expression that is available on SSE2.
///
/// SSE2 has native min/max only for unsigned 8-bit and signed 16-bit lanes.
/// Other 8/16/32-bit integer min/max operations are synthesized with an SSE2
/// comparison and the bitwise select helper above.
fn sse2_min_max_expr(method: &str, vec_ty: &VecType) -> TokenStream {
    sse2_min_max_native_expr(method, vec_ty, quote! { a.into() }, quote! { b.into() })
}

/// Build an SSE2 integer min/max expression from operands that already evaluate
/// to native `__m128i` values.
fn sse2_min_max_native_expr(
    method: &str,
    vec_ty: &VecType,
    a: TokenStream,
    b: TokenStream,
) -> TokenStream {
    match (method, vec_ty.scalar, vec_ty.scalar_bits) {
        ("min", ScalarType::Unsigned, 8) | ("max", ScalarType::Unsigned, 8) => {
            let intrinsic = simple_intrinsic(method, vec_ty);
            quote! { #intrinsic(#a, #b) }
        }
        ("min", ScalarType::Int, 16) | ("max", ScalarType::Int, 16) => {
            let intrinsic = simple_intrinsic(method, vec_ty);
            quote! { #intrinsic(#a, #b) }
        }
        ("min" | "max", ScalarType::Int | ScalarType::Unsigned, 8 | 16 | 32) => {
            let gt = int_cmpgt_expr(vec_ty, quote! { a }, quote! { b });
            let select = if method == "max" {
                sse2_select_expr(vec_ty, quote! { gt }, quote! { a }, quote! { b })
            } else {
                sse2_select_expr(vec_ty, quote! { gt }, quote! { b }, quote! { a })
            };
            quote! {
                {
                    let a = #a;
                    let b = #b;
                    let gt = #gt;
                    #select
                }
            }
        }
        _ => unimplemented!(),
    }
}

/// Build the native expression used to combine one stage of a min/max reduction.
///
/// Keeping this in terms of the same helpers as the vertical operations ensures
/// that reductions inherit their NaN behavior. In particular, precise floating-
/// point reductions retain the explicit SSE2 NaN correction, use RANGE on
/// AVX-512, and use the regular x86 precise expression elsewhere.
fn x86_reduce_min_max_expr(level: X86, lane_op: &str, vec_ty: &VecType) -> TokenStream {
    if level == X86::Avx512
        && vec_ty.scalar == ScalarType::Float
        && matches!(lane_op, "min_precise" | "max_precise")
    {
        let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true);
        let range = intrinsic_ident("range", suffix, vec_ty.n_bits());
        let imm = if lane_op == "max_precise" {
            0b0101
        } else {
            0b0100
        };
        return quote! { #range::<#imm>(reduced, shifted) };
    }

    if level == X86::Sse2
        && vec_ty.scalar == ScalarType::Float
        && matches!(lane_op, "min_precise" | "max_precise")
    {
        let intrinsic = simple_intrinsic(
            if lane_op == "max_precise" {
                "max"
            } else {
                "min"
            },
            vec_ty,
        );
        let cmpunord = float_compare_method("unord", vec_ty);
        let select = sse2_select_expr(
            vec_ty,
            quote! { shifted_is_nan },
            quote! { reduced },
            quote! { intermediate },
        );
        return quote! {
            let intermediate = #intrinsic(reduced, shifted);
            let shifted_is_nan = #cmpunord(shifted, shifted);
            #select
        };
    }

    if level == X86::Sse2 && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
        return sse2_min_max_native_expr(lane_op, vec_ty, quote! { reduced }, quote! { shifted });
    }

    x86::expr(lane_op, vec_ty, &[quote! { reduced }, quote! { shifted }])
}

fn avx512_mask_register_bits(vec_ty: &VecType) -> usize {
    match vec_ty.len {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => unreachable!("SIMD masks never have more than 64 lanes"),
    }
}

fn avx512_mask_lane_bits(vec_ty: &VecType) -> TokenStream {
    if vec_ty.len == 64 {
        quote! { u64::MAX }
    } else {
        let bits = (1_u64 << vec_ty.len) - 1;
        quote! { #bits }
    }
}

fn avx512_mask_value_with_simd(
    vec_ty: &VecType,
    bits: TokenStream,
    simd: TokenStream,
) -> TokenStream {
    let ty = vec_ty.rust();
    let bits = if avx512_mask_register_bits(vec_ty) == 64 {
        bits
    } else {
        quote! { (#bits) as _ }
    };
    quote! {
        #ty {
            val: #bits,
            simd: #simd,
        }
    }
}

fn avx512_mask_value(vec_ty: &VecType, bits: TokenStream) -> TokenStream {
    avx512_mask_value_with_simd(vec_ty, bits, quote! { self })
}

fn avx512_mask_register_value_with_simd(
    vec_ty: &VecType,
    bits: TokenStream,
    simd: TokenStream,
) -> TokenStream {
    let ty = vec_ty.rust();
    quote! {
        #ty {
            val: #bits,
            simd: #simd,
        }
    }
}

fn avx512_mask_bits_expr(expr: TokenStream) -> TokenStream {
    quote! { u64::from((#expr).val) }
}

fn avx512_compare_op(method: &str) -> &'static str {
    match method {
        "simd_eq" => "cmpeq",
        "simd_ne" => "cmpneq",
        "simd_lt" => "cmplt",
        "simd_le" => "cmple",
        "simd_ge" => "cmpge",
        "simd_gt" => "cmpgt",
        _ => unreachable!(),
    }
}

fn avx512_float_compare_predicate(method: &str) -> i32 {
    // source for the values:
    // https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm_cmp_ps_mask
    match method {
        "simd_eq" => 0x00,
        "simd_ne" => 0x04,
        "simd_lt" => 0x11,
        "simd_le" => 0x12,
        "simd_ge" => 0x1D,
        "simd_gt" => 0x1E,
        "ord" => 0x07,
        "unord" => 0x03,
        _ => unreachable!(),
    }
}

fn avx512_mask_compare_expr(method: &str, vec_ty: &VecType) -> TokenStream {
    let lane_mask = avx512_mask_lane_bits(vec_ty);
    match method {
        "simd_eq" => quote! { !u64::from(a.val ^ b.val) & #lane_mask },
        "simd_ne" => quote! { u64::from(a.val ^ b.val) & #lane_mask },
        _ => unreachable!("masks only support equality and inequality comparisons"),
    }
}

fn avx512_permutex2var_intrinsic(vec_ty: &VecType) -> Ident {
    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
    intrinsic_ident("permutex2var", suffix, vec_ty.n_bits())
}

fn avx512_should_use_unzip_permutex2var(vec_ty: &VecType) -> bool {
    vec_ty.scalar != ScalarType::Mask
        && (vec_ty.n_bits() >= 256
            || (vec_ty.n_bits() == 128
                && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)))
}

fn avx512_permutexvar_intrinsic(vec_ty: &VecType) -> Ident {
    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
    intrinsic_ident("permutexvar", suffix, vec_ty.n_bits())
}

fn avx512_mask_blend_intrinsic(vec_ty: &VecType) -> Ident {
    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
    intrinsic_ident("mask_blend", suffix, vec_ty.n_bits())
}

/// Three-blend AVX2 implementation for selecting from a concatenated pair of 256-bit tables.
///
/// This uses one fewer live YMM register than the zeroing-shuffle-and-OR formulation and has better
/// throughput on anything but Haswell. It is slower on Haswell, which isn't relevant in 2026.
/// Keeping fewer temporaries live also avoids spilling a YMM register
/// after rustc inlines four copies into the 512-bit recursive expansion.
fn avx2_concat_swizzle_256_precise(
    a: TokenStream,
    b: TokenStream,
    indices: TokenStream,
) -> TokenStream {
    quote! {{
        let a = #a;
        let b = #b;
        let indices = #indices;
        let control = _mm256_adds_epu8(indices, _mm256_set1_epi8(0x40));
        let a_swapped = _mm256_permute2x128_si256::<0x01>(a, a);
        let b_swapped = _mm256_permute2x128_si256::<0x01>(b, b);

        let flip_high_lane = _mm256_set_m128i(
            _mm_set1_epi8(i8::MIN),
            _mm_setzero_si128(),
        );
        let select_remote = _mm256_xor_si256(
            _mm256_slli_epi16::<3>(control),
            flip_high_lane,
        );
        let from_a = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(a, control),
            _mm256_shuffle_epi8(a_swapped, control),
            select_remote,
        );
        let from_b = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(b, control),
            _mm256_shuffle_epi8(b_swapped, control),
            select_remote,
        );

        _mm256_blendv_epi8(from_a, from_b, _mm256_slli_epi16::<2>(control))
    }}
}

/// Select one 256-bit output half from a concatenated pair of 512-bit tables.
///
/// Zeroing shuffles select between the two input tables before blending between their halves.
/// Sharing the selectors across both tables needs only three blends per output half, rather
/// than the six needed when combining two independent 256-bit concat swizzles with OR.
fn avx2_concat_swizzle_512_half_precise(
    a: TokenStream,
    b: TokenStream,
    indices: TokenStream,
) -> TokenStream {
    quote! {{
        let a = #a;
        let b = #b;
        let indices = #indices;

        // Only indices 0..=63 leave the shuffle control's sign bit clear for a.
        // XOR with 64 maps 64..=127 to 0..=63 for b while preserving the low six
        // bits. Indices >= 128 zero both tables' shuffles, so OR combines them.
        let table_bias = _mm256_set1_epi8(64);
        let a_control = _mm256_adds_epu8(indices, table_bias);
        let b_control = _mm256_adds_epu8(
            _mm256_xor_si256(indices, table_bias),
            table_bias,
        );

        // Move each byte's bit 5 or bit 4 into its sign bit for the blends.
        // Bits crossing byte boundaries in these word shifts are ignored.
        let select_high = _mm256_slli_epi16::<2>(indices);
        let flip_high_lane = _mm256_set_m128i(
            _mm_set1_epi8(i8::MIN),
            _mm_setzero_si128(),
        );
        let select_remote = _mm256_xor_si256(
            _mm256_slli_epi16::<3>(indices),
            flip_high_lane,
        );

        let local_low = _mm256_or_si256(
            _mm256_shuffle_epi8(a[0], a_control),
            _mm256_shuffle_epi8(b[0], b_control),
        );
        let local_high = _mm256_or_si256(
            _mm256_shuffle_epi8(a[1], a_control),
            _mm256_shuffle_epi8(b[1], b_control),
        );
        let local = _mm256_blendv_epi8(local_low, local_high, select_high);

        let remote_low = _mm256_or_si256(
            _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x01>(a[0], a[0]), a_control),
            _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x01>(b[0], b[0]), b_control),
        );
        let remote_high = _mm256_or_si256(
            _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x01>(a[1], a[1]), a_control),
            _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x01>(b[1], b[1]), b_control),
        );
        let remote = _mm256_blendv_epi8(remote_low, remote_high, select_high);
        _mm256_blendv_epi8(local, remote, select_remote)
    }}
}

fn avx512_index_vector(vec_ty: &VecType, indices: impl IntoIterator<Item = usize>) -> TokenStream {
    let indices: Vec<usize> = indices.into_iter().collect();
    let n_bits = vec_ty.n_bits();
    let scalar_bits = vec_ty.scalar_bits;
    match (n_bits, scalar_bits) {
        (128, 8) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 8));
            quote! { _mm_setr_epi8(#(#lanes),*) }
        }
        (256, 8) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 8));
            quote! { _mm256_setr_epi8(#(#lanes),*) }
        }
        (512, 8) => {
            let lanes = indices
                .into_iter()
                .rev()
                .map(|i| signed_literal(i as u64, 8));
            quote! { _mm512_set_epi8(#(#lanes),*) }
        }
        (128, 16) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 16));
            quote! { _mm_setr_epi16(#(#lanes),*) }
        }
        (256, 16) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 16));
            quote! { _mm256_setr_epi16(#(#lanes),*) }
        }
        (512, 16) => {
            let lanes = indices
                .into_iter()
                .rev()
                .map(|i| signed_literal(i as u64, 16));
            quote! { _mm512_set_epi16(#(#lanes),*) }
        }
        (128, 32) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 32));
            quote! { _mm_setr_epi32(#(#lanes),*) }
        }
        (256, 32) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 32));
            quote! { _mm256_setr_epi32(#(#lanes),*) }
        }
        (512, 32) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 32));
            quote! { _mm512_setr_epi32(#(#lanes),*) }
        }
        (128, 64) => {
            let mut lanes = indices
                .into_iter()
                .map(|i| signed_literal(i as u64, 64))
                .collect::<Vec<_>>();
            lanes.reverse();
            quote! { _mm_set_epi64x(#(#lanes),*) }
        }
        (256, 64) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 64));
            quote! { _mm256_setr_epi64x(#(#lanes),*) }
        }
        (512, 64) => {
            let lanes = indices.into_iter().map(|i| signed_literal(i as u64, 64));
            quote! { _mm512_setr_epi64(#(#lanes),*) }
        }
        _ => unreachable!(),
    }
}

/// A lane-local `pshufb` mask that groups the even elements before the odd elements.
fn narrow_unzip_shuffle_mask(vec_ty: &VecType) -> TokenStream {
    let lane_mask = match vec_ty.scalar_bits {
        8 => quote! { 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },
        16 => quote! { 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15 },
        _ => unreachable!(),
    };

    match vec_ty.n_bits() {
        128 => quote! { _mm_setr_epi8(#lane_mask) },
        256 => quote! { _mm256_setr_epi8(#lane_mask, #lane_mask) },
        _ => unreachable!(),
    }
}

fn interleaved_load_indices(len: usize, block_count: usize) -> Vec<usize> {
    let stream_len = len / block_count;
    (0..block_count)
        .flat_map(|stream| (0..stream_len).map(move |i| i * block_count + stream))
        .collect()
}

fn interleaved_store_indices(len: usize, block_count: usize) -> Vec<usize> {
    let stream_len = len / block_count;
    (0..stream_len)
        .flat_map(|i| (0..block_count).map(move |stream| stream * stream_len + i))
        .collect()
}

fn shifted_mask_bits(shift: usize) -> TokenStream {
    if shift == 0 {
        quote! { mask_bits }
    } else {
        let shift = Literal::usize_unsuffixed(shift);
        quote! { mask_bits >> #shift }
    }
}

/// Emit the `PSHUFB` control construction for one 16-byte compact block.
fn compact_16_control(block_bits: TokenStream, suffix: &str) -> (TokenStream, Ident, Ident) {
    let low_mask = format_ident!("low_mask{suffix}");
    let high_mask = format_ident!("high_mask{suffix}");
    let low_control = format_ident!("low_control{suffix}");
    let high_control = format_ident!("high_control{suffix}");
    let control = format_ident!("control{suffix}");
    let low_count = format_ident!("low_count{suffix}");
    let setup = quote! {
        let #low_mask = (#block_bits) & 0xff;
        let #high_mask = (#block_bits) >> 8;
        let #low_control = crate::support::COMPRESS_8_CONTROLS[#low_mask];
        let #high_control = crate::support::COMPRESS_8_CONTROLS[#high_mask];
        // Selected indices are 0..=7; setting bit 3 offsets them by eight.
        // Inactive indices retain their high bit and still zero the shuffled byte.
        let #high_control = #high_control | 0x0808_0808_0808_0808;
        let #control = _mm_set_epi64x(#high_control.cast_signed(), #low_control.cast_signed());
        let #low_count = #low_mask.count_ones() as usize;
    };
    (setup, control, low_count)
}

/// Emit the `PSHUFB` control construction for one 16-byte expand block.
fn expand_16_control(block_bits: TokenStream) -> TokenStream {
    quote! {
        let low_mask = (#block_bits) & 0xff;
        let high_mask = (#block_bits) >> 8;
        let low_count = low_mask.count_ones() as u64;
        let low_control = crate::support::EXPAND_8_CONTROLS[low_mask];
        let high_control = crate::support::EXPAND_8_CONTROLS[high_mask];
        let high_base = low_count * 0x0101_0101_0101_0101;
        // Inactive controls are 0x80; adding at most eight cannot carry between
        // bytes or clear the zeroing bit. Selected controls remain in 0..=15.
        let high_control = high_control + high_base;
        let control = _mm_set_epi64x(high_control.cast_signed(), low_control.cast_signed());
    }
}

/// Convert 16-bit element indices into byte indices for an AVX2 shuffle.
///
/// AVX2 has native unsigned 16-bit minimum and packed 16-bit multiply, so each index is
/// clamped (when precise) and converted to two byte indices with two vector instructions.
fn avx2_shuffle_16_indices(
    vec_ty: &VecType,
    indices: &TokenStream,
    precise: bool,
    total_len: usize,
    token: &Ident,
    counter: &mut usize,
) -> TokenStream {
    if vec_ty.n_bits() > 256 {
        let index_ty = vec_ty.cast(ScalarType::Unsigned);
        let half_ty = VecType::new(ScalarType::Unsigned, 16, vec_ty.len / 2);
        let half_bytes_ty = VecType::new(ScalarType::Unsigned, 8, vec_ty.bytes_ty().len / 2);
        let split = generic_op_name("split", &index_ty);
        let combine = generic_op_name("combine", &half_bytes_ty);
        let low = format_ident!("shuffle_indices_low_{}", *counter);
        *counter += 1;
        let high = format_ident!("shuffle_indices_high_{}", *counter);
        *counter += 1;
        let low_bytes = format_ident!("shuffle_bytes_low_{}", *counter);
        *counter += 1;
        let high_bytes = format_ident!("shuffle_bytes_high_{}", *counter);
        *counter += 1;
        let low_converted = avx2_shuffle_16_indices(
            &half_ty,
            &quote! { #low },
            precise,
            total_len,
            token,
            counter,
        );
        let high_converted = avx2_shuffle_16_indices(
            &half_ty,
            &quote! { #high },
            precise,
            total_len,
            token,
            counter,
        );
        return quote! {{
            let (#low, #high) = #token.#split(#indices);
            let #low_bytes = #low_converted;
            let #high_bytes = #high_converted;
            #token.#combine(#low_bytes, #high_bytes)
        }};
    }

    let index_ty = vec_ty.cast(ScalarType::Unsigned);
    let index_name = index_ty.rust();
    let index_wrapper = index_ty.aligned_wrapper();
    let min = intrinsic_ident("min", "epu16", vec_ty.n_bits());
    let mul = intrinsic_ident("mullo", "epi16", vec_ty.n_bits());
    let add = intrinsic_ident("add", "epi16", vec_ty.n_bits());
    let set1 = intrinsic_ident("set1", "epi16", vec_ty.n_bits());
    let clamped = if precise {
        let len = Literal::i16_suffixed(i16::try_from(total_len).unwrap());
        quote! { let indices = #min(indices, #set1(#len)); }
    } else {
        TokenStream::new()
    };
    let coefficient = Literal::i16_suffixed(0x0202);
    let offsets = Literal::i16_suffixed(0x0100);
    quote! {{
        let indices = (#indices).val.0;
        #clamped
        let converted = #add(
            #mul(indices, #set1(#coefficient)),
            #set1(#offsets),
        );
        let converted = #index_name {
            val: #index_wrapper(converted),
            simd: #token,
        };
        Bytes::to_bytes(converted)
    }}
}

/// Convert element indices into byte indices for an SSE4.2 shuffle.
///
/// The 16/32-bit paths use packed multiply-add with native packed minimum for the precise
/// clamp. The 64-bit path has no packed multiply or unsigned minimum, so it replicates each
/// lane's low byte with PSHUFB, scales pairs of bytes with a 16-bit shift, and uses a bitmask
/// comparison plus blend for the precise clamp.
fn sse42_shuffle_indices(
    vec_ty: &VecType,
    indices: &TokenStream,
    precise: bool,
    total_len: usize,
    token: &Ident,
    counter: &mut usize,
) -> TokenStream {
    if vec_ty.n_bits() > 128 {
        let index_ty = vec_ty.cast(ScalarType::Unsigned);
        let half_ty = VecType::new(ScalarType::Unsigned, vec_ty.scalar_bits, vec_ty.len / 2);
        let half_bytes_ty = VecType::new(ScalarType::Unsigned, 8, vec_ty.bytes_ty().len / 2);
        let split = generic_op_name("split", &index_ty);
        let combine = generic_op_name("combine", &half_bytes_ty);
        let low = format_ident!("shuffle_indices_low_{}", *counter);
        *counter += 1;
        let high = format_ident!("shuffle_indices_high_{}", *counter);
        *counter += 1;
        let low_bytes = format_ident!("shuffle_bytes_low_{}", *counter);
        *counter += 1;
        let high_bytes = format_ident!("shuffle_bytes_high_{}", *counter);
        *counter += 1;
        let low_converted = sse42_shuffle_indices(
            &half_ty,
            &quote! { #low },
            precise,
            total_len,
            token,
            counter,
        );
        let high_converted = sse42_shuffle_indices(
            &half_ty,
            &quote! { #high },
            precise,
            total_len,
            token,
            counter,
        );
        return quote! {{
            let (#low, #high) = #token.#split(#indices);
            let #low_bytes = #low_converted;
            let #high_bytes = #high_converted;
            #token.#combine(#low_bytes, #high_bytes)
        }};
    }

    let width = vec_ty.scalar_bits / 8;
    if width == 1 {
        return indices.clone();
    }

    let index_ty = vec_ty.cast(ScalarType::Unsigned);
    let index_name = index_ty.rust();
    let index_wrapper = index_ty.aligned_wrapper();
    let bytes_ty = vec_ty.bytes_ty();
    let bytes_name = bytes_ty.rust();
    let bytes_wrapper = bytes_ty.aligned_wrapper();

    let clamped = if precise {
        match width {
            2 => {
                let len = Literal::i16_suffixed(i16::try_from(total_len).unwrap());
                quote! {
                    let indices = _mm_min_epu16(indices, _mm_set1_epi16(#len));
                }
            }
            4 => {
                let len = Literal::i32_suffixed(i32::try_from(total_len).unwrap());
                quote! {
                    let indices = _mm_min_epu32(indices, _mm_set1_epi32(#len));
                }
            }
            8 => {
                let invalid_mask = Literal::i64_suffixed(!i64::try_from(total_len - 1).unwrap());
                let sentinel = Literal::i64_suffixed(i64::try_from(total_len).unwrap());
                quote! {
                    let outside = _mm_and_si128(indices, _mm_set1_epi64x(#invalid_mask));
                    let valid = _mm_cmpeq_epi64(outside, _mm_setzero_si128());
                    let indices = _mm_blendv_epi8(_mm_set1_epi64x(#sentinel), indices, valid);
                }
            }
            _ => unreachable!(),
        }
    } else {
        TokenStream::new()
    };

    let conversion = match width {
        2 => {
            let coefficient = Literal::i16_suffixed(0x0202);
            let offsets = Literal::i16_suffixed(0x0100);
            quote! {
                let converted = _mm_add_epi16(
                    _mm_mullo_epi16(indices, _mm_set1_epi16(#coefficient)),
                    _mm_set1_epi16(#offsets),
                );
                let converted = #index_name {
                    val: #index_wrapper(converted),
                    simd: #token,
                };
                Bytes::to_bytes(converted)
            }
        }
        4 => {
            let coefficient = Literal::i32_suffixed(0x0404_0404);
            let offsets = Literal::i32_suffixed(0x0302_0100);
            quote! {
                let converted = _mm_add_epi32(
                    _mm_mullo_epi32(indices, _mm_set1_epi32(#coefficient)),
                    _mm_set1_epi32(#offsets),
                );
                let converted = #index_name {
                    val: #index_wrapper(converted),
                    simd: #token,
                };
                Bytes::to_bytes(converted)
            }
        }
        8 => {
            let replicate_control = (0..16)
                .map(|i| if i < 8 { 0_u8 } else { 8_u8 })
                .map(|b| Literal::i8_suffixed(i8::try_from(b).unwrap()));
            let offsets = (0..16)
                .map(|i| (i % 8) as u8)
                .map(|b| Literal::i8_suffixed(i8::try_from(b).unwrap()));
            quote! {
                let replicate_control = _mm_setr_epi8(#(#replicate_control),*);
                let offsets = _mm_setr_epi8(#(#offsets),*);
                let replicated = _mm_shuffle_epi8(indices, replicate_control);
                let scaled = _mm_slli_epi16::<3>(replicated);
                let converted = _mm_add_epi8(scaled, offsets);
                #bytes_name {
                    val: #bytes_wrapper(converted),
                    simd: #token,
                }
            }
        }
        _ => unreachable!(),
    };

    quote! {{
        let indices = (#indices).val.0;
        #clamped
        #conversion
    }}
}

impl X86 {
    /// Reuse native dword/qword compaction, joining the halves with register permutations.
    fn handle_avx2_wide_dword_compact(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(*self == Self::Avx2, "wide dword compaction requires AVX2");
        // Use the trait default that routes through unsigned int implementation.
        // Saves build time by not duplicating the complex implementation for every type.
        if vec_ty.scalar == ScalarType::Int {
            return TokenStream::new();
        }
        assert_eq!(vec_ty.n_bits(), 512, "requires two native AVX2 vectors");
        assert!(
            matches!(vec_ty.scalar_bits, 32 | 64),
            "requires dword/qword elements"
        );
        let vec = vec_ty.rust();
        let half = vec_ty.split_operand().unwrap().rust();
        let low_dwords = if vec_ty.scalar_bits == 32 {
            quote! { low_count }
        } else {
            quote! { low_count * 2 }
        };
        let split_mask = generic_op_name("split", &vec_ty.mask_ty());
        self.kernel_method(op, vec_ty, |token| {
            let body = match op.sig {
                OpSig::Compress { merge } => {
                    let empty = if merge {
                        quote! { merge }
                    } else if vec_ty.scalar == ScalarType::Float {
                        quote! { #vec::splat(#token, 0.0) }
                    } else {
                        quote! { #vec::splat(#token, 0) }
                    };
                    let all = Literal::u64_unsuffixed((1_u64 << vec_ty.len) - 1);
                    let compressed = quote! {
                        #vec {
                            val: crate::transmute::checked_transmute_copy(&[result_low, result_high]),
                            simd: #token,
                        }
                    };
                    let finish = if merge {
                        let mask_ty = vec_ty.mask_ty().rust();
                        let select = generic_op_name("select", vec_ty);
                        quote! {
                            let compressed = #compressed;
                            let count = low_count + high_mask.to_bitmask().count_ones() as usize;
                            let prefix = #mask_ty::from_bitmask(#token, (1u64 << count) - 1);
                            #token.#select(prefix, compressed, merge)
                        }
                    } else {
                        compressed
                    };
                    quote! {
                        let bits = mask.to_bitmask();
                        if bits == 0 { return #empty; }
                        if bits == #all { return values; }
                        let low = low.compress(low_mask);
                        let high = high.compress(high_mask);
                        let control: __m256i = crate::transmute::checked_transmute_copy(
                            &crate::support::compact_256::SHIFTS[#low_dwords],
                        );
                        let low_bits = crate::transmute::checked_transmute_copy(&low.val);
                        let high_bits = crate::transmute::checked_transmute_copy(&high.val);
                        let shifted = _mm256_permutevar8x32_epi32(high_bits, control);
                        // Negative controls identify the low half's selected prefix.
                        // The rotated high half fills the rest, spilling its tail
                        // into that same prefix of the second output register.
                        let result_low = _mm256_blendv_epi8(shifted, low_bits, control);
                        let result_high = _mm256_and_si256(shifted, _mm256_srai_epi32::<31>(control));
                        #finish
                    }
                }
                OpSig::Expand { merge } => {
                    let finish = if merge {
                        quote! {
                            let (low_merge, high_merge) = merge.split();
                            low.expand_merge(low_mask, low_merge)
                                .combine(high.expand_merge(high_mask, high_merge))
                        }
                    } else {
                        quote! { low.expand(low_mask).combine(high.expand(high_mask)) }
                    };
                    quote! {
                        // Assemble the packed window starting after the elements
                        // consumed by the low half. The same controls rotate both
                        // inputs; negative indices select from the low register.
                        let control: __m256i = crate::transmute::checked_transmute_copy(
                            &crate::support::compact_256::SHIFTS[8 - (#low_dwords)],
                        );
                        let low_bits = crate::transmute::checked_transmute_copy(&low.val);
                        let high_bits = crate::transmute::checked_transmute_copy(&high.val);
                        let from_low = _mm256_permutevar8x32_epi32(low_bits, control);
                        let from_high = _mm256_permutevar8x32_epi32(high_bits, control);
                        let packed = _mm256_blendv_epi8(from_high, from_low, control);
                        let high = #half {
                            val: crate::transmute::checked_transmute_copy(&packed),
                            simd: #token,
                        };
                        #finish
                    }
                }
                _ => unreachable!("only compact operations reuse the native halves"),
            };
            quote! {
                let (low_mask, high_mask) = #token.#split_mask(mask);
                let low_count = low_mask.to_bitmask().count_ones() as usize;
                let (low, high) = values.split();
                #body
            }
        })
    }

    /// Compact whole dwords/qwords with a single full-width AVX2 permutation.
    fn handle_avx2_dword_compact(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(*self == Self::Avx2, "dword compaction requires AVX2");
        if compact_uses_unsigned_default(op, vec_ty) {
            return TokenStream::new();
        }
        assert_eq!(vec_ty.n_bits(), 256, "requires one native AVX2 vector");
        assert!(
            matches!(vec_ty.scalar_bits, 32 | 64),
            "requires dword/qword elements"
        );
        let (expand, merge) = match op.sig {
            OpSig::Compress { merge } => (false, merge),
            OpSig::Expand { merge } => (true, merge),
            _ => unreachable!("only compact operations use dword permutations"),
        };
        let table = format_ident!(
            "{}_{}",
            if expand { "EXPAND" } else { "COMPRESS" },
            vec_ty.scalar_bits,
        );
        let to_bitmask = generic_op_name("to_bitmask", &vec_ty.mask_ty());
        let lane_mask = Literal::usize_unsuffixed((1 << vec_ty.len) - 1);
        let to_int = |value: TokenStream| {
            if vec_ty.scalar == ScalarType::Float {
                let cast = cast_ident(
                    ScalarType::Float,
                    ScalarType::Int,
                    vec_ty.scalar_bits,
                    vec_ty.scalar_bits,
                    256,
                );
                quote! { #cast(#value.into()) }
            } else {
                quote! { #value.into() }
            }
        };
        let values = to_int(quote! { values });
        let merge_value = to_int(quote! { merge });
        let finish = match (expand, merge) {
            (false, false) => quote! {
                _mm256_andnot_si256(_mm256_srai_epi32::<31>(control), reordered)
            },
            // Valid controls 0..7 have no byte sign bits; -1 selects the merge.
            (false, true) => quote! { _mm256_blendv_epi8(reordered, #merge_value, control) },
            // Expansion writes exactly the original mask lanes.
            (true, false) => quote! { _mm256_and_si256(reordered, mask.into()) },
            (true, true) => quote! { _mm256_blendv_epi8(#merge_value, reordered, mask.into()) },
        };
        let result = if vec_ty.scalar == ScalarType::Float {
            let cast = cast_ident(
                ScalarType::Int,
                ScalarType::Float,
                vec_ty.scalar_bits,
                vec_ty.scalar_bits,
                256,
            );
            quote! { #cast(result) }
        } else {
            quote! { result }
        };
        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let bits = #token.#to_bitmask(mask) as usize & #lane_mask;
                let control: __m256i = crate::transmute::checked_transmute_copy(
                    &crate::support::compact_256::#table[bits],
                );
                let reordered = _mm256_permutevar8x32_epi32(#values, control);
                let result = #finish;
                #result.simd_into(#token)
            }
        })
    }

    fn handle_x86_compact_16(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(
            matches!(*self, Self::Sse4_2 | Self::Avx2),
            "16-byte compact shuffles require SSE4.2 or AVX2"
        );
        assert_eq!(vec_ty.len, 16, "this handler is only for 16-byte vectors");
        let to_bitmask = generic_op_name("to_bitmask", &vec_ty.mask_ty());

        self.kernel_method(op, vec_ty, |token| match op.sig {
            OpSig::Compress { merge } => {
                let (setup, control, low_count) =
                    compact_16_control(quote! { usize::from(mask_bits) }, "");
                let finish = if merge {
                    quote! {
                        let count = mask_bits.count_ones() as usize;
                        let [prefix, _] = crate::transmute::checked_transmute_copy::<_, [__m128i; 2]>(
                            &crate::support::COMPACT_PREFIX_MASKS[count],
                        );
                        _mm_blendv_epi8(merge.into(), compressed, prefix).simd_into(#token)
                    }
                } else {
                    quote! { compressed.simd_into(#token) }
                };
                quote! {
                    let mask_bits = #token.#to_bitmask(mask) as u16;
                    #setup
                    let compacted = _mm_shuffle_epi8(values.into(), #control);
                    let splice = crate::support::COMPACT_8_SPLICE_CONTROLS[#low_count];
                    let splice = _mm_set_epi64x((splice >> 64) as i64, splice as i64);
                    let compressed = _mm_shuffle_epi8(compacted, splice);
                    #finish
                }
            }
            OpSig::Expand { merge } => {
                let setup = expand_16_control(quote! { usize::from(mask_bits) });
                let finish = if merge {
                    quote! {
                        _mm_blendv_epi8(merge.into(), expanded, mask.into()).simd_into(#token)
                    }
                } else {
                    quote! { expanded.simd_into(#token) }
                };
                quote! {
                    let mask_bits = #token.#to_bitmask(mask) as u16;
                    #setup
                    let expanded = _mm_shuffle_epi8(values.into(), control);
                    #finish
                }
            }
            _ => unreachable!("only compact operations use the x86 implementation"),
        })
    }

    fn handle_x86_wide_compact(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(
            matches!(*self, Self::Sse4_2 | Self::Avx2),
            "wide x86 compact requires SSE4.2 or AVX2"
        );
        assert!(
            matches!(vec_ty.len, 32 | 64),
            "wide x86 compact requires a 32- or 64-byte vector"
        );
        let vec = vec_ty.rust();
        let len = Literal::usize_unsuffixed(vec_ty.len);
        let block_count = vec_ty.len / 16;
        let to_bitmask = generic_op_name("to_bitmask", &vec_ty.mask_ty());
        let block_value = |name: &str, block: usize| {
            let name = format_ident!("{name}");
            match (*self, vec_ty.len) {
                (Self::Sse4_2, _) => {
                    let block = Literal::usize_unsuffixed(block);
                    quote! { #name.val.0[#block] }
                }
                (Self::Avx2, 32) if block == 0 => {
                    quote! { _mm256_castsi256_si128(#name.val.0) }
                }
                (Self::Avx2, 32) => quote! { _mm256_extracti128_si256::<1>(#name.val.0) },
                (Self::Avx2, 64) => {
                    let half = Literal::usize_unsuffixed(block / 2);
                    if block.is_multiple_of(2) {
                        quote! { _mm256_castsi256_si128(#name.val.0[#half]) }
                    } else {
                        quote! { _mm256_extracti128_si256::<1>(#name.val.0[#half]) }
                    }
                }
                _ => unreachable!(),
            }
        };

        self.kernel_method(op, vec_ty, |token| match op.sig {
            OpSig::Compress { merge } => {
                let compact_blocks = (0..block_count).map(|block| {
                    let shifted_mask = shifted_mask_bits(block * 16);
                    let values = block_value("values", block);
                    let (setup, control, low_count) = compact_16_control(quote! { block_bits }, "");
                    let advance = if merge || block + 1 < block_count {
                        quote! { output_lane += block_bits.count_ones() as usize; }
                    } else {
                        TokenStream::new()
                    };
                    quote! {
                        let block_bits = (#shifted_mask & 0xffff) as usize;
                        #setup
                        let compacted = _mm_shuffle_epi8(#values, #control);
                        let splice = crate::support::COMPACT_8_SPLICE_CONTROLS[#low_count];
                        let splice = _mm_set_epi64x((splice >> 64) as i64, splice as i64);
                        let compressed = _mm_shuffle_epi8(compacted, splice);
                        crate::transmute::checked_transmute_store(
                            compressed,
                            output[output_lane..].first_chunk_mut::<16>().unwrap(),
                        );
                        #advance
                    }
                });
                let finish = if merge {
                    let blend_blocks = (0..block_count).map(|block| {
                        let offset = Literal::usize_unsuffixed(block * 16);
                        let merge = block_value("merge", block);
                        quote! {
                            let remaining = output_lane.saturating_sub(#offset).min(16);
                            let [prefix, _] = crate::transmute::checked_transmute_copy::<_, [__m128i; 2]>(
                                &crate::support::COMPACT_PREFIX_MASKS[remaining],
                            );
                            let compressed = crate::transmute::checked_transmute_copy(
                                output[#offset..].first_chunk::<16>().unwrap(),
                            );
                            let blended = _mm_blendv_epi8(#merge, compressed, prefix);
                            crate::transmute::checked_transmute_store(
                                blended,
                                output[#offset..].first_chunk_mut::<16>().unwrap(),
                            );
                        }
                    });
                    quote! { #(#blend_blocks)* }
                } else {
                    TokenStream::new()
                };
                quote! {
                    let mask_bits = #token.#to_bitmask(mask);
                    let mut output = [0u8; #len];
                    let mut output_lane = 0;
                    #(#compact_blocks)*
                    #finish
                    #vec::simd_from(#token, output)
                }
            }
            OpSig::Expand { merge } => {
                let input = quote! { <[u8; #len]>::from(values) };
                let expand_blocks = (0..block_count).map(|block| {
                    // Each shuffle consumes one 128-bit mask. Extract it directly;
                    // a wide movemask would require extra scalar shifts to split it.
                    let mask = block_value("mask", block);
                    let offset = Literal::usize_unsuffixed(block * 16);
                    let setup = expand_16_control(quote! { block_bits });
                    let result = if merge {
                        let merge = block_value("merge", block);
                        quote! { _mm_blendv_epi8(#merge, expanded, #mask) }
                    } else {
                        quote! { expanded }
                    };
                    let advance = if block + 1 < block_count {
                        quote! { input_lane += block_bits.count_ones() as usize; }
                    } else {
                        TokenStream::new()
                    };
                    quote! {
                        let block_bits = _mm_movemask_epi8(#mask) as usize;
                        #setup
                        let packed = crate::transmute::checked_transmute_copy(
                            input[input_lane..].first_chunk::<16>().unwrap(),
                        );
                        let expanded = _mm_shuffle_epi8(packed, control);
                        let result = #result;
                        crate::transmute::checked_transmute_store(
                            result,
                            output[#offset..].first_chunk_mut::<16>().unwrap(),
                        );
                        #advance
                    }
                });
                quote! {
                    let input = #input;
                    let mut output = [0u8; #len];
                    let mut input_lane = 0;
                    #(#expand_blocks)*
                    #vec::simd_from(#token, output)
                }
            }
            _ => unreachable!("only compact operations use the x86 implementation"),
        })
    }

    fn handle_avx2_shuffle_compact(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(*self == Self::Avx2, "wide shuffle compact requires AVX2");
        assert!(
            matches!(vec_ty.len, 32 | 64),
            "wide shuffle compact requires a 32- or 64-byte vector"
        );
        let pair_count = vec_ty.len / 32;
        let to_bitmask = generic_op_name("to_bitmask", &vec_ty.mask_ty());

        self.kernel_method(op, vec_ty, |token| match op.sig {
            OpSig::Compress { merge } => {
                let vec = vec_ty.rust();
                let empty = if merge {
                    quote! { merge }
                } else {
                    quote! { #vec::splat(#token, 0) }
                };
                let all_bits = if vec_ty.len == 64 {
                    quote! { u64::MAX }
                } else {
                    let all_bits = Literal::u64_unsuffixed((1_u64 << vec_ty.len) - 1);
                    quote! { #all_bits }
                };
                // The 64-byte path has an additional cross-YMM stitching stage. Empty, full, and
                // single-bit masks can bypass nearly all of it and are more than twice as fast in
                // the corresponding mask-density benchmarks. The shorter 32-byte path does not
                // save enough work to justify these data-dependent branches.
                let edge_mask_fast_path = if vec_ty.len == 64 {
                    quote! {
                        if mask_bits == 0 || mask_bits == #all_bits {
                            return if mask_bits == 0 { #empty } else { values };
                        }
                    }
                } else {
                    TokenStream::new()
                };
                let single_lane_fast_path = if vec_ty.len == 64 {
                    let result = if merge {
                        quote! {
                            let low = _mm_insert_epi8::<0>(
                                _mm256_castsi256_si128(merge.val.0[0]),
                                i32::from(selected),
                            );
                            let first =
                                _mm256_inserti128_si256::<0>(merge.val.0[0], low);
                            u8x64 {
                                val: crate::support::Aligned512([first, merge.val.0[1]]),
                                simd: #token,
                            }
                        }
                    } else {
                        quote! {
                            let first = _mm256_set_epi64x(0, 0, 0, i64::from(selected));
                            u8x64 {
                                val: crate::support::Aligned512([first, _mm256_setzero_si256()]),
                                simd: #token,
                            }
                        }
                    };
                    quote! {
                        if mask_bits.is_power_of_two() {
                            let selected = values.as_array()[mask_bits.trailing_zeros() as usize];
                            return { #result };
                        }
                    }
                } else {
                    TokenStream::new()
                };
                let compact_pairs = (0..pair_count).map(|pair| {
                    let low_block = pair * 2;
                    let high_block = low_block + 1;
                    let low_shifted_mask = shifted_mask_bits(low_block * 16);
                    let high_shifted_mask = shifted_mask_bits(high_block * 16);
                    let input = if vec_ty.len == 32 {
                        quote! { values.val.0 }
                    } else {
                        let pair = Literal::usize_unsuffixed(pair);
                        quote! { values.val.0[#pair] }
                    };
                    let bits0 = format_ident!("block_bits_{low_block}");
                    let bits1 = format_ident!("block_bits_{high_block}");
                    let splice0 = format_ident!("splice_{low_block}");
                    let splice1 = format_ident!("splice_{high_block}");
                    let compressed_pair = format_ident!("compressed_{pair}");
                    let (setup0, control0, low_count0) =
                        compact_16_control(quote! { #bits0 }, &format!("_{low_block}"));
                    let (setup1, control1, low_count1) =
                        compact_16_control(quote! { #bits1 }, &format!("_{high_block}"));
                    let output_lane = if vec_ty.len == 32 && merge {
                        quote! {
                            let output_lane =
                                (#bits0.count_ones() + #bits1.count_ones()) as usize;
                        }
                    } else {
                        TokenStream::new()
                    };
                    let finish_pair = quote! {
                        let splice = crate::transmute::checked_transmute_copy(
                            &crate::support::COMPACT_16_SPLICE_CONTROLS
                                [#bits0.count_ones() as usize],
                        );
                        let compressed_low =
                            _mm256_permute2x128_si256::<0x80>(compressed, compressed);
                        let compressed_high =
                            _mm256_permute2x128_si256::<0x11>(compressed, compressed);
                        let #compressed_pair = _mm256_or_si256(
                            compressed_low,
                            _mm256_shuffle_epi8(compressed_high, splice),
                        );
                        #output_lane
                    };
                    quote! {
                        let #bits0 = (#low_shifted_mask & 0xffff) as usize;
                        #setup0

                        let #bits1 = (#high_shifted_mask & 0xffff) as usize;
                        #setup1

                        let control = _mm256_set_m128i(#control1, #control0);
                        let compacted = _mm256_shuffle_epi8(#input, control);
                        let splice = crate::support::COMPACT_8_SPLICE_CONTROLS[#low_count0];
                        let #splice0 = _mm_set_epi64x((splice >> 64) as i64, splice as i64);
                        let splice = crate::support::COMPACT_8_SPLICE_CONTROLS[#low_count1];
                        let #splice1 = _mm_set_epi64x((splice >> 64) as i64, splice as i64);
                        let splice = _mm256_set_m128i(#splice1, #splice0);
                        let compressed = _mm256_shuffle_epi8(compacted, splice);
                        #finish_pair
                    }
                });
                let stitch_pairs = if vec_ty.len == 64 {
                    let output_lane = if merge {
                        quote! { let output_lane = mask_bits.count_ones() as usize; }
                    } else {
                        TokenStream::new()
                    };
                    quote! {
                        let first_count =
                            (block_bits_0.count_ones() + block_bits_1.count_ones()) as usize;
                        let controls =
                            &crate::support::COMPACT_32_STITCH_CONTROLS[first_count];
                        let left_same = crate::transmute::checked_transmute_copy(&controls.left_same);
                        let left_cross = crate::transmute::checked_transmute_copy(&controls.left_cross);
                        let right_same = crate::transmute::checked_transmute_copy(&controls.right_same);
                        let right_cross = crate::transmute::checked_transmute_copy(&controls.right_cross);

                        let low_to_high =
                            _mm256_permute2x128_si256::<0x08>(compressed_1, compressed_1);
                        let shifted_left = _mm256_or_si256(
                            _mm256_shuffle_epi8(compressed_1, left_same),
                            _mm256_shuffle_epi8(low_to_high, left_cross),
                        );
                        let compressed_0 = _mm256_or_si256(compressed_0, shifted_left);

                        let high_to_low =
                            _mm256_permute2x128_si256::<0x81>(compressed_1, compressed_1);
                        let compressed_1 = _mm256_or_si256(
                            _mm256_shuffle_epi8(compressed_1, right_same),
                            _mm256_shuffle_epi8(high_to_low, right_cross),
                        );
                        #output_lane
                    }
                } else {
                    TokenStream::new()
                };
                let result_chunks = (0..pair_count).map(|pair| {
                    let offset = Literal::usize_unsuffixed(pair * 32);
                    let compressed = format_ident!("compressed_{pair}");
                    let result = format_ident!("result_{pair}");
                    if merge {
                        let remaining = if pair == 0 {
                            quote! { output_lane.min(32) }
                        } else {
                            quote! { output_lane.saturating_sub(#offset).min(32) }
                        };
                        let merge = if vec_ty.len == 32 {
                            quote! { merge.val.0 }
                        } else {
                            let pair = Literal::usize_unsuffixed(pair);
                            quote! { merge.val.0[#pair] }
                        };
                        quote! {
                            let prefix = crate::transmute::checked_transmute_copy(
                                &crate::support::COMPACT_PREFIX_MASKS[#remaining],
                            );
                            let #result = _mm256_blendv_epi8(#merge, #compressed, prefix);
                        }
                    } else {
                        quote! {
                            let #result = #compressed;
                        }
                    }
                });
                let finish = if vec_ty.len == 32 {
                    quote! { result_0.simd_into(#token) }
                } else {
                    quote! {
                        u8x64 {
                            val: crate::support::Aligned512([result_0, result_1]),
                            simd: #token,
                        }
                    }
                };
                quote! {
                    let mask_bits = #token.#to_bitmask(mask);
                    #edge_mask_fast_path
                    #single_lane_fast_path
                    #(#compact_pairs)*
                    #stitch_pairs
                    #(#result_chunks)*
                    #finish
                }
            }
            _ => unreachable!("only compact operations use the AVX2 implementation"),
        })
    }

    fn handle_avx512_compact_op(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert!(*self == Self::Avx512, "compact intrinsics require AVX-512");
        if matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Float) {
            // route through trait default to avoid duplicating the code for every type
            return TokenStream::new();
        }
        let prefix = match vec_ty.n_bits() {
            128 => "_mm",
            256 => "_mm256",
            512 => "_mm512",
            _ => unreachable!(),
        };
        let suffix = match (vec_ty.scalar, vec_ty.scalar_bits) {
            (ScalarType::Float, 32) => "ps".to_owned(),
            (ScalarType::Float, 64) => "pd".to_owned(),
            (ScalarType::Int | ScalarType::Unsigned, bits) => format!("epi{bits}"),
            _ => unreachable!("compact intrinsics require numeric vectors"),
        };
        let mask_ty = ScalarType::Unsigned.rust(avx512_mask_register_bits(vec_ty));
        let mask_bits = avx512_mask_bits_expr(quote! { mask });

        self.kernel_method(op, vec_ty, |token| match op.sig {
            OpSig::Compress { merge: false } => {
                let intrinsic = format_ident!("{prefix}_maskz_compress_{suffix}");
                quote! {
                    #intrinsic(#mask_bits as #mask_ty, values.into()).simd_into(#token)
                }
            }
            OpSig::Compress { merge: true } => {
                let intrinsic = format_ident!("{prefix}_mask_compress_{suffix}");
                quote! {
                    #intrinsic(merge.into(), #mask_bits as #mask_ty, values.into()).simd_into(#token)
                }
            }
            OpSig::Expand { merge: false } => {
                let intrinsic = format_ident!("{prefix}_maskz_expand_{suffix}");
                quote! {
                    #intrinsic(#mask_bits as #mask_ty, values.into()).simd_into(#token)
                }
            }
            OpSig::Expand { merge: true } => {
                let intrinsic = format_ident!("{prefix}_mask_expand_{suffix}");
                quote! {
                    #intrinsic(merge.into(), #mask_bits as #mask_ty, values.into()).simd_into(#token)
                }
            }
            _ => unreachable!(),
        })
    }

    fn handle_count_ones(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        match *self {
            Self::Avx512 => {
                let suffix = format!("epi{}", vec_ty.scalar_bits);
                let popcnt = intrinsic_ident("popcnt", &suffix, vec_ty.n_bits());
                self.kernel_method(op, vec_ty, |token| {
                    quote! { #popcnt(a.into()).simd_into(#token) }
                })
            }
            Self::Sse4_2 | Self::Avx2 => {
                let bits = vec_ty.n_bits();
                let set1_epi8 = intrinsic_ident("set1", "epi8", bits);
                let set1_epi16 = intrinsic_ident("set1", "epi16", bits);
                let setzero = intrinsic_ident("setzero", coarse_type(vec_ty), bits);
                let and = intrinsic_ident("and", coarse_type(vec_ty), bits);
                let shift = intrinsic_ident("srli", "epi16", bits);
                let shuffle = intrinsic_ident("shuffle", "epi8", bits);
                let add = intrinsic_ident("add", "epi8", bits);
                let maddubs = intrinsic_ident("maddubs", "epi16", bits);
                let madd = intrinsic_ident("madd", "epi16", bits);
                let sad = intrinsic_ident("sad", "epu8", bits);
                let lookup = match bits {
                    128 => quote! {
                        _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4)
                    },
                    256 => quote! {
                        _mm256_setr_epi8(
                            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                        )
                    },
                    _ => unreachable!(),
                };
                self.kernel_method(op, vec_ty, |token| {
                    let combine = match vec_ty.scalar_bits {
                        8 => quote! { byte_counts },
                        16 => quote! { #maddubs(byte_counts, #set1_epi8(1)) },
                        32 => quote! {
                            #madd(#maddubs(byte_counts, #set1_epi8(1)), #set1_epi16(1))
                        },
                        64 => quote! { #sad(byte_counts, #setzero()) },
                        _ => unreachable!(),
                    };
                    quote! {
                        let value = a.into();
                        let nibble_mask = #set1_epi8(0x0f);
                        let lookup = #lookup;
                        let low = #and(value, nibble_mask);
                        let high = #and(#shift::<4>(value), nibble_mask);
                        let byte_counts = #add(#shuffle(lookup, low), #shuffle(lookup, high));
                        #combine.simd_into(#token)
                    }
                })
            }
            Self::Sse2 => fallback_method(op, vec_ty),
        }
    }

    fn handle_count_zeros(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        match *self {
            Self::Sse2 => fallback_method(op, vec_ty), // slightly faster than going through the generic code
            Self::Sse4_2 | Self::Avx2 | Self::Avx512 => count_zeros_method(op, vec_ty),
        }
    }

    fn handle_swap_bytes(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let method_sig = op.simd_trait_method_sig(vec_ty);
        // swap_bytes is a noop for i8/u8
        if vec_ty.scalar_bits == 8 {
            return quote! { #method_sig { a } };
        }

        if *self == Self::Sse2 {
            // SSE2 approach swizzle_dyn_within_blocks isn't efficient on SSE2, so we're better
            // with a scalar fallback and letting the compiler auto-vectorize
            return fallback_method(op, vec_ty);
        }

        let bytes_vec = vec_ty.reinterpret(ScalarType::Unsigned, 8).rust();
        let bytes_ty = quote! { #bytes_vec<Self> };

        let block_indexes = match vec_ty.scalar_bits {
            16 => quote! { 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 },
            32 => quote! { 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 },
            64 => quote! { 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8 },
            _ => unreachable!(),
        };
        let indexes = match vec_ty.n_bits() {
            128 => block_indexes,
            256 => quote! { #block_indexes, #block_indexes },
            512 => quote! { #block_indexes, #block_indexes, #block_indexes, #block_indexes },
            _ => unreachable!(),
        };

        quote! {
            #method_sig {
                let indexes = <#bytes_ty>::simd_from(self, [#indexes]);
                a.swizzle_dyn_within_blocks(indexes)
            }
        }
    }

    pub(crate) fn handle_reduce_min_max(
        &self,
        op: Op,
        vec_ty: &VecType,
        lane_op: &str,
    ) -> TokenStream {
        assert_eq!(
            vec_ty.n_bits(),
            128,
            "wide reductions must use the generic 128-bit-grained implementation"
        );
        assert!(
            matches!(lane_op, "min" | "max" | "min_precise" | "max_precise"),
            "unexpected min/max reduction lane operation"
        );
        assert!(
            vec_ty.scalar != ScalarType::Mask,
            "min/max reductions only operate on numeric vectors"
        );

        // x86 has no packed i64/u64 min/max before AVX-512, and a scalar pair
        // is also the shortest fixed-depth reduction when AVX-512VL is present.
        if matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
            && vec_ty.scalar_bits == 64
        {
            assert!(
                matches!(lane_op, "min" | "max"),
                "precise integer reductions are forwarded to ordinary reductions"
            );
            let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
            let scalar_op = Ident::new(lane_op, Span::call_site());
            return self.kernel_method(op, vec_ty, |_| {
                quote! {
                    let lanes: [#scalar; 2] = a.into();
                    lanes[0].#scalar_op(lanes[1])
                }
            });
        }

        let mut stages = Vec::new();
        let mut shift_bytes = 8;
        let scalar_bytes = vec_ty.scalar_bits / 8;
        while shift_bytes >= scalar_bytes {
            let shift = Literal::i32_unsuffixed(i32::try_from(shift_bytes).unwrap());
            let shifted = match (vec_ty.scalar, vec_ty.scalar_bits) {
                (ScalarType::Float, 32) => quote! {
                    _mm_castsi128_ps(_mm_srli_si128::<#shift>(_mm_castps_si128(reduced)))
                },
                (ScalarType::Float, 64) => quote! {
                    _mm_castsi128_pd(_mm_srli_si128::<#shift>(_mm_castpd_si128(reduced)))
                },
                (ScalarType::Int | ScalarType::Unsigned, _) => {
                    quote! { _mm_srli_si128::<#shift>(reduced) }
                }
                _ => unreachable!("min/max reductions only operate on numeric vectors"),
            };
            let combine = x86_reduce_min_max_expr(*self, lane_op, vec_ty);
            stages.push(quote! {
                let shifted = #shifted;
                let reduced = { #combine };
            });
            shift_bytes /= 2;
        }

        let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
        let len = vec_ty.len;
        let arch_ty = self.arch_ty(vec_ty);
        let result = match (vec_ty.scalar, vec_ty.scalar_bits) {
            (ScalarType::Float, 32) => quote! { _mm_cvtss_f32(reduced) },
            (ScalarType::Float, 64) => quote! { _mm_cvtsd_f64(reduced) },
            (ScalarType::Int | ScalarType::Unsigned, _) => quote! {
                {
                    let lanes: [#scalar; #len] =
                        crate::transmute::checked_transmute_copy(&reduced);
                    lanes[0]
                }
            },
            _ => unreachable!("min/max reductions only operate on numeric vectors"),
        };

        self.kernel_method(op, vec_ty, |_| {
            quote! {
                let reduced: #arch_ty = a.into();
                #(#stages)*
                #result
            }
        })
    }

    pub(crate) fn handle_reduce_sum(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(
            vec_ty.n_bits(),
            128,
            "wide reductions must use the generic 128-bit-grained implementation"
        );

        match (vec_ty.scalar, vec_ty.scalar_bits) {
            (ScalarType::Float, 32) => self.kernel_method(op, vec_ty, |_| {
                quote! {
                    // _mm_hadd_ps is slower than shuffle followed by add
                    let a: __m128 = a.into();
                    let adjacent = _mm_add_ps(a, _mm_shuffle_ps::<0b10_11_00_01>(a, a));
                    _mm_cvtss_f32(_mm_add_ss(adjacent, _mm_movehl_ps(adjacent, adjacent)))
                }
            }),
            (ScalarType::Float, 64) => self.kernel_method(op, vec_ty, |_| {
                quote! {
                    let a: __m128d = a.into();
                    _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a)))
                }
            }),
            (ScalarType::Int | ScalarType::Unsigned, _) => {
                let add = simple_sign_unaware_intrinsic("add", vec_ty);
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let mut stages = Vec::new();
                let mut shift_bytes = 8;
                let scalar_bytes = vec_ty.scalar_bits / 8;
                while shift_bytes >= scalar_bytes {
                    let shift = Literal::i32_unsuffixed(i32::try_from(shift_bytes).unwrap());
                    stages.push(quote! {
                        let sum = #add(sum, _mm_srli_si128::<#shift>(sum));
                    });
                    shift_bytes /= 2;
                }
                self.kernel_method(op, vec_ty, |_| {
                    quote! {
                        let sum: __m128i = a.into();
                        #(#stages)*
                        let lanes: [#scalar; #len] =
                            crate::transmute::checked_transmute_copy(&sum);
                        lanes[0]
                    }
                })
            }
            _ => unreachable!("reduce_sum only operates on numeric vectors"),
        }
    }

    pub(crate) fn handle_reduce_product(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(
            vec_ty.n_bits(),
            128,
            "wide reductions must use the generic 128-bit-grained implementation"
        );

        match (vec_ty.scalar, vec_ty.scalar_bits) {
            (ScalarType::Float, 32) => self.kernel_method(op, vec_ty, |_| {
                quote! {
                    // _mm_hadd_ps has no multiplication equivalent, so explicitly multiply
                    // adjacent lanes before combining the two pair products.
                    let a: __m128 = a.into();
                    let adjacent = _mm_mul_ps(a, _mm_shuffle_ps::<0b10_11_00_01>(a, a));
                    _mm_cvtss_f32(_mm_mul_ss(adjacent, _mm_movehl_ps(adjacent, adjacent)))
                }
            }),
            (ScalarType::Float, 64) => self.kernel_method(op, vec_ty, |_| {
                quote! {
                    let a: __m128d = a.into();
                    _mm_cvtsd_f64(_mm_mul_sd(a, _mm_unpackhi_pd(a, a)))
                }
            }),
            (ScalarType::Int | ScalarType::Unsigned, 8) => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                self.kernel_method(op, vec_ty, |_| {
                    quote! {
                        let value: __m128i = a.into();
                        // Multiplication modulo 2^8 is sign-independent. Unpacking each byte
                        // with itself makes an i16 lane whose low byte is still the original
                        // value. Multiply corresponding lanes from the low and high halves,
                        // then use a balanced pshufd tree. Pollution in the high byte cannot
                        // affect the final low byte through the remaining i16 multiplications.
                        let product = _mm_mullo_epi16(
                            _mm_unpacklo_epi8(value, value),
                            _mm_unpackhi_epi8(value, value),
                        );
                        let product = _mm_mullo_epi16(
                            product,
                            _mm_shuffle_epi32::<0b11_10_11_10>(product),
                        );
                        let product = _mm_mullo_epi16(
                            product,
                            _mm_shuffle_epi32::<0b01_01_01_01>(product),
                        );
                        let product =
                            _mm_mullo_epi16(product, _mm_srli_epi32::<16>(product));
                        let lanes: [#scalar; #len] =
                            crate::transmute::checked_transmute_copy(&product);
                        lanes[0]
                    }
                })
            }
            (ScalarType::Int | ScalarType::Unsigned, 16) => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                self.kernel_method(op, vec_ty, |_| {
                    quote! {
                        let product: __m128i = a.into();
                        let product = _mm_mullo_epi16(
                            product,
                            _mm_shuffle_epi32::<0b11_10_11_10>(product),
                        );
                        let product = _mm_mullo_epi16(
                            product,
                            _mm_shuffle_epi32::<0b01_01_01_01>(product),
                        );
                        let product =
                            _mm_mullo_epi16(product, _mm_srli_epi32::<16>(product));
                        let lanes: [#scalar; #len] =
                            crate::transmute::checked_transmute_copy(&product);
                        lanes[0]
                    }
                })
            }
            // A scalar balanced leaf is both shorter and avoids depending on packed i32/i64
            // multiplication support that is absent from the lower x86 feature levels.
            (ScalarType::Int | ScalarType::Unsigned, 32 | 64) => fallback_method(op, vec_ty),
            _ => unreachable!("reduce_product only operates on numeric vectors"),
        }
    }

    pub(crate) fn handle_splat(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let lane_mask = avx512_mask_lane_bits(vec_ty);
            let result = avx512_mask_value(
                vec_ty,
                quote! {
                    if val { #lane_mask } else { 0 }
                },
            );
            let method_sig = op.simd_trait_method_sig(vec_ty);
            return quote! {
                #method_sig {
                    #result
                }
            };
        }
        let intrinsic = set1_intrinsic(vec_ty);
        let cast = match vec_ty.scalar {
            ScalarType::Unsigned => quote!(.cast_signed()),
            _ => quote!(),
        };
        let normalize_mask = integer_lane_mask_splat_arg(vec_ty);
        self.kernel_method(op, vec_ty, |token| {
            quote! {
                #normalize_mask
                #intrinsic(val #cast).simd_into(#token)
            }
        })
    }

    fn has_specialized_mask_from_bitmask(&self, vec_ty: &VecType) -> bool {
        if *self == Self::Avx512 {
            return true;
        }
        self.has_wide_byte_mask_from_bitmask(vec_ty) || self.has_wide_avx2_mask_from_bitmask(vec_ty)
    }

    fn has_wide_byte_mask_from_bitmask(&self, vec_ty: &VecType) -> bool {
        // 512-bit byte masks can be constructed directly from one broadcast, avoiding the
        // shift-and-rebroadcast shape from generic split/combine.
        *self != Self::Sse2
            && vec_ty.scalar == ScalarType::Mask
            && vec_ty.n_bits() == 512
            && vec_ty.scalar_bits == 8
    }

    fn has_wide_avx2_mask_from_bitmask(&self, vec_ty: &VecType) -> bool {
        // AVX2 can construct these 512-bit masks directly from one broadcast, avoiding the
        // split/combine shape that shifts and broadcasts each half separately.
        *self == Self::Avx2
            && vec_ty.scalar == ScalarType::Mask
            && vec_ty.n_bits() == 512
            && matches!(vec_ty.scalar_bits, 32 | 64)
    }

    fn has_specialized_mask_to_bitmask(&self, vec_ty: &VecType) -> bool {
        if *self == Self::Avx512 {
            return true;
        }
        vec_ty.scalar == ScalarType::Mask && vec_ty.scalar_bits == 16
    }

    fn avx512_mask_array_conversion(&self, vec_ty: &VecType) -> TokenStream {
        assert!(
            *self == Self::Avx512,
            "compact mask array conversions are only generated for AVX-512"
        );
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "compact mask array conversions are only generated for mask types"
        );

        let storage = self.arch_storage_ty(vec_ty);
        let storage_assoc = vec_ty.rust();
        let scalar = ScalarType::Int.rust(vec_ty.scalar_bits);
        let len = vec_ty.len;
        let from_array = format_ident!("{}_from_array", vec_ty.rust_name());
        let to_array = format_ident!("{}_to_array", vec_ty.rust_name());
        let movepi_mask = intrinsic_ident(
            &format!("movepi{}", vec_ty.scalar_bits),
            "mask",
            vec_ty.n_bits(),
        );
        let movm = intrinsic_ident(
            "movm",
            op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true),
            vec_ty.n_bits(),
        );

        // Mask arrays are specified as either 0 or -1 per lane, so the sign bit is the
        // truth value. Other lane values have unspecified results.
        quote! {
            #[inline(always)]
            fn #from_array(self, val: [#scalar; #len]) -> Self::#storage_assoc {
                crate::kernel!(
                    #[inline(always)]
                    fn kernel(_token: Avx512, val: [#scalar; #len]) -> #storage {
                        let lanes = crate::transmute::checked_transmute_copy(&val);
                        #movepi_mask(lanes)
                    }
                );
                kernel(self, val)
            }

            #[inline(always)]
            fn #to_array(self, val: Self::#storage_assoc) -> [#scalar; #len] {
                crate::kernel!(
                    #[inline(always)]
                    fn kernel(_token: Avx512, val: #storage) -> [#scalar; #len] {
                        let lanes = #movm(val);
                        crate::transmute::checked_transmute_copy(&lanes)
                    }
                );
                kernel(self, val)
            }
        }
    }

    pub(crate) fn handle_avx512_mask_set(
        &self,
        method_sig: TokenStream,
        vec_ty: &VecType,
    ) -> TokenStream {
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "AVX-512 mask set only operates on mask types"
        );
        let len = vec_ty.len;
        let bits = avx512_mask_bits_expr(quote! { a });
        let result = avx512_mask_value(vec_ty, quote! { bits });

        quote! {
            #method_sig {
                assert!(
                    index < #len,
                    "mask lane index {index} is out of bounds for {} lanes",
                    #len
                );
                let bit = 1u64 << index;
                let bits = #bits;
                let bits = if value { bits | bit } else { bits & !bit };
                *a = #result;
            }
        }
    }

    pub(crate) fn handle_mask_rotate_elements(
        &self,
        op: Op,
        vec_ty: &VecType,
        direction: ElementDirection,
    ) -> TokenStream {
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "mask element rotation only operates on masks"
        );

        if *self != Self::Avx512 {
            return integer_lane_mask_rotate(op, vec_ty);
        }

        let method_sig = op.simd_trait_method_sig(vec_ty);
        let len = Literal::usize_unsuffixed(vec_ty.len);

        if vec_ty.len == avx512_mask_register_bits(vec_ty) {
            let rotate = match direction {
                // Lane zero is the low bit, so rotating elements left rotates bits right.
                ElementDirection::Left => quote! { rotate_right },
                ElementDirection::Right => quote! { rotate_left },
            };
            let result =
                avx512_mask_value(vec_ty, quote! { a.val.#rotate((OFFSET % #len) as u32) });
            return quote! {
                #method_sig {
                    #result
                }
            };
        }

        // Two- and four-lane masks both occupy an __mmask8, so rotate within
        // the logical lane width rather than the storage type's eight bits.
        let lane_mask = avx512_mask_lane_bits(vec_ty);
        let input = avx512_mask_bits_expr(quote! { a });
        let rotated = match direction {
            ElementDirection::Left => {
                quote! { ((bits >> offset) | (bits << (#len - offset))) & #lane_mask }
            }
            ElementDirection::Right => {
                quote! { ((bits << offset) | (bits >> (#len - offset))) & #lane_mask }
            }
        };
        let result = avx512_mask_value(vec_ty, quote! { bits });

        quote! {
            #method_sig {
                let bits = #input & #lane_mask;
                let offset = OFFSET % #len;
                let bits = if offset == 0 { bits } else { #rotated };
                #result
            }
        }
    }

    pub(crate) fn handle_mask_from_bitmask(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "mask bitmask conversion only operates on masks"
        );

        if *self == Self::Avx512 {
            let lane_mask = avx512_mask_lane_bits(vec_ty);
            let result = avx512_mask_value(vec_ty, quote! { bits & #lane_mask });
            let method_sig = op.simd_trait_method_sig(vec_ty);
            return quote! {
                #method_sig {
                    #result
                }
            };
        }

        if *self == Self::Sse2 && matches!(vec_ty.scalar_bits, 8 | 64) {
            return generic_mask_from_bitmask(op.simd_trait_method_sig(vec_ty), vec_ty);
        }

        if self.has_wide_byte_mask_from_bitmask(vec_ty) {
            return self.kernel_method(op, vec_ty, |token| {
                mask_from_bitmask_wide_bytes(self.native_width(), vec_ty, token)
            });
        }

        if self.has_wide_avx2_mask_from_bitmask(vec_ty) {
            return self.kernel_method(op, vec_ty, |token| {
                mask_from_bitmask_wide_avx2(vec_ty, token)
            });
        }

        self.kernel_method(op, vec_ty, |token| match vec_ty.scalar_bits {
            8 => {
                let bytes = mask_from_bitmask_bytes(vec_ty);
                quote! {
                    #bytes.simd_into(#token)
                }
            }
            16 | 32 | 64 => {
                let lanes = mask_from_bitmask_lanes(vec_ty);
                quote! {
                    #lanes.simd_into(#token)
                }
            }
            _ => unreachable!(),
        })
    }

    pub(crate) fn handle_mask_to_bitmask(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "mask bitmask conversion only operates on masks"
        );

        if *self == Self::Avx512 {
            let lane_mask = avx512_mask_lane_bits(vec_ty);
            let bits = avx512_mask_bits_expr(quote! { a });
            let method_sig = op.simd_trait_method_sig(vec_ty);
            return quote! {
                #method_sig {
                    #bits & #lane_mask
                }
            };
        }

        match vec_ty.scalar_bits {
            8 => {
                let bits_ty = vec_ty.reinterpret(ScalarType::Int, 8);
                let movemask = simple_intrinsic("movemask", &bits_ty);
                self.kernel_method(op, vec_ty, |_| {
                    quote! { #movemask(a.into()) as u32 as u64 }
                })
            }
            16 => {
                let bits = mask_to_bitmask_words(self.native_width(), vec_ty);
                self.kernel_method(op, vec_ty, |_| bits)
            }
            32 | 64 => {
                let float_ty = vec_ty.cast(ScalarType::Float);
                let movemask = simple_intrinsic("movemask", &float_ty);
                let cast = cast_ident(
                    ScalarType::Mask,
                    ScalarType::Float,
                    vec_ty.scalar_bits,
                    vec_ty.scalar_bits,
                    vec_ty.n_bits(),
                );
                self.kernel_method(op, vec_ty, |_| {
                    quote! { #movemask(#cast(a.into())) as u32 as u64 }
                })
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn handle_mask_from_vector(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self != Self::Avx512 {
            return generic_mask_from_vector(op.simd_trait_method_sig(vec_ty), vec_ty);
        }

        let movepi_mask = intrinsic_ident(
            &format!("movepi{}", vec_ty.scalar_bits),
            "mask",
            vec_ty.n_bits(),
        );
        self.kernel_method(op, vec_ty, |token| {
            quote! { #movepi_mask(vector.into()).simd_into(#token) }
        })
    }

    pub(crate) fn handle_mask_to_vector(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self != Self::Avx512 {
            return generic_mask_to_vector(op.simd_trait_method_sig(vec_ty), vec_ty);
        }

        let movm = intrinsic_ident(
            "movm",
            op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true),
            vec_ty.n_bits(),
        );
        self.kernel_method(op, vec_ty, |token| {
            quote! { #movm(a.val).simd_into(#token) }
        })
    }

    pub(crate) fn handle_compare(&self, op: Op, method: &str, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 {
            if vec_ty.scalar == ScalarType::Mask {
                let method_sig = op.simd_trait_method_sig(vec_ty);
                let expr = avx512_mask_compare_expr(method, vec_ty);
                let result = avx512_mask_value(vec_ty, expr);
                return quote! {
                    #method_sig {
                        #result
                    }
                };
            }

            return self.kernel_method(op, vec_ty, |token| {
                let mask_ty = vec_ty.mask_ty();
                if vec_ty.scalar == ScalarType::Float {
                    let predicate = avx512_float_compare_predicate(method);
                    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                    let intrinsic =
                        intrinsic_ident("cmp", &format!("{suffix}_mask"), vec_ty.n_bits());
                    avx512_mask_register_value_with_simd(
                        &mask_ty,
                        quote! { #intrinsic::<#predicate>(a.into(), b.into()) },
                        quote! { #token },
                    )
                } else {
                    let cmp = avx512_compare_op(method);
                    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true);
                    let intrinsic =
                        intrinsic_ident(cmp, &format!("{suffix}_mask"), vec_ty.n_bits());
                    avx512_mask_register_value_with_simd(
                        &mask_ty,
                        quote! { #intrinsic(a.into(), b.into()) },
                        quote! { #token },
                    )
                }
            });
        }

        if *self == Self::Sse2 && vec_ty.scalar != ScalarType::Float {
            if vec_ty.scalar_bits == 64 && method != "simd_eq" {
                return fallback_method(op, vec_ty);
            }

            let expr = sse2_int_compare_expr(method, vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! { #expr.simd_into(#token) }
            });
        }

        if vec_ty.scalar_bits == 64
            && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
            && method != "simd_eq"
        {
            // SSE4.2 and AVX2 have packed signed 64-bit greater-than, but no
            // packed 64-bit min/max to reuse for the inclusive comparisons.
            let (lhs, rhs) = match method {
                "simd_lt" | "simd_ge" => (quote! { b.into() }, quote! { a.into() }),
                "simd_gt" | "simd_le" => (quote! { a.into() }, quote! { b.into() }),
                _ => unreachable!(),
            };
            let gt = int_cmpgt_expr(vec_ty, lhs, rhs);
            let expr = if matches!(method, "simd_le" | "simd_ge") {
                let set1 = set1_intrinsic(vec_ty);
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), vec_ty.n_bits());
                quote! { #xor(#gt, #set1(-1)) }
            } else {
                gt
            };
            return self.kernel_method(op, vec_ty, |token| {
                quote! { #expr.simd_into(#token) }
            });
        }

        let args = [quote! { a.into() }, quote! { b.into() }];

        let expr = if vec_ty.scalar != ScalarType::Float {
            match method {
                "simd_le" | "simd_ge" => {
                    let max_min = match method {
                        "simd_le" => "min",
                        "simd_ge" => "max",
                        _ => unreachable!(),
                    };

                    let eq_intrinsic = simple_sign_unaware_intrinsic("cmpeq", vec_ty);

                    let max_min_expr = x86::expr(max_min, vec_ty, &args);
                    quote! { #eq_intrinsic(#max_min_expr, a.into()) }
                }
                // Below AVX-512 we only have signed GT/LT, not unsigned. We have to emulate it.
                "simd_lt" | "simd_gt" => sse2_int_compare_expr(method, vec_ty),
                "simd_eq" => x86::expr(method, vec_ty, &args),
                _ => unreachable!(),
            }
        } else {
            let compare_op = float_compare_method(method, vec_ty);
            let ident = cast_ident(
                ScalarType::Float,
                ScalarType::Mask,
                vec_ty.scalar_bits,
                vec_ty.scalar_bits,
                vec_ty.n_bits(),
            );
            quote! { #ident(#compare_op(a.into(), b.into())) }
        };

        self.kernel_method(op, vec_ty, |token| {
            quote! { #expr.simd_into(#token) }
        })
    }

    pub(crate) fn handle_unary(
        &self,
        op: Op,
        method_sig: TokenStream,
        method: &str,
        vec_ty: &VecType,
    ) -> TokenStream {
        if method == "abs" && vec_ty.scalar == ScalarType::Int {
            if *self == Self::Sse2 {
                return fallback_method(op, vec_ty);
            }
            if vec_ty.scalar_bits == 64 && *self != Self::Avx512 {
                // Packed i64 abs requires AVX-512. With an all-ones mask for
                // negative lanes, (a ^ mask) - mask computes wrapping abs.
                let zero = intrinsic_ident("setzero", coarse_type(vec_ty), vec_ty.n_bits());
                let cmpgt = simple_intrinsic("cmpgt", vec_ty);
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), vec_ty.n_bits());
                let sub = simple_intrinsic("sub", vec_ty);
                return self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let mask = #cmpgt(#zero(), a);
                        #sub(#xor(a, mask), mask).simd_into(#token)
                    }
                });
            }
        }

        if matches!(method, "saturating_neg" | "saturating_abs") {
            // `iN::max` instructions are only available for certain integer widths
            let has_native_max = match self {
                Self::Sse2 => matches!(vec_ty.scalar_bits, 16),
                Self::Sse4_2 | Self::Avx2 => matches!(vec_ty.scalar_bits, 8 | 16 | 32),
                Self::Avx512 => matches!(vec_ty.scalar_bits, 8 | 16 | 32 | 64),
            };
            return generic_saturating_abs_neg(op, vec_ty, has_native_max);
        }

        if method == "reverse" {
            if vec_ty.scalar == ScalarType::Mask {
                if *self == Self::Avx512 {
                    let shift = avx512_mask_register_bits(vec_ty) - vec_ty.len;
                    let result =
                        avx512_mask_value(vec_ty, quote! { a.val.reverse_bits() >> #shift });
                    return quote! {
                        #method_sig {
                            #result
                        }
                    };
                }
                return reverse_vector_mask_method(op, vec_ty);
            }
            return if *self == Self::Sse2 {
                fallback_method(op, vec_ty)
            } else {
                reverse_method(op, vec_ty)
            };
        }

        if method == "count_zeros" {
            return self.handle_count_zeros(op, vec_ty);
        }

        if method == "count_ones" {
            return self.handle_count_ones(op, vec_ty);
        }

        if method == "swap_bytes" {
            return self.handle_swap_bytes(op, vec_ty);
        }

        if method == "reverse_bits" {
            if *self == Self::Avx512 {
                // Use the gf2p8affine family of intrinsics for efficient bit reversal on AVX512.
                // https://wunkolo.github.io/post/2020/11/gf2p8affineqb-bit-reversal/
                let gf2p8affine = intrinsic_ident("gf2p8affine", "epi64_epi8", vec_ty.n_bits());
                let set1 = set1_intrinsic(&VecType::new(
                    ScalarType::Unsigned,
                    64,
                    vec_ty.n_bits() / 64,
                ));
                let vec_id = vec_ty.rust();
                return self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let matrix = #set1(0b10000000_01000000_00100000_00010000_00001000_00000100_00000010_00000001_u64.cast_signed());
                        let rev: #vec_id<_> = #gf2p8affine(a.into(), matrix, 0x00).simd_into(#token);
                        rev.swap_bytes()
                    }
                });
            }
            if *self == Self::Sse2 {
                return fallback_method(op, vec_ty);
            }

            let bits = vec_ty.n_bits();
            let set1_epi8 = intrinsic_ident("set1", "epi8", bits);
            let and = intrinsic_ident("and", coarse_type(vec_ty), bits);
            let or = intrinsic_ident("or", coarse_type(vec_ty), bits);
            let shift_right = intrinsic_ident("srli", "epi16", bits);
            let shift_left = intrinsic_ident("slli", "epi16", bits);
            let shuffle = intrinsic_ident("shuffle", "epi8", bits);
            let lookup = quote! {
                _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
            };
            let lookup = match bits {
                128 => lookup,
                // PSHUFB performs an independent lookup in each 128-bit block.
                256 => quote! { _mm256_broadcastsi128_si256(#lookup) },
                _ => unreachable!(),
            };
            let vec_id = vec_ty.rust();
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let value = a.into();
                    let nibble_mask = #set1_epi8(0x0f);
                    let lookup_low = #lookup;
                    // Precompute reversed nibbles in both output positions.
                    let lookup_high = #shift_left::<4>(lookup_low);
                    let low = #and(value, nibble_mask);
                    // Clear bits shifted in from the neighboring byte, including
                    // PSHUFB's high-bit flag that would zero the lookup result.
                    let high = #and(#shift_right::<4>(value), nibble_mask);
                    let rev: #vec_id<_> = #or(
                        #shuffle(lookup_high, low),
                        #shuffle(lookup_low, high),
                    ).simd_into(#token);
                    rev.swap_bytes()
                }
            });
        }

        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let body = match method {
                "not" => {
                    let lane_mask = avx512_mask_lane_bits(vec_ty);
                    let bits = avx512_mask_bits_expr(quote! { a });
                    let result = avx512_mask_value(vec_ty, quote! { (!#bits) & #lane_mask });
                    quote! { #result }
                }
                _ => unreachable!(),
            };
            return quote! {
                #method_sig {
                    #body
                }
            };
        }

        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Float {
            match method {
                "floor" | "ceil" | "round_ties_even" | "trunc" if vec_ty.n_bits() == 512 => {
                    let intrinsic = intrinsic_ident(
                        "roundscale",
                        op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true),
                        vec_ty.n_bits(),
                    );
                    let rounding_mode = match method {
                        "floor" => quote! { _MM_FROUND_TO_NEG_INF },
                        "ceil" => quote! { _MM_FROUND_TO_POS_INF },
                        "round_ties_even" => quote! { _MM_FROUND_TO_NEAREST_INT },
                        "trunc" => quote! { _MM_FROUND_TO_ZERO },
                        _ => unreachable!(),
                    };
                    return self.kernel_method(op, vec_ty, |token| {
                        quote! {
                            #intrinsic::<{ #rounding_mode | _MM_FROUND_NO_EXC }>(a.into()).simd_into(#token)
                        }
                    });
                }
                "approximate_recip" => {
                    let intrinsic = intrinsic_ident(
                        "rcp14",
                        op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true),
                        vec_ty.n_bits(),
                    );
                    return self.kernel_method(op, vec_ty, |token| {
                        quote! {
                            #intrinsic(a.into()).simd_into(#token)
                        }
                    });
                }
                _ => {}
            }
        }

        if *self == Self::Sse2
            && vec_ty.scalar == ScalarType::Float
            && matches!(method, "floor" | "ceil" | "trunc")
        {
            return self.see2_rounding_fallback(op, vec_ty);
        }
        if *self == Self::Sse2 && vec_ty.scalar == ScalarType::Float && method == "round_ties_even"
        {
            return self.see2_round_ties_even_fallback(op, vec_ty);
        }

        match method {
            "round" => generic_round(method_sig, vec_ty),
            "to_degrees" | "to_radians" => generic_to_degrees_radians(method_sig, method, vec_ty),
            "fract" => {
                let trunc_op = generic_op_name("trunc", vec_ty);
                quote! {
                    #method_sig {
                        a - self.#trunc_op(a)
                    }
                }
            }
            "approximate_recip" if vec_ty.scalar_bits == 64 => {
                quote! {
                    #method_sig {
                        1.0 / a
                    }
                }
            }
            "not" if vec_ty.scalar == ScalarType::Mask => {
                let xor_op = generic_op_name("xor", vec_ty);
                let splat_op = generic_op_name("splat", vec_ty);
                quote! {
                    #method_sig {
                        self.#xor_op(a, self.#splat_op(true))
                    }
                }
            }
            "not" => {
                quote! {
                    #method_sig {
                        a ^ !0
                    }
                }
            }
            _ => {
                let args = [quote! { a.into() }];
                let expr = x86::expr(method, vec_ty, &args);
                self.kernel_method(op, vec_ty, |token| {
                    quote! { #expr.simd_into(#token) }
                })
            }
        }
    }

    fn handle_pairwise_widening_add(
        &self,
        op: Op,
        vec_ty: &VecType,
        target_ty: VecType,
    ) -> TokenStream {
        if *self == Self::Sse2 && vec_ty.scalar_bits == 8 {
            return fallback_method(op, vec_ty);
        }

        let bits = vec_ty.n_bits();
        let set1 = set1_intrinsic(vec_ty);
        let body = match (vec_ty.scalar, vec_ty.scalar_bits) {
            (scalar, 8) => {
                let maddubs = intrinsic_ident("maddubs", "epi16", bits);
                // maddubs takes unsigned bytes first and signed bytes second.
                // With one operand fixed at 1, sums are in 0..=510 or -256..=254,
                // so its signed i16 saturation never changes the result.
                if scalar == ScalarType::Unsigned {
                    quote! { #maddubs(a.into(), #set1(1)) }
                } else {
                    quote! { #maddubs(#set1(1), a.into()) }
                }
            }
            (ScalarType::Int, 16) => {
                let madd = intrinsic_ident("madd", "epi16", bits);
                quote! { #madd(a.into(), #set1(1)) }
            }
            (ScalarType::Int, 32) => {
                let xor = intrinsic_ident("xor", &format!("si{bits}"), bits);
                let or = intrinsic_ident("or", &format!("si{bits}"), bits);
                let add = intrinsic_ident("add", "epi64", bits);
                let shift = intrinsic_ident("srli", "epi64", bits);
                let set1_wide = set1_intrinsic(&target_ty);
                // Flipping each i32 sign bit maps its signed value x to u32 x + 2^31.
                // Setting the upper 32 bits gives low32(y) - 2^32, combining the
                // low-lane extraction with subtraction of both lanes' biases.
                quote! {
                    let y = #xor(a.into(), #set1(i32::MIN));
                    #add(#or(y, #set1_wide(-0x1_0000_0000)), #shift::<32>(y))
                }
            }
            (ScalarType::Unsigned, 16 | 32) => {
                let suffix = format!("epi{}", target_ty.scalar_bits);
                let and = intrinsic_ident("and", &format!("si{bits}"), bits);
                let add = intrinsic_ident("add", &suffix, bits);
                let shift = intrinsic_ident("srli", &suffix, bits);
                let set1_wide = set1_intrinsic(&target_ty);
                let shift_bits = Literal::usize_unsuffixed(vec_ty.scalar_bits);
                let mask = Literal::u64_unsuffixed((1_u64 << vec_ty.scalar_bits) - 1);
                quote! {
                    let a = a.into();
                    #add(#and(a, #set1_wide(#mask)), #shift::<#shift_bits>(a))
                }
            }
            _ => unreachable!("pairwise widening addition requires 8-, 16-, or 32-bit integers"),
        };
        self.kernel_method(op, vec_ty, |token| {
            quote! { ({ #body }).simd_into(#token) }
        })
    }

    fn handle_widening_binary(&self, op: Op, vec_ty: &VecType, target_ty: VecType) -> TokenStream {
        // PMADDUBSW with one byte operand set to 1 gives exact byte sums:
        // [-256, 254] for signed bytes, [0, 510] for unsigned bytes. Neither
        // reaches its i16 saturation limits. PMADDWD similarly sums signed words.
        // Keep widening loads for 512-bit addition: the extra cross-lane
        // permutations did not pay off in the streaming benchmark.
        let pairwise_add = op.method == "widening_add"
            && matches!(self, Self::Avx2 | Self::Avx512)
            && vec_ty.n_bits() <= 256
            && (vec_ty.scalar_bits == 8
                || (vec_ty.scalar_bits == 16 && vec_ty.scalar == ScalarType::Int));
        let widening_mul = op.method == "widening_mul"
            && match (vec_ty.scalar_bits, vec_ty.scalar, self) {
                // LLVM already uses PMADDWD for SSE4.2 signed word products.
                // Replacing it with two multiplies regresses the Tremont model.
                (16, ScalarType::Int, Self::Sse4_2) => false,
                (16, _, _) => true,
                // The generic signed 64-bit multiply expands to three PMULUDQs
                // per half here. AVX-512 and unsigned inputs already optimize well.
                (32, ScalarType::Int, Self::Sse4_2 | Self::Avx2) => true,
                _ => false,
            };
        if !pairwise_add && !widening_mul {
            return crate::generic::widening_binary_method(op, vec_ty);
        }

        let bits = vec_ty.n_bits();
        let signed = vec_ty.scalar == ScalarType::Int;
        let (products, interleave_ty) = if pairwise_add {
            (quote! { let low = a; let high = b; }, *vec_ty)
        } else {
            match vec_ty.scalar_bits {
                16 => {
                    let low = intrinsic_ident("mullo", "epi16", bits);
                    let high =
                        intrinsic_ident("mulhi", if signed { "epi16" } else { "epu16" }, bits);
                    // Interleaving the low and high words reconstructs each full product.
                    (
                        quote! {
                            let low = #low(a, b);
                            let high = #high(a, b);
                        },
                        *vec_ty,
                    )
                }
                32 => {
                    let mul = intrinsic_ident("mul", if signed { "epi32" } else { "epu32" }, bits);
                    let shuffle = intrinsic_ident("shuffle", "epi32", bits);
                    // PMULDQ/PMULUDQ consume the even dwords. Move odd dwords into
                    // those positions, then interleave the two sets of full products.
                    (
                        quote! {
                            let low = #mul(a, b);
                            let high = #mul(#shuffle::<0xf5>(a), #shuffle::<0xf5>(b));
                        },
                        target_ty,
                    )
                }
                _ => unreachable!(),
            }
        };
        let unpack_low =
            unpack_intrinsic(interleave_ty.scalar, interleave_ty.scalar_bits, true, bits);
        let unpack_high =
            unpack_intrinsic(interleave_ty.scalar, interleave_ty.scalar_bits, false, bits);
        // Swap the middle qwords before unpacking. Unpacking first and then
        // permuting halves makes LLVM 23 emit four VPERMQs and two blends.
        let prepare = if bits == 256 && vec_ty.scalar_bits == 32 {
            quote! {
                let low = _mm256_permute4x64_epi64::<0xd8>(low);
                let high = _mm256_permute4x64_epi64::<0xd8>(high);
            }
        } else {
            TokenStream::new()
        };
        let interleave = if bits == 512 {
            // Only 16-bit multiplication uses this path. Interleave the words
            // across the whole vector, rather than within each 128-bit lane.
            let len = vec_ty.len;
            let low_indices = avx512_index_vector(vec_ty, (0..len).map(|i| i / 2 + (i % 2) * len));
            let high_indices =
                avx512_index_vector(vec_ty, (0..len).map(|i| len / 2 + i / 2 + (i % 2) * len));
            quote! {
                let result_low = _mm512_permutex2var_epi16(low, #low_indices, high);
                let result_high = _mm512_permutex2var_epi16(low, #high_indices, high);
            }
        } else {
            quote! {
                #prepare
                let result_low = #unpack_low(low, high);
                let result_high = #unpack_high(low, high);
            }
        };
        let reorder = if bits == 256 && vec_ty.scalar_bits != 32 {
            quote! {
                let lo = _mm256_permute2x128_si256::<0x20>(result_low, result_high);
                let hi = _mm256_permute2x128_si256::<0x31>(result_low, result_high);
                let result_low = lo;
                let result_high = hi;
            }
        } else {
            TokenStream::new()
        };
        let add = if pairwise_add {
            let set1 = intrinsic_ident(
                "set1",
                if vec_ty.scalar_bits == 8 {
                    "epi8"
                } else {
                    "epi16"
                },
                bits,
            );
            let madd = intrinsic_ident(
                if vec_ty.scalar_bits == 8 {
                    "maddubs"
                } else {
                    "madd"
                },
                "epi16",
                bits,
            );
            let (low, high) = if vec_ty.scalar_bits == 8 && signed {
                (
                    quote! { #madd(ones, result_low) },
                    quote! { #madd(ones, result_high) },
                )
            } else {
                (
                    quote! { #madd(result_low, ones) },
                    quote! { #madd(result_high, ones) },
                )
            };
            quote! {
                let ones = #set1(1);
                let result_low = #low;
                let result_high = #high;
            }
        } else {
            TokenStream::new()
        };
        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let a = a.into();
                let b = b.into();
                #products
                #interleave
                #add
                #reorder
                (result_low.simd_into(#token), result_high.simd_into(#token))
            }
        })
    }

    fn handle_widen(&self, op: Op, vec_ty: &VecType, target_ty: VecType) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let shift = target_ty.len;
            let lane_mask = avx512_mask_lane_bits(&target_ty);
            let low = avx512_mask_value(&target_ty, quote! { bits & #lane_mask });
            let high = avx512_mask_value(&target_ty, quote! { (bits >> #shift) & #lane_mask });
            return quote! {
                #method_sig {
                    let bits = u64::from(a.val);
                    (#low, #high)
                }
            };
        }

        self.kernel_method(op, vec_ty, |token| {
            match (*self, vec_ty.scalar, vec_ty.scalar_bits, vec_ty.n_bits()) {
                (_, ScalarType::Float, 32, 128) => quote! {
                    let raw = a.into();
                    (
                        _mm_cvtps_pd(raw).simd_into(#token),
                        _mm_cvtps_pd(_mm_movehl_ps(raw, raw)).simd_into(#token),
                    )
                },
                (_, ScalarType::Float, 32, 256) => quote! {
                    let raw = a.into();
                    (
                        _mm256_cvtps_pd(_mm256_castps256_ps128(raw)).simd_into(#token),
                        _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(raw)).simd_into(#token),
                    )
                },
                (_, ScalarType::Float, 32, 512) => quote! {
                    let raw = a.into();
                    (
                        _mm512_cvtps_pd(_mm512_castps512_ps256(raw)).simd_into(#token),
                        _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(raw)).simd_into(#token),
                    )
                },
                (Self::Sse2, ScalarType::Unsigned, 8 | 16 | 32, 128) => {
                    let unpack_low =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, true, vec_ty.n_bits());
                    let unpack_high =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, false, vec_ty.n_bits());
                    quote! {
                        let raw = a.into();
                        let sign = _mm_setzero_si128();
                        (
                            #unpack_low(raw, sign).simd_into(#token),
                            #unpack_high(raw, sign).simd_into(#token),
                        )
                    }
                }
                (Self::Sse2, ScalarType::Int, scalar_bits @ (8 | 16 | 32), 128) => {
                    let unpack_low =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, true, vec_ty.n_bits());
                    let unpack_high =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, false, vec_ty.n_bits());
                    let sign = match scalar_bits {
                        8 => quote! { _mm_cmpgt_epi8(_mm_setzero_si128(), raw) },
                        16 => quote! { _mm_srai_epi16::<15>(raw) },
                        32 => quote! { _mm_srai_epi32::<31>(raw) },
                        _ => unreachable!(),
                    };
                    quote! {
                        let raw = a.into();
                        let sign = #sign;
                        (
                            #unpack_low(raw, sign).simd_into(#token),
                            #unpack_high(raw, sign).simd_into(#token),
                        )
                    }
                }
                (
                    Self::Sse4_2 | Self::Avx2 | Self::Avx512,
                    ScalarType::Unsigned | ScalarType::Int,
                    8 | 16 | 32,
                    128,
                ) => {
                    let extend = extend_intrinsic(
                        vec_ty.scalar,
                        vec_ty.scalar_bits,
                        target_ty.scalar_bits,
                        target_ty.n_bits(),
                    );
                    quote! {
                        let raw = a.into();
                        (
                            #extend(raw).simd_into(#token),
                            #extend(_mm_srli_si128::<8>(raw)).simd_into(#token),
                        )
                    }
                }
                (Self::Sse2 | Self::Sse4_2 | Self::Avx2, ScalarType::Mask, 8 | 16 | 32, 128) => {
                    let unpack_low =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, true, vec_ty.n_bits());
                    let unpack_high =
                        unpack_intrinsic(vec_ty.scalar, vec_ty.scalar_bits, false, vec_ty.n_bits());
                    // Each mask lane is all zeroes or all ones, so duplicating it is
                    // equivalent to sign extension without computing its sign separately.
                    quote! {
                        let raw = a.into();
                        (
                            #unpack_low(raw, raw).simd_into(#token),
                            #unpack_high(raw, raw).simd_into(#token),
                        )
                    }
                }
                (
                    Self::Avx2 | Self::Avx512,
                    ScalarType::Unsigned | ScalarType::Int | ScalarType::Mask,
                    8 | 16 | 32,
                    256,
                ) => {
                    let extend = extend_intrinsic(
                        vec_ty.scalar,
                        vec_ty.scalar_bits,
                        target_ty.scalar_bits,
                        target_ty.n_bits(),
                    );
                    quote! {
                        let raw = a.into();
                        (
                            #extend(_mm256_castsi256_si128(raw)).simd_into(#token),
                            #extend(_mm256_extracti128_si256::<1>(raw)).simd_into(#token),
                        )
                    }
                }
                (Self::Avx512, ScalarType::Unsigned | ScalarType::Int, 8 | 16 | 32, 512) => {
                    let extend = extend_intrinsic(
                        vec_ty.scalar,
                        vec_ty.scalar_bits,
                        target_ty.scalar_bits,
                        target_ty.n_bits(),
                    );
                    quote! {
                        let raw = a.into();
                        (
                            #extend(_mm512_castsi512_si256(raw)).simd_into(#token),
                            #extend(_mm512_extracti64x4_epi64::<1>(raw)).simd_into(#token),
                        )
                    }
                }
                _ => unreachable!(),
            }
        })
    }

    fn handle_narrow(
        &self,
        op: Op,
        vec_ty: &VecType,
        target_ty: VecType,
        mode: NarrowingMode,
    ) -> TokenStream {
        use NarrowingMode::{Relaxed, Saturate, Wrap};

        // AVX-512 packed masks need special handling
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let shift = vec_ty.len;
            let lane_mask = avx512_mask_lane_bits(vec_ty);
            let result = avx512_mask_value(&target_ty, quote! { low | (high << #shift) });
            return quote! {
                #method_sig {
                    let low = u64::from(a.val) & #lane_mask;
                    let high = u64::from(b.val) & #lane_mask;
                    #result
                }
            };
        }

        // Packs interleave the two inputs within each 128-bit lane. Restore a-then-b
        // order with an immediate permutation at 256 bits or one qword permutation at 512.
        let reorder_packed = |packed: TokenStream, token: &Ident| {
            let reordered = match vec_ty.n_bits() {
                128 => packed,
                256 => quote! { _mm256_permute4x64_epi64::<0xd8>(#packed) },
                512 => quote! {
                    _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), #packed)
                },
                _ => unreachable!(),
            };
            quote! { #reordered.simd_into(#token) }
        };

        if mode == Relaxed {
            if vec_ty.scalar == ScalarType::Unsigned
                && matches!(vec_ty.scalar_bits, 16 | 32)
                && (*self != Self::Sse2 || vec_ty.scalar_bits == 16)
            {
                // Valid relaxed inputs already fit the unsigned destination, so they
                // are also nonnegative as signed source elements. PACKUS needs neither
                // the wrapping implementation's mask nor the saturating one's clamp.
                let pack = pack_intrinsic(vec_ty.scalar_bits, false, vec_ty.n_bits());
                let bounds_assertion = relaxed_narrow_assertion(vec_ty, &target_ty);
                return self.kernel_method(op, vec_ty, |token| {
                    let packed = reorder_packed(quote! { #pack(a.into(), b.into()) }, token);
                    quote! {
                        #bounds_assertion
                        #packed
                    }
                });
            }

            let implementation = match (*self, vec_ty.scalar, vec_ty.scalar_bits, vec_ty.n_bits()) {
                // Signed packs are cheaper than truncation, including on AVX-512.
                (_, ScalarType::Int, 16 | 32, _) => "saturating_narrow",
                // Clamp + permute ties truncation on Intel and is cheaper on Zen 4.
                (Self::Avx512, ScalarType::Unsigned, 64, 512) => "saturating_narrow",
                // Other element types use truncation; SSE2 also needs its u32 fallback.
                _ => "narrow",
            };
            return relaxed_narrow_method(op, vec_ty, target_ty, implementation);
        }

        // Masks are always in relaxed mode since they are always either 0 or -1 and can't overflow
        let mode = if vec_ty.scalar == ScalarType::Mask && vec_ty.scalar_bits <= 32 {
            Saturate
        } else {
            mode
        };

        // Select the low or high 32-bit half of each 64-bit lane and compact those halves from
        // both inputs, using the instruction sequence appropriate for the vector width.
        let compact_dwords = |high: bool, a: TokenStream, b: TokenStream| {
            let shuffle = if high {
                quote! { 0xdd }
            } else {
                quote! { 0x88 }
            };
            match vec_ty.n_bits() {
                128 => quote! {
                    _mm_castps_si128(_mm_shuffle_ps::<#shuffle>(
                        _mm_castsi128_ps(#a),
                        _mm_castsi128_ps(#b),
                    ))
                },
                256 => quote! {
                    _mm256_permute4x64_epi64::<0xd8>(
                        _mm256_castps_si256(_mm256_shuffle_ps::<#shuffle>(
                            _mm256_castsi256_ps(#a),
                            _mm256_castsi256_ps(#b),
                        )),
                    )
                },
                _ => unreachable!(),
            }
        };

        match (
            *self,
            mode,
            vec_ty.scalar,
            vec_ty.scalar_bits,
            vec_ty.n_bits(),
        ) {
            (_, Saturate, ScalarType::Float, 64, 128 | 256 | 512) => {
                // Saturating conversion for floats doesn't make sense, floats always follow IEEE rounding.
                // Pass through to the regular conversion.
                let method_sig = op.simd_trait_method_sig(vec_ty);
                let narrow = generic_op_name("narrow", vec_ty);
                quote! {
                    #method_sig {
                        self.#narrow(a, b)
                    }
                }
            }
            (_, Wrap, ScalarType::Float, 64, 128) => self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let low = _mm_cvtpd_ps(a.into());
                    let high = _mm_cvtpd_ps(b.into());
                    _mm_movelh_ps(low, high).simd_into(#token)
                }
            }),
            // This function is amenable to split/combine lowering,
            // so this generator is only invoked for e.g. 256-bit vectors on AVX2 and higher
            (_, Wrap, ScalarType::Float, 64, 256) => self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let low = _mm256_cvtpd_ps(a.into());
                    let high = _mm256_cvtpd_ps(b.into());
                    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(low), high)
                        .simd_into(#token)
                }
            }),
            (_, Wrap, ScalarType::Float, 64, 512) => self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let low = _mm512_cvtpd_ps(a.into());
                    let high = _mm512_cvtpd_ps(b.into());
                    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(low), high)
                        .simd_into(#token)
                }
            }),
            // AVX-512 has hardware instructions for integer narrowing.
            // Surprisingly, they are slower (lower throughput) than reusing the AVX2 approach!
            (
                Self::Sse2 | Self::Sse4_2 | Self::Avx2 | Self::Avx512,
                Saturate,
                scalar @ (ScalarType::Int | ScalarType::Unsigned | ScalarType::Mask),
                scalar_bits @ (16 | 32),
                n_bits @ (128 | 256 | 512),
            ) if *self != Self::Sse2 || scalar != ScalarType::Unsigned => {
                self.kernel_method(op, vec_ty, |token| {
                    let signed = scalar != ScalarType::Unsigned;
                    let pack = pack_intrinsic(scalar_bits, signed, n_bits);
                    let packed = if signed {
                        quote! { #pack(a.into(), b.into()) }
                    } else {
                        // PACKUS treats its inputs as signed. Clamp to the source's signed
                        // maximum, then let the pack saturate to the destination's maximum.
                        // Clamping directly to the destination maximum lets LLVM replace
                        // 256-bit packs with slower AVX-512 concatenate/truncate sequences.
                        let set1 = set1_intrinsic(vec_ty);
                        let min = simple_intrinsic("min", vec_ty);
                        let limit = match scalar_bits {
                            16 => quote! { i16::MAX },
                            32 => quote! { i32::MAX },
                            _ => unreachable!(),
                        };
                        quote! {{
                            let max = #set1(#limit);
                            #pack(#min(a.into(), max), #min(b.into(), max))
                        }}
                    };
                    reorder_packed(packed, token)
                })
            }
            (
                Self::Avx2,
                Wrap,
                ScalarType::Int | ScalarType::Unsigned | ScalarType::Mask,
                scalar_bits @ (16 | 32),
                256,
            ) => self.kernel_method(op, vec_ty, |token| {
                let pack = pack_intrinsic(scalar_bits, false, 256);
                let set1 = set1_intrinsic(vec_ty);
                let limit = match scalar_bits {
                    16 => quote! { 0xff },
                    32 => quote! { 0xffff },
                    _ => unreachable!(),
                };
                let packed = quote! {{
                    let mask = #set1(#limit);
                    #pack(
                        _mm256_and_si256(a.into(), mask),
                        _mm256_and_si256(b.into(), mask),
                    )
                }};
                reorder_packed(packed, token)
            }),
            (Self::Avx512, Saturate, ScalarType::Unsigned, 64, 512) => {
                self.kernel_method(op, vec_ty, |token| {
                    // No qword pack exists. Clamp first, then gather the low dwords
                    // from both inputs in order with a single two-table permutation.
                    quote! {
                        let max = _mm512_set1_epi64(u32::MAX as i64);
                        let a = _mm512_min_epu64(a.into(), max);
                        let b = _mm512_min_epu64(b.into(), max);
                        let indices = _mm512_setr_epi32(
                            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                        );
                        _mm512_permutex2var_epi32(a, indices, b).simd_into(#token)
                    }
                })
            }
            (
                Self::Avx2,
                Wrap,
                ScalarType::Int | ScalarType::Unsigned | ScalarType::Mask,
                64,
                256,
            ) => self.kernel_method(op, vec_ty, |token| {
                // Non-saturating narrowing is just a shuffle.
                let low = compact_dwords(false, quote! { a.into() }, quote! { b.into() });
                quote! {
                    #low.simd_into(#token)
                }
            }),
            (Self::Avx2, Saturate, ScalarType::Int, 64, 256) => {
                self.kernel_method(op, vec_ty, |token| {
                    // Saturating narrowing needs to be emulated for lack of hardware instructions.
                    let low = compact_dwords(false, quote! { a }, quote! { b });
                    let high = compact_dwords(true, quote! { a }, quote! { b });
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let low = #low;
                        let high = #high;
                        let low_sign = _mm256_srai_epi32::<31>(low);
                        let fits = _mm256_cmpeq_epi32(high, low_sign);
                        let high_sign = _mm256_srai_epi32::<31>(high);
                        let bound = _mm256_xor_si256(
                            high_sign,
                            _mm256_set1_epi32(i32::MAX),
                        );
                        _mm256_blendv_epi8(bound, low, fits).simd_into(#token)
                    }
                })
            }
            (Self::Avx2 | Self::Avx512, Saturate, ScalarType::Unsigned, 64, 256) => self
                .kernel_method(op, vec_ty, |token| {
                    let low = compact_dwords(false, quote! { a }, quote! { b });
                    quote! {
                        let zero = _mm256_setzero_si256();
                        let ones = _mm256_cmpeq_epi64(zero, zero);
                        let a = a.into();
                        let b = b.into();
                        let a_fits = _mm256_cmpeq_epi64(
                            _mm256_srli_epi64::<32>(a),
                            zero,
                        );
                        let b_fits = _mm256_cmpeq_epi64(
                            _mm256_srli_epi64::<32>(b),
                            zero,
                        );
                        let a = _mm256_or_si256(a, _mm256_xor_si256(a_fits, ones));
                        let b = _mm256_or_si256(b, _mm256_xor_si256(b_fits, ones));
                        #low.simd_into(#token)
                    }
                }),
            (Self::Sse2, Saturate, ScalarType::Unsigned, 16, 128) => {
                self.kernel_method(op, vec_ty, |token| {
                    let pack = pack_intrinsic(16, false, vec_ty.n_bits());
                    quote! {
                        let max = _mm_set1_epi16(u8::MAX as i16);
                        let a = a.into();
                        let b = b.into();
                        let a = _mm_sub_epi16(a, _mm_subs_epu16(a, max));
                        let b = _mm_sub_epi16(b, _mm_subs_epu16(b, max));
                        #pack(a, b).simd_into(#token)
                    }
                })
            }
            (
                Self::Sse4_2 | Self::Avx2,
                Saturate,
                scalar @ (ScalarType::Int | ScalarType::Unsigned),
                64,
                128,
            )
            | (Self::Avx512, Saturate, scalar @ ScalarType::Unsigned, 64, 128) => self
                .kernel_method(op, vec_ty, |token| {
                    let low = compact_dwords(false, quote! { a }, quote! { b });
                    let high = compact_dwords(true, quote! { a }, quote! { b });
                    let saturate = match scalar {
                        ScalarType::Int => quote! {
                            let low_sign = _mm_srai_epi32::<31>(low);
                            let fits = _mm_cmpeq_epi32(high, low_sign);
                            let high_sign = _mm_srai_epi32::<31>(high);
                            let bound = _mm_xor_si128(high_sign, _mm_set1_epi32(i32::MAX));
                            _mm_blendv_epi8(bound, low, fits)
                        },
                        ScalarType::Unsigned => quote! {
                            let zero = _mm_setzero_si128();
                            let fits = _mm_cmpeq_epi32(high, zero);
                            let ones = _mm_cmpeq_epi32(zero, zero);
                            _mm_or_si128(low, _mm_xor_si128(fits, ones))
                        },
                        _ => unreachable!(),
                    };
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let low = #low;
                        let high = #high;
                        #saturate.simd_into(#token)
                    }
                }),
            (
                Self::Sse2 | Self::Sse4_2 | Self::Avx2,
                Wrap,
                ScalarType::Int | ScalarType::Unsigned,
                16,
                128,
            ) => self.kernel_method(op, vec_ty, |token| {
                let set1 = set1_intrinsic(vec_ty);
                let pack = pack_intrinsic(16, false, vec_ty.n_bits());
                quote! {
                    let mask = #set1(0xff);
                    #pack(
                        _mm_and_si128(a.into(), mask),
                        _mm_and_si128(b.into(), mask),
                    ).simd_into(#token)
                }
            }),
            (Self::Sse4_2 | Self::Avx2, Wrap, ScalarType::Int | ScalarType::Unsigned, 32, 128) => {
                self.kernel_method(op, vec_ty, |token| {
                    let pack = pack_intrinsic(32, false, vec_ty.n_bits());
                    quote! {
                        let mask = _mm_set1_epi32(0xffff);
                        #pack(
                            _mm_and_si128(a.into(), mask),
                            _mm_and_si128(b.into(), mask),
                        ).simd_into(#token)
                    }
                })
            }
            (
                Self::Sse2 | Self::Sse4_2 | Self::Avx2,
                Wrap,
                ScalarType::Int | ScalarType::Unsigned | ScalarType::Mask,
                64,
                128,
            ) => self.kernel_method(op, vec_ty, |token| {
                let low = compact_dwords(false, quote! { a.into() }, quote! { b.into() });
                quote! {
                    #low.simd_into(#token)
                }
            }),
            (
                Self::Avx512,
                mode @ Wrap,
                ScalarType::Int | ScalarType::Unsigned,
                scalar_bits @ (16 | 32 | 64),
                n_bits @ (128 | 256 | 512),
            )
            | (
                Self::Avx512,
                mode @ Saturate,
                ScalarType::Int,
                scalar_bits @ 64,
                n_bits @ (128 | 256 | 512),
            ) => {
                // Keep native AVX-512 conversions for truncation and signed 64-bit saturation.
                let conversion = match mode {
                    Wrap => format!("cvtepi{scalar_bits}"),
                    Saturate => format!("cvtsepi{scalar_bits}"),
                    Relaxed => unreachable!(),
                };
                let suffix = format!("epi{}", target_ty.scalar_bits);
                let narrow = intrinsic_ident(&conversion, &suffix, n_bits);
                let combine = match n_bits {
                    128 => quote! { _mm_unpacklo_epi64(low, high) },
                    256 => quote! {
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
                    },
                    512 => quote! {
                        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high)
                    },
                    _ => unreachable!(),
                };
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let low = #narrow(a.into());
                        let high = #narrow(b.into());
                        #combine.simd_into(#token)
                    }
                })
            }
            // SSE2 autovectorizes acceptably and we don't care to spend the complexity budget optimizing it
            (Self::Sse2, Saturate, ScalarType::Unsigned, 32, 128)
            | (Self::Sse2, Saturate, ScalarType::Int | ScalarType::Unsigned, 64, 128)
            | (Self::Sse2, Wrap, ScalarType::Int | ScalarType::Unsigned, 32, 128) => {
                fallback_method(op, vec_ty)
            }
            _ => unreachable!(),
        }
    }

    fn handle_saturating_add_sub(
        &self,
        op: Op,
        saturating_op: SaturatingOp,
        vec_ty: &VecType,
    ) -> TokenStream {
        use SaturatingOp::{Add, Sub};
        use ScalarType::{Float, Int, Unsigned};

        assert!(
            matches!(vec_ty.scalar, Int | Unsigned),
            "Saturating arithmetic is not implementable for floats"
        );

        match (*self, vec_ty.scalar, vec_ty.scalar_bits, vec_ty.n_bits()) {
            // x86 has native instructions for 8-bit and 16-bit elements only.
            (_, _, 8 | 16, _) => {
                let intrinsic = simple_intrinsic(
                    match saturating_op {
                        Add => "adds",
                        Sub => "subs",
                    },
                    vec_ty,
                );
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        #intrinsic(a.into(), b.into()).simd_into(#token)
                    }
                })
            }
            // SSE2 emulations are possible but complex so we don't bother, SSE2 is too rare.
            (Self::Sse2, _, 32 | 64, _) => fallback_method(op, vec_ty),
            (Self::Avx512, Int, lane_bits @ (32 | 64), bits) => {
                let shift = Literal::usize_unsuffixed(lane_bits - 1);
                let max = match lane_bits {
                    32 => quote! { i32::MAX },
                    64 => quote! { i64::MAX },
                    _ => unreachable!(),
                };
                let suffix = format!("epi{lane_bits}");
                let arithmetic = intrinsic_ident(
                    match saturating_op {
                        Add => "add",
                        Sub => "sub",
                    },
                    &suffix,
                    bits,
                );
                let add = intrinsic_ident("add", &suffix, bits);
                let shift_right_logical = intrinsic_ident("srli", &suffix, bits);
                let shift_right_arithmetic = intrinsic_ident("srai", &suffix, bits);
                let set1 = set1_intrinsic(vec_ty);
                let ternary = intrinsic_ident("ternarylogic", &suffix, bits);
                let overflow_bits = match saturating_op {
                    Add => quote! {
                        // 0x42 computes `(a ^ wrapped) & (b ^ wrapped)`.
                        let overflow_bits = #ternary::<0x42>(a, b, wrapped);
                    },
                    Sub => quote! {
                        // 0x18 computes `(a ^ b) & (a ^ wrapped)`.
                        let overflow_bits = #ternary::<0x18>(a, b, wrapped);
                    },
                };

                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let wrapped = #arithmetic(a, b);

                        // The sign bit of this expression is set exactly when the
                        // signed arithmetic operation overflows.
                        #overflow_bits
                        let overflow_mask =
                            #shift_right_arithmetic::<#shift>(overflow_bits);

                        // The top bit of `a` selects the saturation direction. Logical
                        // shift produces 0 or 1; adding that to MAX gives MAX or MIN.
                        let direction = #add(
                            #shift_right_logical::<#shift>(a),
                            #set1(#max),
                        );

                        // 0xca is a bitwise select: use `direction` where overflowed,
                        // and the wrapped result everywhere else.
                        #ternary::<0xca>(overflow_mask, direction, wrapped).simd_into(#token)
                    }
                })
            }
            (Self::Sse4_2 | Self::Avx2, Unsigned, 32, _bits)
            | (Self::Avx512, Unsigned, 32 | 64, _bits) => {
                let expression = match saturating_op {
                    Add => {
                        let bits = vec_ty.n_bits();
                        let add = simple_sign_unaware_intrinsic("add", vec_ty);
                        let xor = intrinsic_ident("xor", coarse_type(vec_ty), bits);
                        let set1 = set1_intrinsic(vec_ty);
                        let min = simple_intrinsic("min", vec_ty);
                        quote! {
                            // Clamp `a` to the greatest value that can be added to `b`.
                            let threshold = #xor(b, #set1(-1));
                            #add(#min(a, threshold), b)
                        }
                    }
                    Sub => {
                        let sub = simple_sign_unaware_intrinsic("sub", vec_ty);
                        let max = simple_intrinsic("max", vec_ty);
                        quote! {
                            // Clamping `a` upward to `b` makes underflow produce zero.
                            #sub(#max(a, b), b)
                        }
                    }
                };
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        #expression.simd_into(#token)
                    }
                })
            }
            (Self::Sse4_2 | Self::Avx2, Unsigned, 64, _bits) => {
                let bits = vec_ty.n_bits();
                let arithmetic = simple_sign_unaware_intrinsic(
                    match saturating_op {
                        Add => "add",
                        Sub => "sub",
                    },
                    vec_ty,
                );
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), bits);
                let set1 = set1_intrinsic(vec_ty);
                let cmpgt = simple_sign_unaware_intrinsic("cmpgt", vec_ty);
                let finish = match saturating_op {
                    Add => {
                        let or = intrinsic_ident("or", coarse_type(vec_ty), bits);
                        quote! {
                            let overflow = #cmpgt(
                                #xor(a, sign_bias),
                                #xor(wrapped, sign_bias),
                            );
                            #or(wrapped, overflow)
                        }
                    }
                    Sub => {
                        let and = intrinsic_ident("and", coarse_type(vec_ty), bits);
                        quote! {
                            // A strict comparison is sufficient: when `a == b`, the
                            // wrapped difference is already zero.
                            let no_borrow = #cmpgt(
                                #xor(a, sign_bias),
                                #xor(b, sign_bias),
                            );
                            #and(wrapped, no_borrow)
                        }
                    }
                };

                // SSE4.2 and AVX2 have signed, but not unsigned, qword comparisons.
                // Flipping the sign bit maps unsigned order onto signed order.
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let wrapped = #arithmetic(a, b);
                        let sign_bias = #set1(i64::MIN);
                        #finish.simd_into(#token)
                    }
                })
            }
            (Self::Sse4_2 | Self::Avx2, Int, lane_bits @ (32 | 64), bits) => {
                let arithmetic = simple_sign_unaware_intrinsic(
                    match saturating_op {
                        Add => "add",
                        Sub => "sub",
                    },
                    vec_ty,
                );
                let add = simple_sign_unaware_intrinsic("add", vec_ty);
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), bits);
                let set1 = set1_intrinsic(vec_ty);
                let cmpgt = simple_sign_unaware_intrinsic("cmpgt", vec_ty);
                let bound = match (*self, lane_bits) {
                    (_, 32) => {
                        let shift = intrinsic_ident("srai", "epi32", bits);
                        quote! {
                            let bound = #xor(#shift::<31>(a), #set1(i32::MAX));
                        }
                    }
                    (Self::Sse4_2, 64) => {
                        let shuffle = intrinsic_ident("shuffle", "epi32", bits);
                        let shift = intrinsic_ident("srai", "epi32", bits);
                        quote! {
                            let a_sign = #shift::<31>(#shuffle::<0xf5>(a));
                            let bound = #xor(a_sign, #set1(i64::MAX));
                        }
                    }
                    (Self::Avx2, 64) => {
                        let shift = intrinsic_ident("srli", "epi64", bits);
                        quote! {
                            // AVX2 can construct the endpoint directly from `a`'s sign
                            // without the high-dword shuffle required by SSE4.2.
                            let bound = #add(#shift::<63>(a), #set1(i64::MAX));
                        }
                    }
                    _ => unreachable!(),
                };
                let comparison = match saturating_op {
                    Add => quote! { #cmpgt(a, wrapped) },
                    Sub => quote! { #cmpgt(wrapped, a) },
                };
                let to_float = cast_ident(Int, Float, lane_bits, lane_bits, bits);
                let to_int = cast_ident(Float, Int, lane_bits, lane_bits, bits);
                let blend_suffix = match lane_bits {
                    32 => "ps",
                    64 => "pd",
                    _ => unreachable!(),
                };
                let blend = intrinsic_ident("blendv", blend_suffix, bits);
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let wrapped = #arithmetic(a, b);

                        // Only the sign bit of each lane is meaningful here, so use a
                        // lane-granularity floating-point blend instead of BLENDV_EPI8.
                        let overflow = #xor(#comparison, b);
                        #bound
                        let result = #blend(
                            #to_float(wrapped),
                            #to_float(bound),
                            #to_float(overflow),
                        );
                        #to_int(result).simd_into(#token)
                    }
                })
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn handle_binary(&self, op: Op, method: &str, vec_ty: &VecType) -> TokenStream {
        match method {
            "saturating_add" => self.handle_saturating_add_sub(op, SaturatingOp::Add, vec_ty),
            "saturating_sub" => self.handle_saturating_add_sub(op, SaturatingOp::Sub, vec_ty),
            "and" | "or" | "xor" if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask => {
                let method_sig = op.simd_trait_method_sig(vec_ty);
                let lane_mask = avx512_mask_lane_bits(vec_ty);
                let a_bits = avx512_mask_bits_expr(quote! { a });
                let b_bits = avx512_mask_bits_expr(quote! { b });
                let expr = match method {
                    "and" => quote! { (#a_bits & #b_bits) & #lane_mask },
                    "or" => quote! { (#a_bits | #b_bits) & #lane_mask },
                    "xor" => quote! { (#a_bits ^ #b_bits) & #lane_mask },
                    _ => unreachable!(),
                };
                let result = avx512_mask_value(vec_ty, expr);
                quote! {
                    #method_sig {
                        #result
                    }
                }
            }
            "min_precise" | "max_precise"
                if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Float =>
            {
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, true);
                let range = intrinsic_ident("range", suffix, vec_ty.n_bits());
                let imm = if method == "max_precise" {
                    0b0101
                } else {
                    0b0100
                };
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        #range::<#imm>(a.into(), b.into()).simd_into(#token)
                    }
                })
            }
            "min_precise" | "max_precise"
                if *self == Self::Sse2 && vec_ty.scalar == ScalarType::Float =>
            {
                let intrinsic = simple_intrinsic(
                    if method == "max_precise" {
                        "max"
                    } else {
                        "min"
                    },
                    vec_ty,
                );
                let cmpunord = float_compare_method("unord", vec_ty);
                self.kernel_method(op, vec_ty, |token| {
                    let expr = sse2_select_expr(
                        vec_ty,
                        quote! { b_is_nan },
                        quote! { a },
                        quote! { intermediate },
                    );
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let intermediate = #intrinsic(a, b);
                        let b_is_nan = #cmpunord(b, b);
                        #expr.simd_into(#token)
                    }
                })
            }
            "min" | "max"
                if *self == Self::Sse2
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) =>
            {
                if vec_ty.scalar_bits == 64 {
                    fallback_method(op, vec_ty)
                } else {
                    let expr = sse2_min_max_expr(method, vec_ty);
                    self.kernel_method(op, vec_ty, |token| {
                        quote! { #expr.simd_into(#token) }
                    })
                }
            }
            "min" | "max"
                if *self != Self::Avx512
                    && vec_ty.scalar_bits == 64
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) =>
            {
                let (lhs, rhs) = if method == "min" {
                    (quote! { a }, quote! { b })
                } else {
                    (quote! { b }, quote! { a })
                };
                let cmp = int_cmpgt_expr(vec_ty, lhs, rhs);
                let bits = vec_ty.n_bits();
                let to_float = cast_ident(vec_ty.scalar, ScalarType::Float, 64, 64, bits);
                let to_int = cast_ident(ScalarType::Float, vec_ty.scalar, 64, 64, bits);
                let blend = intrinsic_ident("blendv", "pd", bits);
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let mask = #cmp;
                        // Blend whole 64-bit lanes. These casts only reinterpret bits;
                        // the floating-point blend performs no floating-point arithmetic.
                        let result = #blend(#to_float(a), #to_float(b), #to_float(mask));
                        #to_int(result).simd_into(#token)
                    }
                })
            }
            "mul"
                if *self != Self::Avx512
                    && vec_ty.scalar_bits == 64
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) =>
            {
                // Multiplication modulo 2^64 is sign-independent. Split each lane into
                // 32-bit halves: a*b = lo*lo + ((hi*lo + lo*hi) << 32) modulo 2^64.
                // The hi*hi term vanishes, so three unsigned 32x32 -> 64 multiplies
                // suffice. This formulation also works unchanged on SSE2.
                let bits = vec_ty.n_bits();
                let mul = intrinsic_ident("mul", "epu32", bits);
                // Put the high dwords in the even positions consumed by `mul_epu32`.
                // Shuffles avoid contending with multiplies for the shift execution
                // port on older Intel CPUs, and avoid SSE's extra register copies.
                let shuffle = intrinsic_ident("shuffle", "epi32", bits);
                let slli = intrinsic_ident("slli", "epi64", bits);
                let add = intrinsic_ident("add", "epi64", bits);
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let a = a.into();
                        let b = b.into();
                        let a_high = #shuffle::<0xf5>(a);
                        let b_high = #shuffle::<0xf5>(b);
                        let cross = #add(#mul(a_high, b), #mul(a, b_high));
                        let low = #mul(a, b);
                        #add(low, #slli::<32>(cross)).simd_into(#token)
                    }
                })
            }
            "mul"
                if *self == Self::Sse2
                    && vec_ty.scalar_bits == 32
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) =>
            {
                fallback_method(op, vec_ty)
            }
            "mul" if vec_ty.scalar_bits == 8 => {
                self.kernel_method(op, vec_ty, |token| {
                    // https://stackoverflow.com/questions/8193601/sse-multiplication-16-x-uint8-t
                    let mullo = intrinsic_ident("mullo", "epi16", vec_ty.n_bits());
                    let set1 = intrinsic_ident("set1", "epi16", vec_ty.n_bits());
                    let and = intrinsic_ident("and", coarse_type(vec_ty), vec_ty.n_bits());
                    let or = intrinsic_ident("or", coarse_type(vec_ty), vec_ty.n_bits());
                    let slli = intrinsic_ident("slli", "epi16", vec_ty.n_bits());
                    if *self == Self::Sse2 {
                        let srli = intrinsic_ident("srli", "epi16", vec_ty.n_bits());
                        quote! {
                            let dst_even = #mullo(a.into(), b.into());
                            let dst_odd = #mullo(#srli::<8>(a.into()), #srli::<8>(b.into()));

                            #or(#slli(dst_odd, 8), #and(dst_even, #set1(0xFF))).simd_into(#token)
                        }
                    } else {
                        // LLVM's byte-multiplication lowering uses PMADDUBSW to calculate the
                        // odd byte of every i16 lane. The cleared adjacent byte means there is
                        // only one product per lane, so the saturating add cannot saturate.
                        // LLVM only uses this for 128-bit vectors while we apply it everywhere.
                        // Both llvm-mca and hardware benchmarks show this is beneficial.
                        let andnot =
                            intrinsic_ident("andnot", coarse_type(vec_ty), vec_ty.n_bits());
                        let maddubs = intrinsic_ident("maddubs", "epi16", vec_ty.n_bits());
                        quote! {
                            let a = a.into();
                            let b = b.into();
                            let low_mask = #set1(0xFF);
                            let dst_even = #mullo(a, b);
                            let dst_odd = #maddubs(a, #andnot(low_mask, b));

                            #or(#slli(dst_odd, 8), #and(dst_even, low_mask)).simd_into(#token)
                        }
                    }
                })
            }
            "shrv"
                if *self == Self::Avx2
                    && vec_ty.scalar == ScalarType::Int
                    && vec_ty.scalar_bits == 64 =>
            {
                // AVX2 has no packed arithmetic right shift for 64-bit lanes. For shift counts in
                // 0..=63, biasing the logical result reconstructs the sign extension:
                //     arithmetic = ((value >> count) ^ (MIN >> count)) - (MIN >> count)
                let set1 = set1_intrinsic(vec_ty);
                let srlv = intrinsic_ident("srlv", "epi64", vec_ty.n_bits());
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), vec_ty.n_bits());
                let sub = intrinsic_ident("sub", "epi64", vec_ty.n_bits());
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let value = a.into();
                        let counts = b.into();
                        let bias = #set1(i64::MIN);
                        let shifted_bias = #srlv(bias, counts);
                        let shifted = #srlv(value, counts);
                        #sub(#xor(shifted, shifted_bias), shifted_bias).simd_into(#token)
                    }
                })
            }
            "shrv"
                if *self != Self::Avx512
                    && vec_ty.scalar == ScalarType::Int
                    && vec_ty.scalar_bits == 64 =>
            {
                fallback_method(op, vec_ty)
            }
            "shlv" | "shrv"
                if *self == Self::Avx512
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
                    && matches!(vec_ty.scalar_bits, 8 | 16) =>
            {
                self.kernel_method(op, vec_ty, |token| {
                    self.handle_avx512_narrow_variable_shift(method, vec_ty, token)
                })
            }
            "shlv" | "shrv"
                if !(matches!(self, Self::Avx2 | Self::Avx512) && vec_ty.scalar_bits >= 32) =>
            {
                // x86 only has lane-wise variable shifts for wider lanes starting at AVX2.
                fallback_method(op, vec_ty)
            }
            "shlv" | "shrv" => self.kernel_method(op, vec_ty, |token| {
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let name = match (method, vec_ty.scalar) {
                    ("shrv", ScalarType::Int) => "srav",
                    ("shrv", _) => "srlv",
                    ("shlv", _) => "sllv",
                    _ => unreachable!(),
                };
                let intrinsic = intrinsic_ident(name, suffix, vec_ty.n_bits());
                quote! {
                    #intrinsic(a.into(), b.into()).simd_into(#token)
                }
            }),
            _ => self.kernel_method(op, vec_ty, |token| {
                let args = [quote! { a.into() }, quote! { b.into() }];
                let expr = x86::expr(method, vec_ty, &args);
                quote! {
                    #expr.simd_into(#token)
                }
            }),
        }
    }

    fn handle_avx512_narrow_variable_shift(
        &self,
        method: &str,
        vec_ty: &VecType,
        token: &Ident,
    ) -> TokenStream {
        assert!(
            *self == Self::Avx512,
            "narrow variable shifts are specialized for AVX-512"
        );
        assert!(
            matches!(vec_ty.scalar_bits, 8 | 16),
            "narrow variable shifts only handle 8-bit and 16-bit lanes"
        );
        let name = match (method, vec_ty.scalar) {
            ("shrv", ScalarType::Int) => "srav",
            ("shrv", _) => "srlv",
            ("shlv", _) => "sllv",
            _ => unreachable!(),
        };
        let shift_intrinsic = intrinsic_ident(name, "epi16", vec_ty.n_bits());

        if vec_ty.scalar_bits == 16 {
            return quote! {
                #shift_intrinsic(a.into(), b.into()).simd_into(#token)
            };
        }

        let ty_bits = vec_ty.n_bits();
        let and = intrinsic_ident("and", coarse_type(vec_ty), ty_bits);
        let set1_epi16 = intrinsic_ident("set1", "epi16", ty_bits);

        if method == "shlv" {
            // AVX-512 has variable shifts for i16 lanes but not i8 lanes. Treat each pair
            // of bytes as an i16 and shift its even and odd bytes along separate paths.
            let andnot = intrinsic_ident("andnot", coarse_type(vec_ty), ty_bits);
            let srli = intrinsic_ident("srli", "epi16", ty_bits);
            let blend = avx512_mask_blend_intrinsic(vec_ty);
            let odd_byte_mask = match ty_bits {
                128 => quote! { 0xaaaa_u16 },
                256 => quote! { 0xaaaa_aaaa_u32 },
                512 => quote! { 0xaaaa_aaaa_aaaa_aaaa_u64 },
                _ => unreachable!(),
            };

            return quote! {
                let val = a.into();
                let counts = b.into();
                let byte_mask = #set1_epi16(0x00ff);
                let lo_counts = #and(counts, byte_mask);
                let hi_counts = #srli::<8>(counts);
                // Left shifts cannot move bits from the odd byte into the even byte, so
                // only the odd-byte path needs its adjacent input byte cleared.
                let lo_shifted = #shift_intrinsic(val, lo_counts);
                let hi_values = #andnot(byte_mask, val);
                let hi_shifted = #shift_intrinsic(hi_values, hi_counts);
                // Mask bits set in odd byte positions select `hi_shifted`.
                #blend(#odd_byte_mask, lo_shifted, hi_shifted).simd_into(#token)
            };
        }

        let unpack_hi = unpack_intrinsic(ScalarType::Int, 8, false, ty_bits);
        let unpack_lo = unpack_intrinsic(ScalarType::Int, 8, true, ty_bits);
        let set0 = intrinsic_ident("setzero", coarse_type(vec_ty), ty_bits);
        let pack = pack_intrinsic(16, false, ty_bits);
        let value_extend = match (method, vec_ty.scalar) {
            ("shlv", _) | (_, ScalarType::Unsigned) => quote! { zero },
            ("shrv", ScalarType::Int) if ty_bits == 512 => {
                quote! { _mm512_movm_epi8(_mm512_cmpgt_epi8_mask(zero, val)) }
            }
            ("shrv", ScalarType::Int) => {
                let cmpgt = intrinsic_ident("cmpgt", "epi8", ty_bits);
                quote! { #cmpgt(zero, val) }
            }
            _ => unreachable!(),
        };

        quote! {
            let val = a.into();
            let counts = b.into();
            let zero = #set0();
            let value_extend = #value_extend;
            let lo_values = #unpack_lo(val, value_extend);
            let hi_values = #unpack_hi(val, value_extend);
            let lo_counts = #unpack_lo(counts, zero);
            let hi_counts = #unpack_hi(counts, zero);
            let byte_mask = #set1_epi16(0x00ff);
            let lo_shifted = #and(#shift_intrinsic(lo_values, lo_counts), byte_mask);
            let hi_shifted = #and(#shift_intrinsic(hi_values, hi_counts), byte_mask);
            #pack(lo_shifted, hi_shifted).simd_into(#token)
        }
    }

    fn shl_8bit(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let ty_bits = vec_ty.n_bits();
        let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits.max(16), false);

        let and = intrinsic_ident("and", coarse_type(vec_ty), ty_bits);
        let set1_epi8 = intrinsic_ident("set1", "epi8", ty_bits);
        let shift_intrinsic = intrinsic_ident("sll", suffix, ty_bits);

        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let val = a.into();
                let shift_count = _mm_cvtsi32_si128(shift.cast_signed());
                let mask_byte = 0xff_u32.wrapping_shr(shift) as i8;
                let byte_mask = #set1_epi8(mask_byte);
                #shift_intrinsic(#and(val, byte_mask), shift_count).simd_into(#token)
            }
        })
    }

    fn shr_8bit(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let ty_bits = vec_ty.n_bits();
        let and = intrinsic_ident("and", coarse_type(vec_ty), ty_bits);
        let set1_epi8 = intrinsic_ident("set1", "epi8", ty_bits);
        let shift_intrinsic = intrinsic_ident("srl", "epi16", ty_bits);
        let shift_fixup = match vec_ty.scalar {
            ScalarType::Unsigned => quote! {
                #and(shifted, byte_mask)
            },
            // Signed integers require special handling to implement sign extension
            ScalarType::Int => {
                let set0 = intrinsic_ident("setzero", coarse_type(vec_ty), ty_bits);
                let sign = if *self == Self::Avx512 && ty_bits == 512 {
                    quote! {
                        // there is no _mm512_cmpgt_epi8, so we need to use _mask variant
                        // and expand it back into a vector so that ternarylogic can use it
                        _mm512_movm_epi8(_mm512_cmpgt_epi8_mask(#set0(), val))
                    }
                } else {
                    let cmpgt = intrinsic_ident("cmpgt", "epi8", ty_bits);
                    quote! { #cmpgt(#set0(), val) }
                };
                if *self == Self::Avx512 {
                    // GFNI formulation was also considered, but it regresses latency:
                    // https://github.com/linebender/fearless_simd/pull/291#issuecomment-5107747999
                    let ternary = intrinsic_ident("ternarylogic", "epi32", ty_bits);
                    quote! {
                        let sign = #sign;
                        // Select shifted bits where the byte mask is set and sign bits elsewhere.
                        #ternary::<0xca>(byte_mask, shifted, sign)
                    }
                } else {
                    let andnot = intrinsic_ident("andnot", coarse_type(vec_ty), ty_bits);
                    let or = intrinsic_ident("or", coarse_type(vec_ty), ty_bits);
                    quote! {
                        let sign = #sign;
                        #or(#and(shifted, byte_mask), #andnot(byte_mask, sign))
                    }
                }
            }
            _ => unreachable!(),
        };

        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let val = a.into();
                let shift_count = _mm_cvtsi32_si128(shift.cast_signed());
                let mask_byte = 0xff_u32.wrapping_shr(shift) as i8;
                let byte_mask = #set1_epi8(mask_byte);
                let shifted = #shift_intrinsic(val, shift_count);
                let result = { #shift_fixup };
                result.simd_into(#token)
            }
        })
    }

    pub(crate) fn handle_shift(&self, op: Op, method: &str, vec_ty: &VecType) -> TokenStream {
        if *self != Self::Avx512
            && method == "shr"
            && vec_ty.scalar == ScalarType::Int
            && vec_ty.scalar_bits == 64
        {
            // Before AVX-512, reconstruct arithmetic right shift from logical shifts:
            // for counts in 0..=63, ((a >> count) ^ (MIN >> count)) - (MIN >> count)
            // sign-extends each lane. The same formulation works starting with SSE2.
            // Out-of-range counts remain implementation-defined, as for other shifts.
            let set1 = set1_intrinsic(vec_ty);
            let srl = intrinsic_ident("srl", "epi64", vec_ty.n_bits());
            let xor = intrinsic_ident("xor", coarse_type(vec_ty), vec_ty.n_bits());
            let sub = intrinsic_ident("sub", "epi64", vec_ty.n_bits());
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let value = a.into();
                    let count = _mm_cvtsi32_si128(shift.cast_signed());
                    let shifted_bias = #srl(#set1(i64::MIN), count);
                    let shifted = #srl(value, count);
                    #sub(#xor(shifted, shifted_bias), shifted_bias).simd_into(#token)
                }
            });
        }

        if vec_ty.scalar_bits == 8 {
            if method == "shl" {
                self.shl_8bit(op, vec_ty)
            } else {
                self.shr_8bit(op, vec_ty)
            }
        } else {
            let shift_op = match (method, vec_ty.scalar) {
                ("shr", ScalarType::Unsigned) => "srl",
                ("shr", ScalarType::Int) => "sra",
                ("shl", _) => "sll",
                _ => unreachable!(),
            };
            let ty_bits = vec_ty.n_bits();
            let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits.max(16), false);
            let shift_intrinsic = intrinsic_ident(shift_op, suffix, ty_bits);

            self.kernel_method(
                op,
                vec_ty,
                |token| {
                    quote! { #shift_intrinsic(a.into(), _mm_cvtsi32_si128(shift.cast_signed())).simd_into(#token) }
                },
            )
        }
    }

    pub(crate) fn handle_ternary(
        &self,
        op: Op,
        method_sig: TokenStream,
        method: &str,
        vec_ty: &VecType,
    ) -> TokenStream {
        match method {
            "mul_add_precise" if matches!(self, Self::Avx2 | Self::Avx512) => {
                let mul_add = generic_op_name("mul_add", vec_ty);
                quote! {
                    #method_sig {
                        self.#mul_add(a, b, c)
                    }
                }
            }
            "mul_add_precise" => fallback_method(op, vec_ty),
            "mul_sub_precise" if matches!(self, Self::Avx2 | Self::Avx512) => {
                let mul_sub = generic_op_name("mul_sub", vec_ty);
                quote! {
                    #method_sig {
                        self.#mul_sub(a, b, c)
                    }
                }
            }
            "mul_sub_precise" => {
                let mul_add_precise = generic_op_name("mul_add_precise", vec_ty);
                quote! {
                    #method_sig {
                        self.#mul_add_precise(a, b, -c)
                    }
                }
            }
            "mul_add" if matches!(self, Self::Avx2 | Self::Avx512) => {
                let intrinsic = simple_intrinsic("fmadd", vec_ty);
                self.kernel_method(
                    op,
                    vec_ty,
                    |token| quote! { #intrinsic(a.into(), b.into(), c.into()).simd_into(#token) },
                )
            }
            "mul_sub" if matches!(self, Self::Avx2 | Self::Avx512) => {
                let intrinsic = simple_intrinsic("fmsub", vec_ty);
                self.kernel_method(
                    op,
                    vec_ty,
                    |token| quote! { #intrinsic(a.into(), b.into(), c.into()).simd_into(#token) },
                )
            }
            "mul_add" => {
                quote! {
                    #method_sig {
                        a * b + c
                    }
                }
            }
            "mul_sub" => {
                quote! {
                    #method_sig {
                        a * b - c
                    }
                }
            }
            "clamp" => {
                if matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
                    generic_clamp_int(method_sig)
                } else {
                    self.kernel_method(op, vec_ty, |token| {
                        // On x86, min and max return the second source operand if one is NaN.
                        // Since we can assume that `b` and `c` are not NaN, this will propagate the NaN value of `a` correctly.
                        let max = x86::expr("max", vec_ty, &[quote! { b.into() }, quote! { a.into() }]);
                        let min = x86::expr("min", vec_ty, &[quote! { c.into() }, max]);
                        quote! {
                            debug_assert!(b.simd_le(c).all_true(), "clamp requires min <= max for all elements");
                            #min.simd_into(#token)
                        }
                    })
                }
            }
            _ => {
                let args = [
                    quote! { a.into() },
                    quote! { b.into() },
                    quote! { c.into() },
                ];

                let expr = x86::expr(method, vec_ty, &args);
                self.kernel_method(op, vec_ty, |token| {
                    quote! { #expr.simd_into(#token) }
                })
            }
        }
    }

    pub(crate) fn handle_select(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            if vec_ty.scalar == ScalarType::Mask {
                let lane_mask = avx512_mask_lane_bits(vec_ty);
                let a_bits = avx512_mask_bits_expr(quote! { a });
                let b_bits = avx512_mask_bits_expr(quote! { b });
                let c_bits = avx512_mask_bits_expr(quote! { c });
                let result = avx512_mask_value(
                    vec_ty,
                    quote! { ((#a_bits & #b_bits) | ((!#a_bits) & #c_bits)) & #lane_mask },
                );
                return quote! {
                    #method_sig {
                        #result
                    }
                };
            }

            let blend = avx512_mask_blend_intrinsic(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    #blend(a.val, c.into(), b.into()).simd_into(#token)
                }
            });
        }

        if *self == Self::Sse2 {
            let mask = match vec_ty.scalar {
                ScalarType::Float => {
                    let cast = cast_ident(
                        ScalarType::Mask,
                        ScalarType::Float,
                        vec_ty.scalar_bits,
                        vec_ty.scalar_bits,
                        vec_ty.n_bits(),
                    );
                    quote! { #cast(a.into()) }
                }
                _ => quote! { a.into() },
            };
            let expr = sse2_select_expr(vec_ty, mask, quote! { b.into() }, quote! { c.into() });
            return self.kernel_method(op, vec_ty, |token| {
                quote! { #expr.simd_into(#token) }
            });
        }

        // Our select ops' argument order is mask, a, b; Intel's intrinsics are b, a, mask
        let args = [
            quote! { c.into() },
            quote! { b.into() },
            match vec_ty.scalar {
                ScalarType::Float => {
                    let ident = cast_ident(
                        ScalarType::Mask,
                        ScalarType::Float,
                        vec_ty.scalar_bits,
                        vec_ty.scalar_bits,
                        vec_ty.n_bits(),
                    );
                    quote! { #ident(a.into()) }
                }
                _ => quote! { a.into() },
            },
        ];
        let expr = x86::expr("select", vec_ty, &args);

        self.kernel_method(op, vec_ty, |token| {
            quote! { #expr.simd_into(#token) }
        })
    }

    pub(crate) fn handle_split(&self, op: Op, vec_ty: &VecType, half_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let half_rust = half_ty.rust();
            let half_len = half_ty.len;
            let half_mask = avx512_mask_lane_bits(half_ty);
            return quote! {
                #method_sig {
                    let bits = u64::from(a.val);
                    (
                        #half_rust { val: (bits & #half_mask) as _, simd: self },
                        #half_rust { val: ((bits >> #half_len) & #half_mask) as _, simd: self },
                    )
                }
            };
        }

        if *self == Self::Avx512 && half_ty.n_bits() == 256 {
            let (lo, hi) = match vec_ty.scalar {
                ScalarType::Float if vec_ty.scalar_bits == 32 => (
                    quote! { _mm512_castps512_ps256(a.into()) },
                    quote! { _mm512_extractf32x8_ps::<1>(a.into()) },
                ),
                ScalarType::Float if vec_ty.scalar_bits == 64 => (
                    quote! { _mm512_castpd512_pd256(a.into()) },
                    quote! { _mm512_extractf64x4_pd::<1>(a.into()) },
                ),
                _ => (
                    quote! { _mm512_castsi512_si256(a.into()) },
                    quote! { _mm512_extracti64x4_epi64::<1>(a.into()) },
                ),
            };
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    (
                        #lo.simd_into(#token),
                        #hi.simd_into(#token),
                    )
                }
            });
        }

        if matches!(self, Self::Avx2 | Self::Avx512) && half_ty.n_bits() == 128 {
            let extract_op = match vec_ty.scalar {
                ScalarType::Float => "extractf128",
                _ => "extracti128",
            };
            let extract_intrinsic = intrinsic_ident(extract_op, coarse_type(vec_ty), 256);
            self.kernel_method(op, vec_ty, |token| {
                quote! {
                    (
                        #extract_intrinsic::<0>(a.into()).simd_into(#token),
                        #extract_intrinsic::<1>(a.into()).simd_into(#token),
                    )
                }
            })
        } else {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            generic_block_split(method_sig, half_ty, self.max_block_size())
        }
    }

    pub(crate) fn handle_combine(
        &self,
        op: Op,
        vec_ty: &VecType,
        combined_ty: &VecType,
    ) -> TokenStream {
        let method_sig = op.simd_trait_method_sig(vec_ty);
        if *self == Self::Avx512 && vec_ty.scalar == ScalarType::Mask {
            let combined_rust = combined_ty.rust();
            let shift = vec_ty.len;
            let lane_mask = avx512_mask_lane_bits(combined_ty);
            let bits = if avx512_mask_register_bits(combined_ty) == 64 {
                quote! { bits }
            } else {
                quote! { bits as _ }
            };
            return quote! {
                #method_sig {
                    let bits = (u64::from(a.val) | (u64::from(b.val) << #shift)) & #lane_mask;
                    #combined_rust { val: #bits, simd: self }
                }
            };
        }

        if *self == Self::Avx512 && combined_ty.n_bits() == 512 {
            let expr = match vec_ty.scalar {
                ScalarType::Float if vec_ty.scalar_bits == 32 => quote! {
                    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(a.into()), b.into())
                },
                ScalarType::Float if vec_ty.scalar_bits == 64 => quote! {
                    _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(a.into()), b.into())
                },
                _ => quote! {
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a.into()), b.into())
                },
            };
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    #expr.simd_into(#token)
                }
            });
        }

        if matches!(self, Self::Avx2 | Self::Avx512) && combined_ty.n_bits() == 256 {
            let suffix = match (vec_ty.scalar, vec_ty.scalar_bits) {
                (ScalarType::Float, 32) => "m128",
                (ScalarType::Float, 64) => "m128d",
                _ => "m128i",
            };
            let set_intrinsic = intrinsic_ident("setr", suffix, 256);
            self.kernel_method(
                op,
                vec_ty,
                |token| quote! { #set_intrinsic(a.into(), b.into()).simd_into(#token) },
            )
        } else {
            generic_block_combine(method_sig, combined_ty, self.max_block_size())
        }
    }

    pub(crate) fn handle_zip(&self, op: Op, vec_ty: &VecType, select_low: bool) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar != ScalarType::Mask && vec_ty.n_bits() >= 256 {
            let offset = if select_low { 0 } else { vec_ty.len / 2 };
            let indices = (0..vec_ty.len).map(|i| {
                let source_lane = offset + (i / 2);
                if i % 2 == 0 {
                    source_lane
                } else {
                    vec_ty.len + source_lane
                }
            });
            let idx = avx512_index_vector(vec_ty, indices);
            let permute = avx512_permutex2var_intrinsic(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    #permute(a.into(), #idx, b.into()).simd_into(#token)
                }
            });
        }

        self.kernel_method(op, vec_ty, |token| match vec_ty.n_bits() {
            128 => {
                let op = if select_low { "unpacklo" } else { "unpackhi" };

                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let unpack_intrinsic = intrinsic_ident(op, suffix, vec_ty.n_bits());
                quote! {
                    #unpack_intrinsic(a.into(), b.into()).simd_into(#token)
                }
            }
            256 => {
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let lo = intrinsic_ident("unpacklo", suffix, vec_ty.n_bits());
                let hi = intrinsic_ident("unpackhi", suffix, vec_ty.n_bits());
                let shuffle_immediate = if select_low {
                    quote! { 0b0010_0000 }
                } else {
                    quote! { 0b0011_0001 }
                };

                let shuffle = intrinsic_ident(
                    match vec_ty.scalar {
                        ScalarType::Float => "permute2f128",
                        _ => "permute2x128",
                    },
                    coarse_type(vec_ty),
                    256,
                );

                quote! {
                    let lo = #lo(a.into(), b.into());
                    let hi = #hi(a.into(), b.into());

                    #shuffle::<#shuffle_immediate>(lo, hi).simd_into(#token)
                }
            }
            _ => unreachable!(),
        })
    }

    pub(crate) fn handle_interleave(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 && vec_ty.scalar != ScalarType::Mask && vec_ty.n_bits() >= 256 {
            let lo_indices = (0..vec_ty.len).map(|i| {
                let source_lane = i / 2;
                if i % 2 == 0 {
                    source_lane
                } else {
                    vec_ty.len + source_lane
                }
            });
            let hi_indices = (0..vec_ty.len).map(|i| {
                let source_lane = (vec_ty.len / 2) + (i / 2);
                if i % 2 == 0 {
                    source_lane
                } else {
                    vec_ty.len + source_lane
                }
            });
            let lo_idx = avx512_index_vector(vec_ty, lo_indices);
            let hi_idx = avx512_index_vector(vec_ty, hi_indices);
            let permute = avx512_permutex2var_intrinsic(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let a = a.into();
                    let b = b.into();
                    (
                        #permute(a, #lo_idx, b).simd_into(#token),
                        #permute(a, #hi_idx, b).simd_into(#token),
                    )
                }
            });
        }

        match vec_ty.n_bits() {
            256 => {
                // Optimized path: compute unpacklo and unpackhi once, then use permute2f128 to
                // produce both zip_low and zip_high results. This avoids the redundant unpack
                // operations that occur when zip_low and zip_high are called separately.
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let lo = intrinsic_ident("unpacklo", suffix, 256);
                let hi = intrinsic_ident("unpackhi", suffix, 256);
                let shuffle = intrinsic_ident(
                    match vec_ty.scalar {
                        ScalarType::Float => "permute2f128",
                        _ => "permute2x128",
                    },
                    coarse_type(vec_ty),
                    256,
                );
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let lo = #lo(a.into(), b.into());
                        let hi = #hi(a.into(), b.into());
                        (
                            #shuffle::<0b0010_0000>(lo, hi).simd_into(#token),
                            #shuffle::<0b0011_0001>(lo, hi).simd_into(#token),
                        )
                    }
                })
            }
            _ => {
                // For 128-bit vectors, zip_low/zip_high are single instructions (unpacklo/unpackhi),
                // so there's no redundancy in calling them separately.
                let zip_low = generic_op_name("zip_low", vec_ty);
                let zip_high = generic_op_name("zip_high", vec_ty);
                let method_sig = op.simd_trait_method_sig(vec_ty);
                quote! {
                    #method_sig {
                        (self.#zip_low(a, b), self.#zip_high(a, b))
                    }
                }
            }
        }
    }

    pub(crate) fn handle_deinterleave(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Avx512 && avx512_should_use_unzip_permutex2var(vec_ty) {
            let even_indices = (0..vec_ty.len).map(|i| {
                if i < vec_ty.len / 2 {
                    i * 2
                } else {
                    vec_ty.len + ((i - vec_ty.len / 2) * 2)
                }
            });
            let odd_indices = (0..vec_ty.len).map(|i| {
                if i < vec_ty.len / 2 {
                    i * 2 + 1
                } else {
                    vec_ty.len + ((i - vec_ty.len / 2) * 2 + 1)
                }
            });
            let even_idx = avx512_index_vector(vec_ty, even_indices);
            let odd_idx = avx512_index_vector(vec_ty, odd_indices);
            let permute = avx512_permutex2var_intrinsic(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let a = a.into();
                    let b = b.into();
                    (
                        #permute(a, #even_idx, b).simd_into(#token),
                        #permute(a, #odd_idx, b).simd_into(#token),
                    )
                }
            });
        }

        if matches!(self, Self::Sse4_2 | Self::Avx2)
            && vec_ty.n_bits() == 128
            && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
            && matches!(vec_ty.scalar_bits, 8 | 16)
        {
            let mask = narrow_unzip_shuffle_mask(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let mask = #mask;
                    let a = _mm_shuffle_epi8(a.into(), mask);
                    let b = _mm_shuffle_epi8(b.into(), mask);
                    (
                        _mm_unpacklo_epi64(a, b).simd_into(#token),
                        _mm_unpackhi_epi64(a, b).simd_into(#token),
                    )
                }
            });
        }

        if *self == Self::Avx2
            && vec_ty.n_bits() == 256
            && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
            && matches!(vec_ty.scalar_bits, 8 | 16)
        {
            let mask = narrow_unzip_shuffle_mask(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let mask = #mask;
                    let a = _mm256_shuffle_epi8(a.into(), mask);
                    let b = _mm256_shuffle_epi8(b.into(), mask);
                    let low = _mm256_permute2x128_si256::<0b0010_0000>(a, b);
                    let high = _mm256_permute2x128_si256::<0b0011_0001>(a, b);
                    (
                        _mm256_unpacklo_epi64(low, high).simd_into(#token),
                        _mm256_unpackhi_epi64(low, high).simd_into(#token),
                    )
                }
            });
        }

        match vec_ty.n_bits() {
            256 => {
                // Optimized path: compute the per-input shuffles once, then use permute2f128 /
                // permute2x128 to produce both unzip_low and unzip_high results. This avoids
                // the redundant shuffle operations that occur when unzip_low and unzip_high are
                // called separately.
                let (t1, t2, shuffle) = self.unzip256_intermediates(vec_ty);
                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let t1 = #t1;
                        let t2 = #t2;
                        (
                            #shuffle::<0b0010_0000>(t1, t2).simd_into(#token),
                            #shuffle::<0b0011_0001>(t1, t2).simd_into(#token),
                        )
                    }
                })
            }
            _ => {
                // For 128-bit vectors, unzip_low/unzip_high are cheap, so there's no
                // redundancy in calling them separately.
                let unzip_low = generic_op_name("unzip_low", vec_ty);
                let unzip_high = generic_op_name("unzip_high", vec_ty);
                let method_sig = op.simd_trait_method_sig(vec_ty);
                quote! {
                    #method_sig {
                        (self.#unzip_low(a, b), self.#unzip_high(a, b))
                    }
                }
            }
        }
    }

    /// Returns `(t1_expr, t2_expr, shuffle_ident)` for 256-bit unzip operations.
    ///
    /// `t1` and `t2` are the per-input shuffles that separate even and odd elements.
    /// `shuffle` is the `permute2f128` / `permute2x128` intrinsic used to select
    /// the low or high halves via immediate `0b0010_0000` or `0b0011_0001`.
    fn unzip256_intermediates(&self, vec_ty: &VecType) -> (TokenStream, TokenStream, Ident) {
        let shuffle = intrinsic_ident(
            match vec_ty.scalar {
                ScalarType::Float => "permute2f128",
                _ => "permute2x128",
            },
            coarse_type(vec_ty),
            256,
        );

        let (t1, t2) = match vec_ty.scalar_bits {
            32 | 64 => {
                let kind = match vec_ty.scalar_bits {
                    32 => "permutevar8x32",
                    64 => "permute4x64",
                    _ => unreachable!(),
                };
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let intr = intrinsic_ident(kind, suffix, 256);
                let shuf = |input: TokenStream| match vec_ty.scalar_bits {
                    32 => quote! { #intr(#input, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)) },
                    64 => quote! { #intr::<0b11_01_10_00>(#input) },
                    _ => unreachable!(),
                };
                (shuf(quote! { a.into() }), shuf(quote! { b.into() }))
            }
            8 | 16 => {
                let mask = narrow_unzip_shuffle_mask(vec_ty);
                let shuf = |input: TokenStream| {
                    quote! {
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(
                            _mm256_shuffle_epi8(#input, #mask),
                        )
                    }
                };
                (shuf(quote! { a.into() }), shuf(quote! { b.into() }))
            }
            _ => unreachable!(),
        };

        (t1, t2, shuffle)
    }

    pub(crate) fn handle_unzip(&self, op: Op, vec_ty: &VecType, select_even: bool) -> TokenStream {
        if *self == Self::Avx512 && avx512_should_use_unzip_permutex2var(vec_ty) {
            let lane_offset = if select_even { 0 } else { 1 };
            let indices = (0..vec_ty.len).map(|i| {
                if i < vec_ty.len / 2 {
                    i * 2 + lane_offset
                } else {
                    vec_ty.len + ((i - vec_ty.len / 2) * 2 + lane_offset)
                }
            });
            let idx = avx512_index_vector(vec_ty, indices);
            let permute = avx512_permutex2var_intrinsic(vec_ty);
            return self.kernel_method(op, vec_ty, |token| {
                quote! {
                    #permute(a.into(), #idx, b.into()).simd_into(#token)
                }
            });
        }

        if *self == Self::Sse2
            && vec_ty.n_bits() == 128
            && matches!(
                vec_ty.scalar,
                ScalarType::Int | ScalarType::Mask | ScalarType::Unsigned
            )
            && matches!(vec_ty.scalar_bits, 8 | 16)
        {
            return fallback_method(op, vec_ty);
        }

        self.kernel_method(op, vec_ty, |token| {
            match (vec_ty.scalar, vec_ty.n_bits(), vec_ty.scalar_bits) {
                (ScalarType::Float, 128, _) => {
                    // 128-bit shuffle of floats or doubles; there are built-in SSE intrinsics for this
                    let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                    let intrinsic = intrinsic_ident("shuffle", suffix, vec_ty.n_bits());

                    let mask = match (vec_ty.scalar_bits, select_even) {
                        (32, true) => quote! { 0b10_00_10_00 },
                        (32, false) => quote! { 0b11_01_11_01 },
                        (64, true) => quote! { 0b00 },
                        (64, false) => quote! { 0b11 },
                        _ => unimplemented!(),
                    };

                    quote! { #intrinsic::<#mask>(a.into(), b.into()).simd_into(#token) }
                }
                (ScalarType::Int | ScalarType::Mask | ScalarType::Unsigned, 128, 64) => {
                    let op = if select_even { "unpacklo" } else { "unpackhi" };
                    let intrinsic = intrinsic_ident(op, "epi64", vec_ty.n_bits());

                    quote! {
                        #intrinsic(a.into(), b.into()).simd_into(#token)
                    }
                }
                (ScalarType::Int | ScalarType::Mask | ScalarType::Unsigned, 128, 32) => {
                    // 128-bit shuffle of 32-bit integers; unlike with floats, there is no single shuffle instruction that
                    // combines two vectors
                    let op = if select_even { "unpacklo" } else { "unpackhi" };
                    let intrinsic = intrinsic_ident(op, "epi64", vec_ty.n_bits());

                    quote! {
                        let t1 = _mm_shuffle_epi32::<0b11_01_10_00>(a.into());
                        let t2 = _mm_shuffle_epi32::<0b11_01_10_00>(b.into());
                        #intrinsic(t1, t2).simd_into(#token)
                    }
                }
                (ScalarType::Int | ScalarType::Mask | ScalarType::Unsigned, 128, 16 | 8) => {
                    // Separate out the even-indexed and odd-indexed elements
                    let mask = narrow_unzip_shuffle_mask(vec_ty);
                    let shuffle_epi8 = intrinsic_ident("shuffle", "epi8", vec_ty.n_bits());

                    // Select either the low or high half of each one
                    let op = if select_even { "unpacklo" } else { "unpackhi" };
                    let unpack_epi64 = intrinsic_ident(op, "epi64", vec_ty.n_bits());

                    quote! {
                        let mask = #mask;

                        let t1 = #shuffle_epi8(a.into(), mask);
                        let t2 = #shuffle_epi8(b.into(), mask);
                        #unpack_epi64(t1, t2).simd_into(#token)
                    }
                }
                (_, 256, _) => {
                    let (t1, t2, shuffle) = self.unzip256_intermediates(vec_ty);
                    let shuffle_immediate = if select_even {
                        quote! { 0b0010_0000 }
                    } else {
                        quote! { 0b0011_0001 }
                    };

                    quote! {
                        let t1 = #t1;
                        let t2 = #t2;
                        #shuffle::<#shuffle_immediate>(t1, t2).simd_into(#token)
                    }
                }
                _ => unimplemented!(),
            }
        })
    }

    pub(crate) fn handle_slide(
        &self,
        method_sig: TokenStream,
        vec_ty: &VecType,
        granularity: SlideGranularity,
    ) -> TokenStream {
        use SlideGranularity::*;

        let block_wrapper = vec_ty.aligned_wrapper();
        let combined_bytes = vec_ty.reinterpret(ScalarType::Unsigned, 8).rust();
        let scalar_bytes = vec_ty.scalar_bits / 8;
        let max_shift = match granularity {
            WithinBlocks => vec_ty.len / (vec_ty.n_bits() / 128),
            AcrossBlocks => vec_ty.len,
        };

        if *self == Self::Avx512
            && granularity == WithinBlocks
            && vec_ty.scalar != ScalarType::Mask
            && vec_ty.n_bits() >= 256
        {
            let alignr = format_ident!("dyn_alignr_{}", vec_ty.n_bits());
            let byte_shift = if scalar_bytes == 1 {
                quote! { SHIFT }
            } else {
                quote! { SHIFT * #scalar_bytes }
            };

            return quote! {
                #method_sig {
                    if SHIFT == 0 {
                        return a;
                    }
                    if SHIFT >= #max_shift {
                        return b;
                    }

                    let a = Bytes::to_bytes(a).val.0;
                    let b = Bytes::to_bytes(b).val.0;
                    let result = #alignr(self, b, a, #byte_shift);
                    Bytes::from_bytes(#combined_bytes {
                        val: #block_wrapper(result),
                        simd: self,
                    })
                }
            };
        }

        if *self == Self::Avx512 && granularity == AcrossBlocks && vec_ty.n_bits() >= 256 {
            let level = self.token();
            let ty = vec_ty.rust();
            let vec = quote! { #ty<#level> };
            // This deliberately expresses slides of every lane width as byte permutations.
            // LLVM folds the constant indices to the same instructions as the equivalent
            // element-width formulation, and the byte form avoids the poor constant-index
            // codegen of the floating-point permutex2var intrinsics:
            // https://github.com/rust-lang/rust/issues/159842
            let byte_ty = vec_ty.reinterpret(ScalarType::Unsigned, 8);
            let base_idx = avx512_index_vector(&byte_ty, 0..byte_ty.len);
            let set_shift = set1_intrinsic(&byte_ty);
            let add = simple_sign_unaware_intrinsic("add", &byte_ty);
            let permute = avx512_permutex2var_intrinsic(&byte_ty);
            let byte_shift = if scalar_bytes == 1 {
                quote! { shift }
            } else {
                quote! { shift * #scalar_bytes }
            };

            return quote! {
                #method_sig {
                    crate::kernel!(
                        #[inline(always)]
                        fn kernel(token: #level, a: #vec, b: #vec, shift: usize) -> #vec {
                            if shift >= #max_shift {
                                return b;
                            }

                            let idx = #add(#base_idx, #set_shift((#byte_shift) as i8));
                            let result = #permute(
                                Bytes::to_bytes(a).val.0,
                                idx,
                                Bytes::to_bytes(b).val.0,
                            );
                            Bytes::from_bytes(#combined_bytes {
                                val: #block_wrapper(result),
                                simd: token,
                            })
                        }
                    );

                    kernel(self, a, b, SHIFT)
                }
            };
        }

        let alignr_op = match (granularity, vec_ty.n_bits(), self) {
            (WithinBlocks, 128, _) => {
                panic!("This should have been handled by generic_op");
            }
            (WithinBlocks, _, _) | (_, 128, _) => {
                // For WithinBlocks, use elements per 128-bit block; for 128-bit vectors, use total elements
                format_ident!("dyn_alignr_{}", vec_ty.n_bits())
            }
            (AcrossBlocks, 256 | 512, Self::Sse2 | Self::Sse4_2) => {
                // Inter-block shift or rotate in 128-bit x86 backends: use cross_block_alignr

                format_ident!("cross_block_alignr_128x{}", vec_ty.n_bits() / 128)
            }
            (AcrossBlocks, 256 | 512, Self::Avx2) => {
                format_ident!("cross_block_alignr_256x{}", vec_ty.n_bits() / 256)
            }
            _ => unimplemented!(),
        };
        let byte_shift = if scalar_bytes == 1 {
            quote! { SHIFT }
        } else {
            quote! { SHIFT * #scalar_bytes }
        };

        quote! {
            #method_sig {
                if SHIFT >= #max_shift {
                    return b;
                }

                // b and a are swapped here to match ARM's vext semantics. For vext, we can think of `a` as the "left",
                // and we concatenate `b` to its "right". This makes sense, since `a` is the left-hand side and `b` is
                // the right-hand side. x86's `alignr` is backwards, and treats `b` as the high/left block.
                let result = #alignr_op(
                    self,
                    Bytes::to_bytes(b).val.0,
                    Bytes::to_bytes(a).val.0,
                    #byte_shift,
                );
                Bytes::from_bytes(#combined_bytes {
                    val: #block_wrapper(result),
                    simd: self,
                })
            }
        }
    }

    pub(crate) fn handle_swizzle_dyn_within_blocks(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let bytes_ty = vec_ty.bytes_ty();
        let bytes = bytes_ty.rust();
        let wrapper = bytes_ty.aligned_wrapper();

        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }

        self.kernel_method(op, vec_ty, |token| {
            let body = if *self == Self::Avx512 {
                match vec_ty.n_bits() {
                    128 => quote! {
                        let bytes = Bytes::to_bytes(a).val.0;
                        let result = _mm_mask_shuffle_epi8(bytes, u16::MAX, bytes, indices.into());
                    },
                    256 => quote! {
                        let bytes = Bytes::to_bytes(a).val.0;
                        let result = _mm256_mask_shuffle_epi8(bytes, u32::MAX, bytes, indices.into());
                    },
                    512 => quote! {
                        let result =
                            _mm512_shuffle_epi8(Bytes::to_bytes(a).val.0, indices.into());
                    },
                    _ => unreachable!(),
                }
            } else {
                let shuffle = simple_sign_unaware_intrinsic("shuffle", &bytes_ty);
                quote! {
                    let result = #shuffle(Bytes::to_bytes(a).val.0, indices.into());
                }
            };

            quote! {
                #body
                Bytes::from_bytes(#bytes {
                    val: #wrapper(result),
                    simd: #token,
                })
            }
        })
    }

    pub(crate) fn handle_swizzle_dyn(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let bytes_ty = vec_ty.bytes_ty();
        let bytes = bytes_ty.rust();
        let wrapper = bytes_ty.aligned_wrapper();

        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }

        // Emulated wider variants delegate to swizzle_dyn_precise
        // because zeroes let us cheaply join table parts, and on AVX2 zeroing is already very cheap
        // through a clever trick: https://shnatsel.github.io/improving-std-simd-swizzle-dyn/#optimizing-avx2
        if matches!(
            (*self, vec_ty.n_bits()),
            (Self::Sse4_2, 256 | 512) | (Self::Avx2, 512)
        ) {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let precise = generic_op_name("swizzle_dyn_precise", vec_ty);
            return quote! {
                #method_sig {
                    self.#precise(a, indices)
                }
            };
        }

        // lower into native ops for native-width vectors
        self.kernel_method(op, vec_ty, |token| {
            let body = match (*self, vec_ty.n_bits()) {
                (Self::Sse4_2 | Self::Avx2, 128) => quote! {
                    let result =
                        _mm_shuffle_epi8(Bytes::to_bytes(a).val.0, indices.into());
                },
                (Self::Avx2, 256) => quote! {
                    let bytes = Bytes::to_bytes(a).val.0;
                    let indices = indices.into();
                    let swapped = _mm256_permute2x128_si256::<0x01>(bytes, bytes);

                    // For an in-range index, set the sign bit in the shuffle
                    // control for the table half that does not contain the
                    // requested byte. The high output lane has the opposite
                    // local/remote mapping.
                    let lane_bias = _mm256_set_m128i(
                        _mm_set1_epi8(-16),
                        _mm_set1_epi8(112),
                    );
                    let local_control = _mm256_add_epi8(indices, lane_bias);
                    let remote_control =
                        _mm256_xor_si256(local_control, _mm256_set1_epi8(i8::MIN));

                    let local = _mm256_shuffle_epi8(bytes, local_control);
                    let remote = _mm256_shuffle_epi8(swapped, remote_control);
                    let result = _mm256_or_si256(local, remote);
                },
                (Self::Avx512, 128 | 256 | 512) => {
                    let permute = intrinsic_ident("permutexvar", "epi8", vec_ty.n_bits());
                    quote! {
                        let result =
                            #permute(indices.into(), Bytes::to_bytes(a).val.0);
                    }
                }
                _ => unreachable!(),
            };

            quote! {
                #body
                Bytes::from_bytes(#bytes {
                    val: #wrapper(result),
                    simd: #token,
                })
            }
        })
    }

    pub(crate) fn handle_swizzle_dyn_precise(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let bytes_ty = vec_ty.bytes_ty();
        let bytes = bytes_ty.rust();
        let wrapper = bytes_ty.aligned_wrapper();

        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }

        self.kernel_method(op, vec_ty, |token| {
            let body = match (*self, vec_ty.n_bits()) {
                (Self::Sse4_2 | Self::Avx2, 128) => quote! {
                    let indices = indices.into();
                    // Adding 0x70 preserves the selector nibble for indices 0..=15.
                    // Every larger index gets its high bit set, so PSHUFB returns zero.
                    // This is about equivalent for native sizes, but performs much better
                    // when decomposing concat_swizzle_dyn into these ops.
                    let zeroing_indices = _mm_adds_epu8(indices, _mm_set1_epi8(0x70));
                    let result = _mm_shuffle_epi8(Bytes::to_bytes(a).val.0, zeroing_indices);
                    let result_bytes = #bytes { val: #wrapper(result), simd: #token };
                },
                (Self::Sse4_2, 256 | 512) | (Self::Avx2, 512) => {
                    recursive_swizzle_dyn_precise_body(vec_ty, token)
                }
                (Self::Avx2, 256) => quote! {
                    let bytes = Bytes::to_bytes(a);
                    let indices = indices.into();
                    let swapped = _mm256_permute2x128_si256::<0x01>(bytes.val.0, bytes.val.0);

                    // Adding 0x60 preserves the low nibble and bit 4 for valid
                    // indices 0..=31. Larger indices get their high bit set, so
                    // VPSHUFB supplies the required out-of-bounds zeroing.
                    let control = _mm256_adds_epu8(indices, _mm256_set1_epi8(0x60));

                    let local = _mm256_shuffle_epi8(bytes.val.0, control);
                    let remote = _mm256_shuffle_epi8(swapped, control);

                    // In the low lane, adding 0x10 moves the valid index's bit 4
                    // into the sign bit. The high lane has the opposite
                    // local/remote mapping, so adding 0x90 flips the selection.
                    // Out-of-range indices already zeroed both shuffle results,
                    // making the blend selection irrelevant for them.
                    let select_bias = _mm256_set_m128i(
                        _mm_set1_epi8(-112),
                        _mm_set1_epi8(16),
                    );
                    let select_remote = _mm256_add_epi8(control, select_bias);
                    let result = _mm256_blendv_epi8(local, remote, select_remote);
                    let result_bytes = #bytes { val: #wrapper(result), simd: #token };
                },
                (Self::Avx512, 128 | 256 | 512) => {
                    let min = intrinsic_ident("min", "epu8", vec_ty.n_bits());
                    let permute = intrinsic_ident("permutex2var", "epi8", vec_ty.n_bits());
                    let set1 = set1_intrinsic(&bytes_ty);
                    let setzero =
                        intrinsic_ident("setzero", coarse_type(&bytes_ty), vec_ty.n_bits());
                    let byte_count = signed_literal(bytes_ty.len as u64, 8);
                    quote! {
                        let bytes = Bytes::to_bytes(a).val.0;
                        let indices = indices.into();
                        // Clamp out-of-range indices to the first byte of a
                        // second, all-zero table.
                        let indices = #min(indices, #set1(#byte_count));
                        let result = #permute(bytes, indices, #setzero());
                        let result_bytes = #bytes { val: #wrapper(result), simd: #token };
                    }
                }
                _ => unreachable!(),
            };

            quote! {
                #body
                Bytes::from_bytes(result_bytes)
            }
        })
    }

    pub(crate) fn handle_avx2_shuffle_wide(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let precise = matches!(op.sig, OpSig::ShuffleDynPrecise);
        let index_ty = vec_ty.cast(ScalarType::Unsigned);
        let index_name = index_ty.rust();
        let half_ty = VecType::new(ScalarType::Unsigned, vec_ty.scalar_bits, vec_ty.len / 2);
        let half_name = half_ty.rust();
        let split = generic_op_name("split", &index_ty);
        let combine = generic_op_name("combine", &half_ty);
        let level = self.token();
        let total_len = vec_ty.len;
        let (result_lo, result_hi, source_lo, source_hi, indices_lo, indices_hi) =
            match vec_ty.scalar_bits {
                32 => (
                    format_ident!("shuffle_result_low"),
                    format_ident!("shuffle_result_high"),
                    format_ident!("shuffle_source_low"),
                    format_ident!("shuffle_source_high"),
                    format_ident!("shuffle_indices_low"),
                    format_ident!("shuffle_indices_high"),
                ),
                64 => (
                    format_ident!("shuffle_result_low"),
                    format_ident!("shuffle_result_high"),
                    format_ident!("shuffle_source_low"),
                    format_ident!("shuffle_source_high"),
                    format_ident!("shuffle_indices_low"),
                    format_ident!("shuffle_indices_high"),
                ),
                _ => unreachable!(),
            };
        let make_half = |src_lo: &Ident, src_hi: &Ident, idx: &Ident| match vec_ty.scalar_bits {
            32 => {
                let valid = if precise {
                    let invalid_mask =
                        Literal::i32_suffixed(!(i32::try_from(total_len).unwrap() - 1));
                    quote! {
                        let valid = _mm256_cmpeq_epi32(
                            _mm256_and_si256(
                                #idx.val.0,
                                _mm256_set1_epi32(#invalid_mask),
                            ),
                            _mm256_setzero_si256(),
                        );
                        let result = _mm256_and_si256(result, valid);
                    }
                } else {
                    TokenStream::new()
                };
                quote! {{
                    let low_candidate =
                        _mm256_permutevar8x32_epi32(#src_lo.val.0, #idx.val.0);
                    let high_candidate =
                        _mm256_permutevar8x32_epi32(#src_hi.val.0, #idx.val.0);
                    let select_high = _mm256_slli_epi32::<28>(#idx.val.0);
                    let result = _mm256_castps_si256(_mm256_blendv_ps(
                        _mm256_castsi256_ps(low_candidate),
                        _mm256_castsi256_ps(high_candidate),
                        _mm256_castsi256_ps(select_high),
                    ));
                    #valid
                    #half_name {
                        val: crate::support::Aligned256(result),
                        simd: token,
                    }
                }}
            }
            64 => {
                let valid = if precise {
                    let invalid_mask =
                        Literal::i64_suffixed(!(i64::try_from(total_len).unwrap() - 1));
                    quote! {
                        let valid = _mm256_cmpeq_epi64(
                            _mm256_and_si256(
                                #idx.val.0,
                                _mm256_set1_epi64x(#invalid_mask),
                            ),
                            _mm256_setzero_si256(),
                        );
                        let result = _mm256_and_si256(result, valid);
                    }
                } else {
                    TokenStream::new()
                };
                quote! {{
                    let dword_indices = _mm256_shuffle_epi32::<0xA0>(#idx.val.0);
                    let dword_indices = _mm256_slli_epi32::<1>(dword_indices);
                    let dword_indices = _mm256_or_si256(
                        dword_indices,
                        _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1),
                    );
                    let low_candidate = _mm256_permutevar8x32_epi32(
                        #src_lo.val.0,
                        dword_indices,
                    );
                    let high_candidate = _mm256_permutevar8x32_epi32(
                        #src_hi.val.0,
                        dword_indices,
                    );
                    let select_high = _mm256_slli_epi64::<61>(#idx.val.0);
                    let result = _mm256_castpd_si256(_mm256_blendv_pd(
                        _mm256_castsi256_pd(low_candidate),
                        _mm256_castsi256_pd(high_candidate),
                        _mm256_castsi256_pd(select_high),
                    ));
                    #valid
                    #half_name {
                        val: crate::support::Aligned256(result),
                        simd: token,
                    }
                }}
            }
            _ => unreachable!(),
        };
        let result_lo_expr = make_half(&source_lo, &source_hi, &indices_lo);
        let result_hi_expr = make_half(&source_lo, &source_hi, &indices_hi);
        self.kernel_method(op, vec_ty, |_| {
            quote! {
                let source: #index_name<#level> = a.bitcast();
                let (#source_lo, #source_hi) = token.#split(source);
                let (#indices_lo, #indices_hi) = token.#split(indices);
                let #result_lo = #result_lo_expr;
                let #result_hi = #result_hi_expr;
                let result = token.#combine(#result_lo, #result_hi);
                result.bitcast()
            }
        })
    }

    pub(crate) fn handle_avx2_shuffle_16(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let precise = matches!(op.sig, OpSig::ShuffleDynPrecise);
        let bytes_ty = vec_ty.bytes_ty();
        let swizzle = generic_op_name(
            if precise {
                "swizzle_dyn_precise"
            } else {
                "swizzle_dyn"
            },
            &bytes_ty,
        );
        let total_len = vec_ty.len;

        self.kernel_method(op, vec_ty, |token| {
            let mut counter = 0;
            let byte_indices = avx2_shuffle_16_indices(
                vec_ty,
                &quote! { indices },
                precise,
                total_len,
                token,
                &mut counter,
            );
            quote! {
                let byte_indices = #byte_indices;
                Bytes::from_bytes(token.#swizzle(Bytes::to_bytes(a), byte_indices))
            }
        })
    }

    pub(crate) fn handle_sse42_shuffle_dyn(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let precise = matches!(op.sig, OpSig::ShuffleDynPrecise);
        if vec_ty.scalar_bits == 64 && vec_ty.len == 2 {
            let level = self.token();
            return self.kernel_method(op, vec_ty, |_| {
                // Valid indices are 0 or 1, so each output lane either comes from the same
                // lane of `a` or from the swapped lane. Compare against the lane indices
                // [1, 0] to get the swap mask; use the sign-bit lane blend to avoid the
                // byte-index construction and byte swizzle.
                let select = quote! {
                    let source: u64x2<#level> = a.bitcast();
                    let indices = indices.val.0;
                    let choose_swap = _mm_cmpeq_epi64(indices, _mm_set_epi64x(0i64, 1i64));
                    let swapped = _mm_shuffle_epi32::<0x4E>(source.val.0);
                    let selected = _mm_castpd_si128(_mm_blendv_pd(
                        _mm_castsi128_pd(source.val.0),
                        _mm_castsi128_pd(swapped),
                        _mm_castsi128_pd(choose_swap),
                    ));
                };
                let result = if precise {
                    quote! {
                        let outside = _mm_and_si128(indices, _mm_set1_epi64x(-2i64));
                        let valid = _mm_cmpeq_epi64(outside, _mm_setzero_si128());
                        let result = _mm_and_si128(selected, valid);
                    }
                } else {
                    quote! {
                        let result = selected;
                    }
                };
                quote! {
                    #select
                    #result
                    u64x2 {
                        val: crate::support::Aligned128(result),
                        simd: token,
                    }.bitcast()
                }
            });
        }
        let bytes_ty = vec_ty.bytes_ty();
        let swizzle = generic_op_name(
            if precise {
                "swizzle_dyn_precise"
            } else {
                "swizzle_dyn"
            },
            &bytes_ty,
        );
        let total_len = vec_ty.len;

        self.kernel_method(op, vec_ty, |token| {
            let mut counter = 0;
            let byte_indices = sse42_shuffle_indices(
                vec_ty,
                &quote! { indices },
                precise,
                total_len,
                token,
                &mut counter,
            );
            quote! {
                let byte_indices = #byte_indices;
                Bytes::from_bytes(token.#swizzle(Bytes::to_bytes(a), byte_indices))
            }
        })
    }

    pub(crate) fn handle_shuffle_dyn(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }
        if *self == Self::Sse4_2 {
            return self.handle_sse42_shuffle_dyn(op, vec_ty);
        }
        if *self == Self::Avx2 && vec_ty.scalar_bits == 16 {
            return self.handle_avx2_shuffle_16(op, vec_ty);
        }
        if *self == Self::Avx2 && vec_ty.scalar_bits == 8 {
            return shuffle_to_swizzle_method(&op, vec_ty);
        }
        if *self == Self::Avx2 && matches!(vec_ty.scalar_bits, 32 | 64) && vec_ty.n_bits() == 512 {
            return self.handle_avx2_shuffle_wide(op, vec_ty);
        }

        let native = match *self {
            Self::Avx512 => {
                matches!(vec_ty.scalar_bits, 8 | 16 | 32 | 64)
                    && matches!(vec_ty.n_bits(), 128 | 256 | 512)
            }
            Self::Avx2 => {
                matches!(vec_ty.scalar_bits, 32 | 64) && matches!(vec_ty.n_bits(), 128 | 256)
            }
            _ => false,
        };
        if !native {
            return shuffle_to_swizzle_method(&op, vec_ty);
        }

        let precise = matches!(op.sig, OpSig::ShuffleDynPrecise);
        let index_ty = vec_ty.cast(ScalarType::Unsigned);
        let index_name = index_ty.rust();
        let wrapper = index_ty.aligned_wrapper();
        let len = vec_ty.len;
        let level = self.token();
        let len_literal = match vec_ty.scalar_bits {
            8 => Literal::u8_suffixed(u8::try_from(len).unwrap()),
            16 => Literal::u16_suffixed(u16::try_from(len).unwrap()),
            32 => Literal::u32_suffixed(u32::try_from(len).unwrap()),
            64 => Literal::u64_suffixed(u64::try_from(len).unwrap()),
            _ => unreachable!(),
        };

        self.kernel_method(op, vec_ty, |token| {
            let source = quote! {
                let source: #index_name<#level> = a.bitcast();
            };
            let permuted = match (*self, vec_ty.scalar_bits, vec_ty.n_bits()) {
                // AVX-512 compares into mask registers and permutes both use port 5 on
                // older Intel cores, bottlenecking at two cycles. Clamping instead lets
                // the minimum use the other vector ports; the clamped index selects the
                // first byte of a second, all-zero table. Keep compare-and-mask for
                // 64-bit lanes, where Zen 4/5 prefer it and Intel ties.
                (Self::Avx512, bits, n_bits) if precise && bits != 64 => {
                    let suffix = match bits {
                        8 => "epi8",
                        16 => "epi16",
                        32 => "epi32",
                        _ => unreachable!(),
                    };
                    let min_suffix = match bits {
                        8 => "epu8",
                        16 => "epu16",
                        32 => "epu32",
                        _ => unreachable!(),
                    };
                    let min = intrinsic_ident("min", min_suffix, n_bits);
                    let permute = intrinsic_ident("permutex2var", suffix, n_bits);
                    let set1 = set1_intrinsic(&index_ty);
                    let setzero = intrinsic_ident("setzero", coarse_type(&index_ty), n_bits);
                    let len_splat =
                        signed_literal(u64::try_from(len).unwrap(), u32::try_from(bits).unwrap());
                    quote! {
                        let clamped = #min(indices.val.0, #set1(#len_splat));
                        let permuted = #permute(source.val.0, clamped, #setzero());
                    }
                }
                // AVX-512 has no 128-bit VPERMD/VPERMQ. A relaxed 32-bit shuffle can
                // use AVX VPERMILPS, while 64-bit uses a concatenated pair of copies of
                // the source through VPERMT2Q.
                (Self::Avx512, 32, 128) => quote! {
                    let permuted = _mm_castps_si128(_mm_permutevar_ps(
                        _mm_castsi128_ps(source.val.0),
                        indices.val.0,
                    ));
                },
                (Self::Avx512, 64, 128) => quote! {
                    let permuted =
                        _mm_permutex2var_epi64(source.val.0, indices.val.0, source.val.0);
                },
                (Self::Avx512, bits, n_bits) => {
                    let suffix = match bits {
                        8 => "epi8",
                        16 => "epi16",
                        32 => "epi32",
                        64 => "epi64",
                        _ => unreachable!(),
                    };
                    let permute = intrinsic_ident("permutexvar", suffix, n_bits);
                    quote! {
                        let permuted = #permute(indices.val.0, source.val.0);
                    }
                }
                (Self::Avx2, 32, 128) => quote! {
                    let permuted = _mm_castps_si128(_mm_permutevar_ps(
                        _mm_castsi128_ps(source.val.0),
                        indices.val.0,
                    ));
                },
                (Self::Avx2, 32, 256) => quote! {
                    let permuted =
                        _mm256_permutevar8x32_epi32(source.val.0, indices.val.0);
                },
                (Self::Avx2, 64, 128) => quote! {
                    let dword_indices = _mm_shuffle_epi32::<0xA0>(indices.val.0);
                    let dword_indices = _mm_slli_epi32::<1>(dword_indices);
                    let dword_indices = _mm_or_si128(
                        dword_indices,
                        _mm_setr_epi32(0, 1, 0, 1),
                    );
                    let permuted = _mm_castps_si128(_mm_permutevar_ps(
                        _mm_castsi128_ps(source.val.0),
                        dword_indices,
                    ));
                },
                (Self::Avx2, 64, 256) => quote! {
                    let dword_indices = _mm256_shuffle_epi32::<0xA0>(indices.val.0);
                    let dword_indices = _mm256_slli_epi32::<1>(dword_indices);
                    let dword_indices = _mm256_or_si256(
                        dword_indices,
                        _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1),
                    );
                    let permuted =
                        _mm256_permutevar8x32_epi32(source.val.0, dword_indices);
                },
                _ => unreachable!(),
            };
            let needs_select = precise && !(*self == Self::Avx512 && vec_ty.scalar_bits != 64);
            let (validity, select) = if needs_select {
                if *self == Self::Avx512 {
                    (
                        quote! { let valid = indices.simd_lt(#len_literal); },
                        quote! {
                            let zero = #index_name::splat(#token, 0);
                            let permuted = valid.select(permuted, zero);
                        },
                    )
                } else {
                    // Lane counts are powers of two, so an index is valid iff it has no
                    // bits above the lane-index bits set. Emit the bitmask test directly so
                    // LLVM does not turn it into a longer signed-compare sequence.
                    let bits = vec_ty.scalar_bits;
                    let n_bits = vec_ty.n_bits();
                    let bit_suffix = match bits {
                        32 => "epi32",
                        64 => "epi64",
                        _ => unreachable!(),
                    };
                    let set1_suffix = match bits {
                        32 => "epi32",
                        64 => "epi64x",
                        _ => unreachable!(),
                    };
                    let and_suffix = if n_bits == 128 { "si128" } else { "si256" };
                    let and = intrinsic_ident("and", and_suffix, n_bits);
                    let set1 = intrinsic_ident("set1", set1_suffix, n_bits);
                    let cmp = intrinsic_ident("cmpeq", bit_suffix, n_bits);
                    let zero = if n_bits == 128 {
                        quote! { _mm_setzero_si128() }
                    } else {
                        quote! { _mm256_setzero_si256() }
                    };
                    let invalid_mask = match bits {
                        32 => Literal::i32_suffixed(!(i32::try_from(len).unwrap() - 1)),
                        64 => Literal::i64_suffixed(!(i64::try_from(len).unwrap() - 1)),
                        _ => unreachable!(),
                    };
                    (
                        quote! {
                            let outside = #and(indices.val.0, #set1(#invalid_mask));
                            let valid = #cmp(outside, #zero);
                            let permuted = #index_name {
                                val: #wrapper(#and(permuted.val.0, valid)),
                                simd: #token,
                            };
                        },
                        TokenStream::new(),
                    )
                }
            } else {
                (TokenStream::new(), TokenStream::new())
            };
            quote! {
                #source
                #permuted
                let permuted = #index_name {
                    val: #wrapper(permuted),
                    simd: #token,
                };
                #validity
                #select
                permuted.bitcast()
            }
        })
    }

    pub(crate) fn handle_concat_swizzle_dyn(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let bytes_ty = vec_ty.bytes_ty();
        let bytes = bytes_ty.rust();
        let wrapper = bytes_ty.aligned_wrapper();

        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }

        // These paths already have cheap precise building blocks. Using them here also keeps the
        // concat implementation shared with wider recursive expansions. AVX2 deliberately uses
        // the lower-register-pressure precise formulation for relaxed 256-bit swizzles.
        if matches!(
            (*self, vec_ty.n_bits()),
            (Self::Sse4_2 | Self::Avx2, 128 | 256 | 512)
        ) {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let precise = generic_op_name("concat_swizzle_dyn_precise", vec_ty);
            return quote! {
                #method_sig {
                    self.#precise(a, b, indices)
                }
            };
        }

        self.kernel_method(op, vec_ty, |token| {
            let body = match (*self, vec_ty.n_bits()) {
                (Self::Avx512, 128 | 256 | 512) => {
                    let permute = intrinsic_ident("permutex2var", "epi8", vec_ty.n_bits());
                    quote! {
                        let result = #permute(
                            Bytes::to_bytes(a).val.0,
                            indices.into(),
                            Bytes::to_bytes(b).val.0,
                        );
                    }
                }
                _ => unreachable!(),
            };

            quote! {
                #body
                Bytes::from_bytes(#bytes {
                    val: #wrapper(result),
                    simd: #token,
                })
            }
        })
    }

    pub(crate) fn handle_concat_swizzle_dyn_precise(
        &self,
        op: Op,
        vec_ty: &VecType,
    ) -> TokenStream {
        let bytes_ty = vec_ty.bytes_ty();
        let bytes = bytes_ty.rust();
        let wrapper = bytes_ty.aligned_wrapper();

        if *self == Self::Sse2 {
            return fallback_method(op, vec_ty);
        }

        if matches!(
            (*self, vec_ty.n_bits()),
            (Self::Sse4_2, 128 | 256 | 512) | (Self::Avx2, 128)
        ) {
            let method_sig = op.simd_trait_method_sig(vec_ty);
            let body = concat_swizzle_dyn_precise_body(vec_ty, &quote! { self });
            return quote! {
                #method_sig {
                    #body
                    Bytes::from_bytes(result_bytes)
                }
            };
        }

        self.kernel_method(op, vec_ty, |token| {
            let body = match (*self, vec_ty.n_bits()) {
                (Self::Avx2, 256) => {
                    let result = avx2_concat_swizzle_256_precise(
                        quote! { Bytes::to_bytes(a).val.0 },
                        quote! { Bytes::to_bytes(b).val.0 },
                        quote! { indices.into() },
                    );
                    quote! {
                        let result = #result;
                        let result_bytes = #bytes { val: #wrapper(result), simd: #token };
                    }
                }
                (Self::Avx2, 512) => {
                    let result_low = avx2_concat_swizzle_512_half_precise(
                        quote! { a_bytes },
                        quote! { b_bytes },
                        quote! { indices_bytes[0] },
                    );
                    let result_high = avx2_concat_swizzle_512_half_precise(
                        quote! { a_bytes },
                        quote! { b_bytes },
                        quote! { indices_bytes[1] },
                    );
                    quote! {
                        let a_bytes = Bytes::to_bytes(a).val.0;
                        let b_bytes = Bytes::to_bytes(b).val.0;
                        let indices_bytes = indices.val.0;
                        let result_low = #result_low;
                        let result_high = #result_high;
                        let result_bytes = #bytes {
                            val: #wrapper([result_low, result_high]),
                            simd: #token,
                        };
                    }
                }
                (Self::Avx512, 128 | 256 | 512) => {
                    let cmplt = intrinsic_ident("cmplt", "epu8_mask", vec_ty.n_bits());
                    let maskz_permute =
                        intrinsic_ident("maskz_permutex2var", "epi8", vec_ty.n_bits());
                    let set1 = set1_intrinsic(&bytes_ty);
                    let table_len = signed_literal((bytes_ty.len * 2) as u64, 8);
                    quote! {
                        let a_bytes = Bytes::to_bytes(a).val.0;
                        let b_bytes = Bytes::to_bytes(b).val.0;
                        let indices = indices.into();
                        let in_range = #cmplt(indices, #set1(#table_len));
                        let result = #maskz_permute(in_range, a_bytes, indices, b_bytes);
                        let result_bytes = #bytes { val: #wrapper(result), simd: #token };
                    }
                }
                _ => unreachable!(),
            };

            quote! {
                #body
                Bytes::from_bytes(result_bytes)
            }
        })
    }

    pub(crate) fn handle_cvt(
        &self,
        op: Op,
        vec_ty: &VecType,
        target_scalar: ScalarType,
        target_scalar_bits: usize,
        precise: bool,
    ) -> TokenStream {
        use Precision::{Approx, Precise};
        use ScalarType::{Float, Int, Unsigned};

        // Conversion methods preserve the number of lanes, so their source and destination
        // scalars must have the same width. Widening and narrowing conversions are generated by
        // separate handlers.
        assert_eq!(
            vec_ty.scalar_bits, target_scalar_bits,
            "we currently only support converting between types of the same width"
        );

        // `Precise` float-to-integer conversions reproduce Rust's saturating `as` semantics,
        // including zero for NaN. `Approx` conversions may return the hardware-defined result for
        // NaN and out-of-range inputs. Precision does not affect integer-to-float conversions.
        let precision = if precise { Precise } else { Approx };

        // Keep every property that affects instruction selection in one key. The exhaustive match
        // below then makes additions to the backend or type matrix fail loudly until handled.
        let conversion = (
            *self,
            vec_ty.scalar,
            target_scalar,
            vec_ty.scalar_bits,
            vec_ty.n_bits(),
            precision,
        );

        // For a two-lane signed approximate conversion, scalar casts outperform SIMD formulations.
        // CVTTSD2SI cast is not required to saturate, so it is cheaper than `as` casts too.
        //
        // CVTTSD2SI is available starting with SSE2, so use it for every pre-AVX-512 x86 level.
        // The SIMD implementation below is faster for u64, for precise semantics,
        // and for vectors larger than 2 elements.
        //
        // CVTTSD2SI with a 64-bit destination only exists in 64-bit mode.
        // 32-bit x86 is not an optimization target in 2026, so route it through scalar fallback.
        if matches!(
            conversion,
            (
                Self::Sse2 | Self::Sse4_2 | Self::Avx2,
                Float,
                Int,
                64,
                128,
                Approx,
            )
        ) {
            let unpack_high = simple_intrinsic("unpackhi", vec_ty);
            let specialized = self.kernel_method(op, vec_ty, |token| {
                quote! {
                    let a = a.into();
                    let low = _mm_cvttsd_si64(a);
                    let high = _mm_cvttsd_si64(#unpack_high(a, a));
                    _mm_set_epi64x(high, low).simd_into(#token)
                }
            });
            let fallback = fallback_method(op, vec_ty);
            return quote! {
                #[cfg(target_arch = "x86_64")]
                #specialized
                #[cfg(target_arch = "x86")]
                #fallback
            };
        }

        // Deal with whole-method scalar fallbacks before constructing an intrinsic-backed kernel.
        // Some conversions have no native SIMD versions, or are slower than scalar fallbacks.
        if matches!(
            conversion,
            (Self::Sse2, _, _, 64, 128, _)
                | (Self::Sse4_2, Float, Int | Unsigned, 64, 128, _)
                | (Self::Sse2, Unsigned, _, 32, 128, _)
        ) {
            // These conversions have no hardware support, or their native implementation is
            // slower than the scalar fallback.
            return fallback_method(op, vec_ty);
        }

        self.kernel_method(op, vec_ty, |token| match conversion {
            (Self::Avx512, Unsigned, Float, 32, bits @ (128 | 256), _) => {
                // AVX-512 unsigned integer -> float for narrow vectors.
                // We cannot emit the intrinsics for the conversion instructions
                // because the required intrinsics are mysteriously absent from stdarch:
                // https://github.com/rust-lang/rust/issues/158196
                // Fortunately LLVM optimizes this sequence into the single instruction we're after.
                // TODO: switch to intrinsics once they're added, stabilized, and our MSRV is high enough.
                let zext = format_ident!("_mm512_zextsi{bits}_si512");
                let convert = intrinsic_ident("cvtepu32", "ps", 512);
                let cast = format_ident!("_mm512_castps512_ps{bits}");
                quote! {
                    #cast(#convert(#zext(a.into()))).simd_into(#token)
                }
            }
            (
                Self::Avx512,
                source @ (Int | Unsigned),
                Float,
                scalar_bits @ (32 | 64),
                128 | 256 | 512,
                _,
            ) => {
                // native AVX-512 conversions with available intrinsics
                let target_ty = vec_ty.cast(target_scalar);
                let convert = simple_intrinsic(
                    &format!("cvtep{}{scalar_bits}", source.prefix()),
                    &target_ty,
                );
                quote! {
                    #convert(a.into()).simd_into(#token)
                }
            }
            (
                Self::Avx512,
                Float,
                Int,
                scalar_bits @ (32 | 64),
                128 | 256 | 512,
                Precise,
            ) => {
                // The truncating signed conversion already returns iN::MIN for negative overflow.
                // Mask positive overflow to iN::MAX, then replace NaN with zero to complete Rust's
                // float-to-integer cast semantics.
                let target_ty = vec_ty.cast(target_scalar);
                let float_suffix = op_suffix(Float, scalar_bits, true);
                let int_suffix = op_suffix(Int, scalar_bits, true);
                let masked_convert = intrinsic_ident(
                    &format!("mask_cvtt{float_suffix}"),
                    int_suffix,
                    vec_ty.n_bits(),
                );
                let cmp = intrinsic_ident(
                    "cmp",
                    &format!("{float_suffix}_mask"),
                    vec_ty.n_bits(),
                );
                let blend = avx512_mask_blend_intrinsic(&target_ty);
                let set1_float = set1_intrinsic(vec_ty);
                let set1_int = set1_intrinsic(&target_ty);
                let set0_int =
                    intrinsic_ident("setzero", coarse_type(&target_ty), target_ty.n_bits());
                // `2^(N - 1)` is exactly representable in both f32 and f64, and is the first
                // positive value outside the corresponding signed integer range.
                // Lanes at or above this threshold retain the merge value `iN::MAX`.
                // Negative overflow can use the truncating instruction's signed indefinite result, `iN::MIN`;
                // NaN is replaced with zero below.
                let upper_bound = match scalar_bits {
                    32 => quote! { 2147483648.0 }, // 2^31
                    64 => quote! { 9223372036854775808.0 }, // 2^63
                    _ => unreachable!(),
                };
                let int_max = match scalar_bits {
                    32 => quote! { i32::MAX },
                    64 => quote! { i64::MAX },
                    _ => unreachable!(),
                };
                let lt = avx512_float_compare_predicate("simd_lt");
                let ord = avx512_float_compare_predicate("ord");
                quote! {
                    let a = a.into();
                    let in_range = #cmp::<#lt>(a, #set1_float(#upper_bound));
                    let mut converted = #masked_convert(#set1_int(#int_max), in_range, a);
                    let is_not_nan = #cmp::<#ord>(a, a);
                    converted = #blend(is_not_nan, #set0_int(), converted);
                    converted.simd_into(#token)
                }
            }
            (
                Self::Avx512,
                Float,
                Int,
                scalar_bits @ (32 | 64),
                128 | 256 | 512,
                Approx,
            ) => {
                let target_ty = vec_ty.cast(target_scalar);
                let float_suffix = op_suffix(Float, scalar_bits, true);
                let convert = simple_intrinsic(&format!("cvtt{float_suffix}"), &target_ty);
                quote! {
                    #convert(a.into()).simd_into(#token)
                }
            }
            (
                Self::Avx512,
                Float,
                Unsigned,
                scalar_bits @ (32 | 64),
                128 | 256 | 512,
                Precise,
            ) => {
                // AVX-512's unsigned indefinite result is already uN::MAX, so positive overflow
                // needs no correction. Masking the conversion with an ordered positive comparison
                // makes every negative, zero, and NaN lane zero as required by Rust casts.
                let float_suffix = op_suffix(Float, scalar_bits, true);
                let int_suffix = op_suffix(Unsigned, scalar_bits, true);
                let cmp = intrinsic_ident(
                    "cmp",
                    &format!("{float_suffix}_mask"),
                    vec_ty.n_bits(),
                );
                let convert = intrinsic_ident(
                    &format!("maskz_cvtt{float_suffix}"),
                    int_suffix,
                    vec_ty.n_bits(),
                );
                let set0_float = intrinsic_ident("setzero", coarse_type(vec_ty), vec_ty.n_bits());
                let lt = avx512_float_compare_predicate("simd_lt");
                quote! {
                    let a = a.into();
                    let positive = #cmp::<#lt>(#set0_float(), a);
                    #convert(positive, a).simd_into(#token)
                }
            }
            (
                Self::Avx512,
                Float,
                Unsigned,
                scalar_bits @ (32 | 64),
                128 | 256 | 512,
                Approx,
            ) => {
                let target_ty = vec_ty.cast(target_scalar);
                let float_suffix = op_suffix(Float, scalar_bits, true);
                let convert = simple_intrinsic(&format!("cvtt{float_suffix}"), &target_ty);
                quote! {
                    #convert(a.into()).simd_into(#token)
                }
            }
            (Self::Sse4_2, source @ (Int | Unsigned), Float, 64, 128, _)
            | (Self::Avx2, source @ (Int | Unsigned), Float, 64, 128 | 256, _) => {
                // Before AVX-512 there's no packed 64-bit integer -> f64 instruction.
                // Split each integer into 32-bit halves, embed those halves in the fraction fields
                // of exact powers of two, then remove the biases. This is LLVM's u64 expansion,
                // extended to signed values by biasing the high half around i32::MIN.
                //
                // The subtraction is exact; the final addition performs the one rounding required
                // by the integer -> f64 conversion.
                // https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/lib/CodeGen/SelectionDAG/TargetLowering.cpp#L8670-L8726
                let target_ty = vec_ty.cast(target_scalar);
                let bits = vec_ty.n_bits();
                let set1_int = set1_intrinsic(vec_ty);
                let set1_float = set1_intrinsic(&target_ty);
                let srli = intrinsic_ident("srli", "epi64", bits);
                let xor = intrinsic_ident("xor", coarse_type(vec_ty), bits);
                let cast_to_float = cast_ident(Int, Float, 64, 64, bits);
                let sub = simple_intrinsic("sub", &target_ty);
                let add = simple_intrinsic("add", &target_ty);
                let (blend, blend_mask) = match bits {
                    128 => (intrinsic_ident("blend", "epi16", bits), quote! { 0xcc }),
                    256 => (intrinsic_ident("blend", "epi32", bits), quote! { 0xaa }),
                    _ => unreachable!(),
                };
                let (high_bias_bits, combined_bias_bits) = match source {
                    Unsigned => (0x4530_0000_0000_0000_i64, 0x4530_0000_0010_0000_u64),
                    Int => (0x4530_0000_8000_0000_i64, 0x4530_0000_8010_0000_u64),
                    _ => unreachable!(),
                };

                quote! {
                    let a = a.into();
                    let low = #blend::<#blend_mask>(a, #set1_int(0x4330_0000_0000_0000));
                    let high = #srli::<32>(a);
                    let high = #xor(high, #set1_int(#high_bias_bits));
                    let high = #sub(
                        #cast_to_float(high),
                        #set1_float(f64::from_bits(#combined_bias_bits)),
                    );
                    #add(#cast_to_float(low), high).simd_into(#token)
                }
            }
            (
                Self::Avx2,
                Float,
                target @ (Int | Unsigned),
                64,
                128 | 256,
                precision,
            ) => {
                // Recover the integer magnitude directly from the binary64 exponent and
                // significand. AVX2 variable shifts produce zero for counts above 63, so doing
                // both shift directions and ORing them avoids a per-lane branch or blend:
                //
                // magnitude = (significand >> (1075 - exponent))
                //           | (significand << (exponent - 1075))
                //
                // Subnormals, values below one, infinities, and NaNs naturally become zero.
                // This adapts LLVM's/compiler-rt's scalar significand-and-exponent expansion to
                // AVX2's packed variable shifts.
                // https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/lib/CodeGen/SelectionDAG/TargetLowering.cpp#L8497-L8565
                let target_ty = vec_ty.cast(target);
                let bits = vec_ty.n_bits();
                let set1_int = set1_intrinsic(&target_ty);
                let set1_float = set1_intrinsic(vec_ty);
                let setzero = intrinsic_ident("setzero", coarse_type(&target_ty), bits);
                let and = intrinsic_ident("and", coarse_type(&target_ty), bits);
                let or = intrinsic_ident("or", coarse_type(&target_ty), bits);
                let xor = intrinsic_ident("xor", coarse_type(&target_ty), bits);
                let sub = intrinsic_ident("sub", "epi64", bits);
                let srli = intrinsic_ident("srli", "epi64", bits);
                let srlv = intrinsic_ident("srlv", "epi64", bits);
                let sllv = intrinsic_ident("sllv", "epi64", bits);
                let cmpgt = intrinsic_ident("cmpgt", "epi64", bits);
                let blend = intrinsic_ident("blendv", "epi8", bits);
                let cast_to_int = cast_ident(Float, target, 64, 64, bits);
                let cast_to_float = cast_ident(target, Float, 64, 64, bits);
                let cmpge = float_compare_method("simd_ge", vec_ty);

                match (target, precision) {
                    (Unsigned, precision) => {
                        let finish = match precision {
                            Approx => quote! { converted },
                            Precise => quote! {
                                // Keeping the sign bit in `exponent` makes all negative lanes zero.
                                // NaN is also already zero; only positive overflow needs correction.
                                let overflow = #cast_to_int(#cmpge(
                                    a,
                                    #set1_float(18_446_744_073_709_551_616.0),
                                ));
                                #or(converted, overflow)
                            },
                        };

                        quote! {
                            let a = a.into();
                            let bits = #cast_to_int(a);
                            // Deliberately retain the sign bit. For a negative lane it makes both
                            // variable-shift counts exceed 63, producing zero.
                            let exponent = #srli::<52>(bits);
                            let significand = #or(
                                #and(bits, #set1_int(0x000f_ffff_ffff_ffff)),
                                #set1_int(0x0010_0000_0000_0000),
                            );
                            let shift_bias = #set1_int(1075);
                            let right_count = #sub(shift_bias, exponent);
                            let left_count = #sub(exponent, shift_bias);
                            let converted = #or(
                                #srlv(significand, right_count),
                                #sllv(significand, left_count),
                            );
                            #finish.simd_into(#token)
                        }
                    }
                    (Int, precision) => {
                        let finish = match precision {
                            Approx => quote! { converted },
                            Precise => quote! {
                                // At |a| >= 2^63, choose MIN or MAX from the original sign. The
                                // ordered comparison is false for NaN, whose magnitude is already 0.
                                let overflow = #cast_to_int(#cmpge(
                                    #cast_to_float(absolute),
                                    #set1_float(9_223_372_036_854_775_808.0),
                                ));
                                let bound = #xor(#set1_int(i64::MAX), sign);
                                #blend(converted, bound, overflow)
                            },
                        };

                        quote! {
                            let a = a.into();
                            let bits = #cast_to_int(a);
                            let absolute = #and(bits, #set1_int(i64::MAX));
                            let exponent = #srli::<52>(absolute);
                            let significand = #or(
                                #and(bits, #set1_int(0x000f_ffff_ffff_ffff)),
                                #set1_int(0x0010_0000_0000_0000),
                            );
                            let shift_bias = #set1_int(1075);
                            let right_count = #sub(shift_bias, exponent);
                            let left_count = #sub(exponent, shift_bias);
                            let magnitude = #or(
                                #srlv(significand, right_count),
                                #sllv(significand, left_count),
                            );
                            let sign = #cmpgt(#setzero(), bits);
                            let converted = #sub(#xor(magnitude, sign), sign);
                            #finish.simd_into(#token)
                        }
                    }
                    _ => unreachable!(),
                }
            }
            (
                Self::Sse2 | Self::Sse4_2,
                Float,
                target @ (Int | Unsigned),
                32,
                128,
                precision,
            )
            | (
                Self::Avx2,
                Float,
                target @ (Int | Unsigned),
                32,
                128 | 256,
                precision,
            ) => {
                // SSE and AVX2 only provide packed f32 -> i32 conversion.
                // Build unsigned and precise semantics around that signed primitive.
                let target_ty = vec_ty.cast(target);
                let max = simple_intrinsic("max", vec_ty);
                let set0 = intrinsic_ident("setzero", coarse_type(vec_ty), vec_ty.n_bits());
                let cmplt = float_compare_method("simd_lt", vec_ty);
                let cmple = float_compare_method("simd_le", vec_ty);
                let cmpord = float_compare_method("ord", vec_ty);
                let set1_float = set1_intrinsic(vec_ty);
                let movemask = simple_intrinsic("movemask", vec_ty);
                let all_ones = match (vec_ty.n_bits(), vec_ty.scalar_bits) {
                    (128, 32) => quote! { 0b1111 },
                    (256, 32) => quote! { 0b11111111 },
                    _ => unimplemented!(),
                };
                let convert = simple_sign_unaware_intrinsic("cvttps", &target_ty);
                let cast_to_int = cast_ident(
                    vec_ty.scalar,
                    target_scalar,
                    vec_ty.scalar_bits,
                    vec_ty.scalar_bits,
                    vec_ty.n_bits(),
                );
                let and = intrinsic_ident("and", coarse_type(&target_ty), vec_ty.n_bits());
                let or = intrinsic_ident("or", coarse_type(&target_ty), vec_ty.n_bits());
                let xor = intrinsic_ident("xor", coarse_type(&target_ty), vec_ty.n_bits());
                let andnot = simple_intrinsic("andnot", vec_ty);
                let add_int = simple_sign_unaware_intrinsic("add", &target_ty);
                let sub_float = simple_intrinsic("sub", vec_ty);

                match (target, precision) {
                    (Int, Approx) => {
                        quote! {
                            #convert(a.into()).simd_into(#token)
                        }
                    }
                    (Unsigned, Approx) => {
                        quote! {
                            let mut converted = #convert(a.into());

                            // In the common case where everything is in range of an i32, we don't need to do anything else.
                            let in_range = #cmplt(a.into(), #set1_float(2147483648.0));
                            let all_in_range = #movemask(in_range) == #all_ones;

                            if !all_in_range {
                                // Add any excess (beyond the maximum value)
                                let excess = #sub_float(a.into(), #set1_float(2147483648.0));
                                let excess_converted = #convert(#andnot(in_range, excess));
                                converted = #add_int(converted, excess_converted);
                            }

                            converted.simd_into(#token)
                        }
                    }
                    (Int, Precise) => {
                        quote! {
                            let a = a.into();
                            let converted = #convert(a);
                            // The truncating instruction returns i32::MIN for every invalid lane.
                            // Flipping its bits for positive overflow turns that sentinel into
                            // i32::MAX. Negative overflow already has the desired value.
                            let positive_overflow = #cast_to_int(#cmple(
                                #set1_float(2147483648.0),
                                a,
                            ));
                            let converted = #xor(converted, positive_overflow);
                            // The ordered mask is false only for NaN, which Rust converts to zero.
                            let is_not_nan = #cast_to_int(#cmpord(a, a));
                            #and(converted, is_not_nan).simd_into(#token)
                        }
                    }
                    (Unsigned, Precise) => {
                        quote! {
                            // Clamp out-of-range values (and NaN) to 0. Intel's `_mm_max_ps` always takes the second
                            // operand if the first is NaN.
                            let a = #max(a.into(), #set0());
                            let mut converted = #convert(a);

                            // In the common case where everything is in range of an i32, we don't need to do anything else.
                            let in_range = #cmplt(a, #set1_float(2147483648.0));
                            let all_in_range = #movemask(in_range) == #all_ones;

                            if !all_in_range {
                                let exceeds_unsigned_range = #cast_to_int(#cmplt(#set1_float(4294967040.0), a));
                                // Add any excess (beyond the maximum value)
                                let excess = #sub_float(a, #set1_float(2147483648.0));
                                let excess_converted = #convert(#andnot(in_range, excess));

                                converted = #add_int(converted, excess_converted);
                                // The comparison mask is all ones for overflow, so OR saturates
                                // those lanes to u32::MAX and preserves every other lane.
                                converted = #or(converted, exceeds_unsigned_range);
                            }

                            converted.simd_into(#token)
                        }
                    }
                    _ => unreachable!(),
                }
            }
            (Self::Sse2 | Self::Sse4_2, Int, Float, 32, 128, _)
            | (Self::Avx2, Int, Float, 32, 128 | 256, _) => {
                let target_ty = vec_ty.cast(target_scalar);
                let intrinsic = simple_intrinsic("cvtepi32", &target_ty);
                quote! {
                    #intrinsic(a.into()).simd_into(#token)
                }
            }
            (Self::Sse4_2, Unsigned, Float, 32, 128, _)
            | (Self::Avx2, Unsigned, Float, 32, 128 | 256, _) => {
                let target_ty = vec_ty.cast(target_scalar);
                let set1_int = set1_intrinsic(vec_ty);
                let set1_float = set1_intrinsic(&target_ty);
                let add_float = simple_intrinsic("add", &target_ty);
                let sub_float = simple_intrinsic("sub", &target_ty);
                let blend = intrinsic_ident("blend", "epi16", vec_ty.n_bits());
                let srli = intrinsic_ident("srli", "epi32", vec_ty.n_bits());
                let cast_to_float = cast_ident(
                    vec_ty.scalar,
                    target_scalar,
                    vec_ty.scalar_bits,
                    vec_ty.scalar_bits,
                    vec_ty.n_bits(),
                );

                // Magical mystery algorithm taken from LLVM:
                // https://github.com/llvm/llvm-project/blob/6f8e87b9d097c5ef631f24d2eb2f34eb31b54d3b/llvm/lib/Target/X86/X86ISelLowering.cpp
                // (The file is too big for GitHub to show a preview, so no line numbers.)
                quote! {
                    let a = a.into();
                    let lo = #blend::<0xAA>(a, #set1_int(0x4B000000));
                    let hi = #blend::<0xAA>(#srli::<16>(a), #set1_int(0x53000000));

                    let fhi = #sub_float(#cast_to_float(hi), #set1_float(f32::from_bits(0x53000080)));
                    let result = #add_float(#cast_to_float(lo), fhi);

                    result.simd_into(#token)
                }
            }
            _ => unreachable!(),
        })
    }

    pub(crate) fn handle_mask_reduce(
        &self,
        method_op: Op,
        vec_ty: &VecType,
        quantifier: Quantifier,
        condition: bool,
    ) -> TokenStream {
        assert_eq!(
            vec_ty.scalar,
            ScalarType::Mask,
            "mask reduce ops only operate on masks"
        );

        if *self == Self::Avx512 {
            let lane_mask = avx512_mask_lane_bits(vec_ty);
            let bits = avx512_mask_bits_expr(quote! { a });
            let expr = match (quantifier, condition) {
                (Quantifier::Any, true) => quote! { bits != 0 },
                (Quantifier::Any, false) => quote! { bits != #lane_mask },
                (Quantifier::All, true) => quote! { bits == #lane_mask },
                (Quantifier::All, false) => quote! { bits == 0 },
            };
            let method_sig = method_op.simd_trait_method_sig(vec_ty);
            return quote! {
            #method_sig {
                let bits = #bits & #lane_mask;
                #expr
                }
            };
        }

        let (movemask, all_ones) = match vec_ty.scalar_bits {
            32 | 64 => {
                let float_ty = vec_ty.cast(ScalarType::Float);
                let movemask = simple_intrinsic("movemask", &float_ty);
                let cast = cast_ident(
                    ScalarType::Mask,
                    ScalarType::Float,
                    vec_ty.scalar_bits,
                    vec_ty.scalar_bits,
                    vec_ty.n_bits(),
                );
                let movemask = quote! { #movemask(#cast(a.into())) };
                let all_ones = match vec_ty.len {
                    2 => quote! { 0b11 },
                    4 => quote! { 0b1111 },
                    8 => quote! { 0b11111111 },
                    _ => unimplemented!(),
                };

                (movemask, all_ones)
            }
            8 | 16 => {
                let bits_ty = vec_ty.reinterpret(ScalarType::Int, 8);
                let movemask = simple_intrinsic("movemask", &bits_ty);
                let movemask = quote! { #movemask(a.into()) };
                let all_ones = match vec_ty.n_bits() {
                    128 => quote! { 0xffff },
                    256 => quote! { 0xffffffff },
                    _ => unimplemented!(),
                };

                (movemask, all_ones)
            }
            _ => unreachable!(),
        };

        let op = match (quantifier, condition) {
            (Quantifier::Any, true) => quote! { != 0 },
            (Quantifier::Any, false) => quote! { != #all_ones },
            (Quantifier::All, true) => quote! { == #all_ones },
            (Quantifier::All, false) => quote! { == 0 },
        };

        self.kernel_method(method_op, vec_ty, |_| quote! { #movemask as u32 #op })
    }

    pub(crate) fn handle_unary_to_mask(
        &self,
        op: Op,
        method_sig: TokenStream,
        vec_ty: &VecType,
    ) -> TokenStream {
        if *self == Self::Avx512 {
            // FPCLASS combines the selected categories into a compact lane mask.
            // Include both quiet and signaling NaNs, and both signs of zero/infinity.
            let classification = match op.method {
                "is_nan" => Some((0x81_i32, false)),
                "is_infinite" => Some((0x18_i32, false)),
                "is_finite" => Some((0x99_i32, true)),
                "is_subnormal" => Some((0x81_i32, false)),
                "is_normal" => Some((0xBF_i32, true)),
                _ => None,
            };
            if let Some((predicate, invert)) = classification {
                let suffix = op_suffix(vec_ty.scalar, vec_ty.scalar_bits, false);
                let intrinsic =
                    intrinsic_ident("fpclass", &format!("{suffix}_mask"), vec_ty.n_bits());
                return self.kernel_method(op, vec_ty, |token| {
                    let input = if op.method == "is_subnormal" {
                        // Direct FPCLASS subnormal detection depends on MXCSR.DAZ.
                        // In "flush subnormals to zero" mode this will always report false.
                        // So we have a custom implementation, so that input subnormals
                        // still could be detected and e.g. warned about even with DAZ/FTZ.
                        //
                        // Flip the exponent bits: subnormals become NaNs,
                        // zeros become infinities, and all other inputs become non-NaNs.
                        // Testing for either NaN kind is then independent of DAZ/FTZ.
                        let xor = simple_intrinsic("xor", vec_ty);
                        let set1 = set1_intrinsic(vec_ty);
                        let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                        quote! { #xor(a.into(), #set1(#scalar::INFINITY)) }
                    } else {
                        quote! { a.into() }
                    };
                    let result = avx512_mask_register_value_with_simd(
                        &vec_ty.mask_ty(),
                        quote! { #intrinsic::<#predicate>(#input) },
                        quote! { #token },
                    );
                    if invert {
                        // Mask NOT also clears unused bits in 2- and 4-lane masks.
                        quote! { !(#result) }
                    } else {
                        result
                    }
                });
            }
        }

        match op.method {
            "is_nan" | "is_infinite" | "is_finite" | "is_subnormal" | "is_normal"
            | "is_sign_positive" | "is_sign_negative" => {
                generic_classify(method_sig, op.method, vec_ty)
            }
            _ => {
                unimplemented!()
            }
        }
    }

    pub(crate) fn handle_load_interleaved(
        &self,
        op: Op,
        vec_ty: &VecType,
        block_size: u16,
        block_count: u16,
    ) -> TokenStream {
        assert_eq!(
            block_size, 128,
            "only 128-bit blocks are currently supported"
        );
        assert_eq!(block_count, 4, "only count of 4 is currently supported");
        if *self == Self::Avx512 {
            return self.handle_avx512_load_interleaved(op, vec_ty, block_size, block_count);
        }
        if *self == Self::Sse2 && matches!(vec_ty.scalar_bits, 8 | 16) {
            return fallback_method(op, vec_ty);
        }
        match vec_ty.scalar_bits {
            64 | 32 | 16 | 8 => {
                let avx2_64 = *self == Self::Avx2 && vec_ty.scalar_bits == 64;
                let block_len = if avx2_64 {
                    4
                } else {
                    block_size as usize / vec_ty.scalar_bits
                };
                let block_ty = VecType::new(vec_ty.scalar, vec_ty.scalar_bits, block_len);
                let scalar_ty = block_ty.scalar.rust(block_ty.scalar_bits);
                let native_ty = self.arch_ty(&block_ty);
                let native_block_ty = self.arch_ty(vec_ty);
                let vec_32 = block_ty.reinterpret(block_ty.scalar, 32);
                let unpacklo_32 = simple_sign_unaware_intrinsic("unpacklo", &vec_32);
                let unpackhi_32 = simple_sign_unaware_intrinsic("unpackhi", &vec_32);
                let vec_64 = block_ty.reinterpret(block_ty.scalar, 64);
                let unpacklo_64 = simple_sign_unaware_intrinsic("unpacklo", &vec_64);
                let unpackhi_64 = simple_sign_unaware_intrinsic("unpackhi", &vec_64);
                let permute_128 = intrinsic_ident(
                    match vec_ty.scalar {
                        ScalarType::Float => "permute2f128",
                        _ => "permute2x128",
                    },
                    coarse_type(&block_ty),
                    256,
                );

                if avx2_64 {
                    return self.kernel_method(op, vec_ty, |token| {
                        quote! {
                            let (chunks, []) = src.as_chunks::<4>() else {
                                unreachable!()
                            };
                            let v0: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; 4], #native_ty>(&chunks[0]);
                            let v1: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; 4], #native_ty>(&chunks[1]);

                            let lo = #unpacklo_64(v0, v1); // [0,4,2,6]
                            let hi = #unpackhi_64(v0, v1); // [1,5,3,7]
                            let out0 = #permute_128::<0x20>(lo, hi); // [0,4,1,5]
                            let out1 = #permute_128::<0x31>(lo, hi); // [2,6,3,7]
                            let outputs: [#native_block_ty; 4] =
                                crate::transmute::checked_transmute_copy(&[out0, out1]);

                            [
                                outputs[0].simd_into(#token),
                                outputs[1].simd_into(#token),
                                outputs[2].simd_into(#token),
                                outputs[3].simd_into(#token),
                            ]
                        }
                    });
                }

                let init_shuffle = match vec_ty.scalar_bits {
                    16 => Some(quote! {
                        let mask = _mm_setr_epi8(
                            0, 1, 8, 9,
                            2, 3, 10, 11,
                            4, 5, 12, 13,
                            6, 7, 14, 15,
                        );
                        let v0 = _mm_shuffle_epi8(v0, mask);
                        let v1 = _mm_shuffle_epi8(v1, mask);
                        let v2 = _mm_shuffle_epi8(v2, mask);
                        let v3 = _mm_shuffle_epi8(v3, mask);
                    }),
                    8 => Some(quote! {
                        let mask = _mm_setr_epi8(
                            0, 4, 8, 12,
                            1, 5, 9, 13,
                            2, 6, 10, 14,
                            3, 7, 11, 15,
                        );
                        let v0 = _mm_shuffle_epi8(v0, mask);
                        let v1 = _mm_shuffle_epi8(v1, mask);
                        let v2 = _mm_shuffle_epi8(v2, mask);
                        let v3 = _mm_shuffle_epi8(v3, mask);
                    }),
                    _ => None,
                };

                let initial_unpack = if vec_ty.scalar_bits == 64 {
                    None
                } else {
                    Some(quote! {
                        let tmp0 = #unpacklo_32(v0, v1); // [0,4,1,5]
                        let tmp1 = #unpackhi_32(v0, v1); // [2,6,3,7]
                        let tmp2 = #unpacklo_32(v2, v3); // [8,12,9,13]
                        let tmp3 = #unpackhi_32(v2, v3); // [10,14,11,15]
                    })
                };

                let final_unpack = match (vec_ty.scalar, vec_ty.scalar_bits) {
                    (_, 64) => quote! {
                        let out0 = #unpacklo_64(v0, v2); // [0,4]
                        let out1 = #unpackhi_64(v0, v2); // [1,5]
                        let out2 = #unpacklo_64(v1, v3); // [2,6]
                        let out3 = #unpackhi_64(v1, v3); // [3,7]
                    },
                    (ScalarType::Float, 32) => {
                        // The second stage needs a 64-bit unpack so each pair of f32 lanes
                        // moves together. x86 exposes that as the f64 `pd` intrinsic, whose
                        // register type differs from f32 `ps`, so cast around the unpack.
                        let cast_32 = cast_ident(
                            ScalarType::Float,
                            ScalarType::Float,
                            64,
                            32,
                            block_ty.n_bits(),
                        );
                        let cast_64 = cast_ident(
                            ScalarType::Float,
                            ScalarType::Float,
                            32,
                            64,
                            block_ty.n_bits(),
                        );

                        quote! {
                            let out0 = #cast_32(#unpacklo_64(#cast_64(tmp0), #cast_64(tmp2))); // [0,4,8,12]
                            let out1 = #cast_32(#unpackhi_64(#cast_64(tmp0), #cast_64(tmp2))); // [1,5,9,13]
                            let out2 = #cast_32(#unpacklo_64(#cast_64(tmp1), #cast_64(tmp3))); // [2,6,10,14]
                            let out3 = #cast_32(#unpackhi_64(#cast_64(tmp1), #cast_64(tmp3))); // [3,7,11,15]
                        }
                    }
                    _ => quote! {
                        let out0 = #unpacklo_64(tmp0, tmp2); // [0,4,8,12]
                        let out1 = #unpackhi_64(tmp0, tmp2); // [1,5,9,13]
                        let out2 = #unpacklo_64(tmp1, tmp3); // [2,6,10,14]
                        let out3 = #unpackhi_64(tmp1, tmp3); // [3,7,11,15]
                    },
                };

                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let (chunks, []) = src.as_chunks::<#block_len>() else {
                            unreachable!()
                        };
                        let v0: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; #block_len], #native_ty>(
                            &chunks[0],
                        );
                        let v1: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; #block_len], #native_ty>(
                            &chunks[1],
                        );
                        let v2: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; #block_len], #native_ty>(
                            &chunks[2],
                        );
                        let v3: #native_ty = crate::transmute::checked_transmute_copy::<[#scalar_ty; #block_len], #native_ty>(
                            &chunks[3],
                        );

                        #init_shuffle

                        #initial_unpack
                        #final_unpack

                        [
                            out0.simd_into(#token),
                            out1.simd_into(#token),
                            out2.simd_into(#token),
                            out3.simd_into(#token),
                        ]
                    }
                })
            }
            _ => unimplemented!(),
        }
    }

    pub(crate) fn handle_avx512_load_interleaved(
        &self,
        op: Op,
        vec_ty: &VecType,
        block_size: u16,
        block_count: u16,
    ) -> TokenStream {
        assert_eq!(
            block_size, 128,
            "only 128-bit blocks are currently supported"
        );
        assert_eq!(block_count, 4, "only count of 4 is currently supported");
        assert_eq!(
            vec_ty.n_bits(),
            128,
            "AVX-512 interleaved loads return 128-bit vectors"
        );
        let total_ty = VecType::new(
            vec_ty.scalar,
            vec_ty.scalar_bits,
            vec_ty.len * block_count as usize,
        );
        let scalar_ty = vec_ty.scalar.rust(vec_ty.scalar_bits);
        let native_ty = self.arch_ty(&total_ty);
        let native_block_ty = self.arch_ty(vec_ty);
        let len = total_ty.len;
        let permute = avx512_permutexvar_intrinsic(&total_ty);
        let indices = avx512_index_vector(
            &total_ty,
            interleaved_load_indices(total_ty.len, block_count as usize),
        );

        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let lanes: #native_ty =
                    crate::transmute::checked_transmute_copy::<[#scalar_ty; #len], #native_ty>(
                        src,
                    );
                let lanes = #permute(#indices, lanes);
                let outputs: [#native_block_ty; 4] =
                    crate::transmute::checked_transmute_copy(&lanes);
                [
                    outputs[0].simd_into(#token),
                    outputs[1].simd_into(#token),
                    outputs[2].simd_into(#token),
                    outputs[3].simd_into(#token),
                ]
            }
        })
    }

    pub(crate) fn handle_store_interleaved(
        &self,
        op: Op,
        vec_ty: &VecType,
        block_size: u16,
        block_count: u16,
    ) -> TokenStream {
        assert_eq!(
            block_size, 128,
            "only 128-bit blocks are currently supported"
        );
        assert_eq!(block_count, 4, "only count of 4 is currently supported");
        if *self == Self::Avx512 {
            return self.handle_avx512_store_interleaved(op, vec_ty, block_size, block_count);
        }
        if *self == Self::Sse2 && matches!(vec_ty.scalar_bits, 8 | 16) {
            return fallback_method(op, vec_ty);
        }
        match vec_ty.scalar_bits {
            64 | 32 | 16 | 8 => {
                let avx2_64 = *self == Self::Avx2 && vec_ty.scalar_bits == 64;
                let block_len = if avx2_64 {
                    4
                } else {
                    block_size as usize / vec_ty.scalar_bits
                };
                let block_ty = VecType::new(vec_ty.scalar, vec_ty.scalar_bits, block_len);
                let scalar_ty = block_ty.scalar.rust(block_ty.scalar_bits);
                let native_ty = self.arch_ty(&block_ty);
                let native_block_ty = self.arch_ty(vec_ty);
                let vec_32 = block_ty.reinterpret(block_ty.scalar, 32);
                let unpacklo_32 = simple_sign_unaware_intrinsic("unpacklo", &vec_32);
                let unpackhi_32 = simple_sign_unaware_intrinsic("unpackhi", &vec_32);
                let vec_64 = block_ty.reinterpret(block_ty.scalar, 64);
                let unpacklo_64 = simple_sign_unaware_intrinsic("unpacklo", &vec_64);
                let unpackhi_64 = simple_sign_unaware_intrinsic("unpackhi", &vec_64);
                let permute_128 = intrinsic_ident(
                    match vec_ty.scalar {
                        ScalarType::Float => "permute2f128",
                        _ => "permute2x128",
                    },
                    coarse_type(&block_ty),
                    256,
                );

                // For 64-bit values, AVX2 permits a more efficient implementation.
                // It is special-cased here as a full early return because plumbing it
                // through the rest of the logic in this function complicates it significantly.
                if avx2_64 {
                    return self.kernel_method(op, vec_ty, |token| {
                        quote! {
                            let _ = #token;
                            let inputs: [#native_block_ty; 4] = [
                                vectors[0].into(),
                                vectors[1].into(),
                                vectors[2].into(),
                                vectors[3].into(),
                            ];
                            let wide_inputs: [#native_ty; 2] =
                                crate::transmute::checked_transmute_copy(&inputs);
                            let v0 = wide_inputs[0];
                            let v1 = wide_inputs[1];

                            let lo = #permute_128::<0x20>(v0, v1); // [0,1,4,5]
                            let hi = #permute_128::<0x31>(v0, v1); // [2,3,6,7]
                            let out0 = #unpacklo_64(lo, hi); // [0,2,4,6]
                            let out1 = #unpackhi_64(lo, hi); // [1,3,5,7]

                            let (chunks, []) = dest.as_chunks_mut::<4>() else {
                                unreachable!()
                            };

                            crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; 4]>(out0, &mut chunks[0]);
                            crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; 4]>(out1, &mut chunks[1]);
                        }
                    });
                }

                let post_shuffle = match vec_ty.scalar_bits {
                    16 => Some(quote! {
                        let mask = _mm_setr_epi8(
                            0, 1, 4, 5,
                            8, 9, 12, 13,
                            2, 3, 6, 7,
                            10, 11, 14, 15,
                        );
                        let out0 = _mm_shuffle_epi8(out0, mask);
                        let out1 = _mm_shuffle_epi8(out1, mask);
                        let out2 = _mm_shuffle_epi8(out2, mask);
                        let out3 = _mm_shuffle_epi8(out3, mask);
                    }),
                    8 => Some(quote! {
                        let mask = _mm_setr_epi8(
                            0, 4, 8, 12,
                            1, 5, 9, 13,
                            2, 6, 10, 14,
                            3, 7, 11, 15,
                        );
                        let out0 = _mm_shuffle_epi8(out0, mask);
                        let out1 = _mm_shuffle_epi8(out1, mask);
                        let out2 = _mm_shuffle_epi8(out2, mask);
                        let out3 = _mm_shuffle_epi8(out3, mask);
                    }),
                    _ => None,
                };

                let initial_unpack = if vec_ty.scalar_bits == 64 {
                    None
                } else {
                    Some(quote! {
                        let tmp0 = #unpacklo_32(v0, v1); // [0,4,1,5]
                        let tmp1 = #unpackhi_32(v0, v1); // [2,6,3,7]
                        let tmp2 = #unpacklo_32(v2, v3); // [8,12,9,13]
                        let tmp3 = #unpackhi_32(v2, v3); // [10,14,11,15]
                    })
                };

                let final_unpack = match (vec_ty.scalar, vec_ty.scalar_bits) {
                    (_, 64) => quote! {
                        let out0 = #unpacklo_64(v0, v1); // [0,1]
                        let out1 = #unpacklo_64(v2, v3); // [2,3]
                        let out2 = #unpackhi_64(v0, v1); // [4,5]
                        let out3 = #unpackhi_64(v2, v3); // [6,7]
                    },
                    (ScalarType::Float, 32) => {
                        // The second stage needs a 64-bit unpack so each pair of f32 lanes
                        // moves together. x86 exposes that as the f64 `pd` intrinsic, whose
                        // register type differs from f32 `ps`, so cast around the unpack.
                        let cast_32 = cast_ident(
                            ScalarType::Float,
                            ScalarType::Float,
                            64,
                            32,
                            block_ty.n_bits(),
                        );
                        let cast_64 = cast_ident(
                            ScalarType::Float,
                            ScalarType::Float,
                            32,
                            64,
                            block_ty.n_bits(),
                        );

                        quote! {
                            let out0 = #cast_32(#unpacklo_64(#cast_64(tmp0), #cast_64(tmp2))); // [0,4,8,12]
                            let out1 = #cast_32(#unpackhi_64(#cast_64(tmp0), #cast_64(tmp2))); // [1,5,9,13]
                            let out2 = #cast_32(#unpacklo_64(#cast_64(tmp1), #cast_64(tmp3))); // [2,6,10,14]
                            let out3 = #cast_32(#unpackhi_64(#cast_64(tmp1), #cast_64(tmp3))); // [3,7,11,15]
                        }
                    }
                    _ => quote! {
                        let out0 = #unpacklo_64(tmp0, tmp2); // [0,4,8,12]
                        let out1 = #unpackhi_64(tmp0, tmp2); // [1,5,9,13]
                        let out2 = #unpacklo_64(tmp1, tmp3); // [2,6,10,14]
                        let out3 = #unpackhi_64(tmp1, tmp3); // [3,7,11,15]
                    },
                };

                self.kernel_method(op, vec_ty, |token| {
                    quote! {
                        let _ = #token;
                        let v0: #native_ty = vectors[0].into();
                        let v1: #native_ty = vectors[1].into();
                        let v2: #native_ty = vectors[2].into();
                        let v3: #native_ty = vectors[3].into();

                        #initial_unpack
                        #final_unpack

                        #post_shuffle

                        let (chunks, []) = dest.as_chunks_mut::<#block_len>() else {
                            unreachable!()
                        };

                        crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; #block_len]>(out0, &mut chunks[0]);
                        crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; #block_len]>(out1, &mut chunks[1]);
                        crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; #block_len]>(out2, &mut chunks[2]);
                        crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; #block_len]>(out3, &mut chunks[3]);
                    }
                })
            }
            _ => unimplemented!(),
        }
    }

    pub(crate) fn handle_avx512_store_interleaved(
        &self,
        op: Op,
        vec_ty: &VecType,
        block_size: u16,
        block_count: u16,
    ) -> TokenStream {
        assert_eq!(
            block_size, 128,
            "only 128-bit blocks are currently supported"
        );
        assert_eq!(block_count, 4, "only count of 4 is currently supported");
        assert_eq!(
            vec_ty.n_bits(),
            128,
            "AVX-512 interleaved stores accept 128-bit vectors"
        );
        let total_ty = VecType::new(
            vec_ty.scalar,
            vec_ty.scalar_bits,
            vec_ty.len * block_count as usize,
        );
        let scalar_ty = vec_ty.scalar.rust(vec_ty.scalar_bits);
        let native_ty = self.arch_ty(&total_ty);
        let native_block_ty = self.arch_ty(vec_ty);
        let len = total_ty.len;
        let permute = avx512_permutexvar_intrinsic(&total_ty);
        let indices = avx512_index_vector(
            &total_ty,
            interleaved_store_indices(total_ty.len, block_count as usize),
        );

        self.kernel_method(op, vec_ty, |token| {
            quote! {
                let _ = #token;
                let inputs: [#native_block_ty; 4] = [
                    vectors[0].into(),
                    vectors[1].into(),
                    vectors[2].into(),
                    vectors[3].into(),
                ];
                let lanes: #native_ty = crate::transmute::checked_transmute_copy(&inputs);
                let lanes = #permute(#indices, lanes);
                crate::transmute::checked_transmute_store::<#native_ty, [#scalar_ty; #len]>(
                    lanes,
                    dest,
                );
            }
        })
    }

    /// Generates versions of the "alignr" intrinsics that take the shift amount as a regular argument instead of a
    /// const generic argument, to make them easier to use in higher-level operations. These are low-level helpers that
    /// inherit the semantics of the underlying `alignr` intrinsics, so the argument order is backwards from ARM's
    /// `vext` and our `slide` operation, and the 256-bit AVX2 version still operates *within* 128-bit lanes.
    fn dyn_alignr_helpers(&self) -> TokenStream {
        let mut fns = vec![];
        let token_ty = self.token();

        let vec_widths: &[usize] = match self {
            Self::Sse2 | Self::Sse4_2 => &[128],
            Self::Avx2 => &[128, 256],
            Self::Avx512 => &[128, 256, 512],
        };

        for vec_ty in vec_widths
            .iter()
            .map(|n| VecType::new(ScalarType::Int, 8, *n / 8))
        {
            let arch_ty = self.arch_ty(&vec_ty);

            let helper_name = format_ident!("dyn_alignr_{}", vec_ty.n_bits());
            let shifts = (0_usize..16).map(|shift| {
                let shift_i32 = i32::try_from(shift).unwrap();
                if *self == Self::Sse2 {
                    let inverse_shift_i32 = i32::try_from(16 - shift).unwrap();
                    quote! {
                        #shift => {
                            let lo = _mm_srli_si128::<#shift_i32>(b);
                            let hi = _mm_slli_si128::<#inverse_shift_i32>(a);
                            _mm_or_si128(lo, hi)
                        }
                    }
                } else {
                    let alignr_intrinsic = simple_sign_unaware_intrinsic("alignr", &vec_ty);
                    quote! { #shift => #alignr_intrinsic::<#shift_i32>(a, b) }
                }
            });

            fns.push(quote! {
                crate::kernel!(
                    /// This is a version of the `alignr` intrinsic that takes a non-const shift argument. The shift is still
                    /// expected to be constant in practice, so the match statement will be optimized out. This exists because
                    /// Rust doesn't currently let you do math on const generics.
                    #[inline(always)]
                    fn #helper_name(token: #token_ty, a: #arch_ty, b: #arch_ty, shift: usize) -> #arch_ty {
                        match shift {
                            #(#shifts,)*
                            _ => unreachable!()
                        }
                    }
                );
            });
        }

        quote! { #( #fns )* }
    }

    fn sse_slide_helpers(token_ty: Ident) -> TokenStream {
        let mut fns = vec![];

        for num_blocks in [2_usize, 4_usize] {
            let helper_name = format_ident!("cross_block_alignr_128x{}", num_blocks);
            let blocks_idx = 0..num_blocks;

            // Unroll the construction of the blocks. I tried using `array::from_fn`, but the compiler thought the
            // closure was too big and didn't inline it.
            fns.push(quote! {
                crate::kernel!(
                    /// Concatenates `b` and `a` (each N blocks) and extracts N blocks starting at byte offset `shift_bytes`.
                    /// Extracts from [b : a] (b in low bytes, a in high bytes), matching `alignr` semantics.
                    #[inline(always)]
                    fn #helper_name(token: #token_ty, a: [__m128i; #num_blocks], b: [__m128i; #num_blocks], shift_bytes: usize) -> [__m128i; #num_blocks] {
                        [#({
                            let [lo, hi] = crate::support::cross_block_slide_blocks_at(&b, &a, #blocks_idx, shift_bytes);
                            dyn_alignr_128(token, hi, lo, shift_bytes % 16)
                        }),*]
                    }
                );
            });
        }

        quote! {
            #(#fns)*
        }
    }

    fn avx2_slide_helpers() -> TokenStream {
        quote! {
            crate::kernel!(
                /// Computes one output __m256i for `cross_block_alignr_*` operations.
                ///
                /// Given an array of registers, each containing two 128-bit blocks, extracts two adjacent blocks (`lo_idx` and
                /// `hi_idx` = `lo_idx + 1`) and performs `alignr` with `intra_shift`.
                #[inline(always)]
                fn cross_block_alignr_one(token: Avx2, regs: &[__m256i], block_idx: usize, shift_bytes: usize) -> __m256i {
                    let lo_idx = block_idx + (shift_bytes / 16);
                    let intra_shift = shift_bytes % 16;
                    let lo_blocks = if lo_idx & 1 == 0 {
                        regs[lo_idx / 2]
                    } else {
                        _mm256_permute2x128_si256::<0x21>(regs[lo_idx / 2], regs[(lo_idx / 2) + 1])
                    };

                    // For hi_blocks, we need blocks (`lo_idx + 1`) and (`lo_idx + 2`)
                    let hi_idx = lo_idx + 1;
                    let hi_blocks = if hi_idx & 1 == 0 {
                        regs[hi_idx / 2]
                    } else {
                        _mm256_permute2x128_si256::<0x21>(regs[hi_idx / 2], regs[(hi_idx / 2) + 1])
                    };

                    dyn_alignr_256(token, hi_blocks, lo_blocks, intra_shift)
                }
            );

            crate::kernel!(
                /// Concatenates `b` and `a` (each 2 x __m256i = 4 blocks) and extracts 4 blocks starting at byte offset
                /// `shift_bytes`. Extracts from [b : a] (b in low bytes, a in high bytes), matching alignr semantics.
                #[inline(always)]
                fn cross_block_alignr_256x2(token: Avx2, a: [__m256i; 2], b: [__m256i; 2], shift_bytes: usize) -> [__m256i; 2] {
                    // Concatenation is [b : a], so b blocks come first
                    let regs = [b[0], b[1], a[0], a[1]];

                    [
                        cross_block_alignr_one(token, &regs, 0, shift_bytes),
                        cross_block_alignr_one(token, &regs, 2, shift_bytes),
                    ]
                }
            );

            crate::kernel!(
                /// Concatenates `b` and `a` (each 1 x __m256i = 2 blocks) and extracts 2 blocks starting at byte offset
                /// `shift_bytes`. Extracts from [b : a] (b in low bytes, a in high bytes), matching alignr semantics.
                #[inline(always)]
                fn cross_block_alignr_256x1(token: Avx2, a: __m256i, b: __m256i, shift_bytes: usize) -> __m256i {
                    // Concatenation is [b : a], so b comes first
                    let regs = [b, a];

                    cross_block_alignr_one(token, &regs, 0, shift_bytes)
                }
            );
        }
    }

    /// SSE2 doesn't have native instructions for floating-point rounding operations, so we provide
    /// a bit-exact vectorized implementation based on `trunc`.
    ///
    /// ## How it works
    ///
    /// For f32x4, the main trick is that `_mm_cvtepi32_ps(_mm_cvttps_epi32(x))` is almost the same
    /// as `trunc(x)`. There are only 2 differences:
    ///
    /// 2. Signed zero. `_mm_cvtepi32_ps(_mm_cvttps_epi32(x))` never output signed zeros, which
    ///    `trunc(x)` preserves. This is fixed by truncating `x.abs()` and copying the original sign back.
    /// 1. Range. The output of `_mm_cvtepi32_ps(_mm_cvttps_epi32(x))` is unspecified for inputs
    ///    that are NaN or outside the range of i32.
    ///    This is solved by creating a mask for inputs that are NaN or outside the range of i32
    ///    and returning the original input for those cases.
    ///
    /// The same also works for f64x2, with analogous intrinsic.
    ///
    /// Lastly, `floor` and `ceil` are implemented by adjusting the truncated value. We use the
    /// fact that `floor(x) = if trunc(x) > x { trunc(x) - 1 } else { trunc(x) }`. Similar for `ceil`.
    fn see2_rounding_fallback(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(vec_ty.scalar, ScalarType::Float);
        assert_eq!(vec_ty.n_bits(), 128);

        // This is 2^31 for f32 and 2^63 for f64
        let threshold = match vec_ty.scalar_bits {
            32 => quote! { 2147483648.0_f32 },
            64 => quote! { 9223372036854775808.0_f64 },
            _ => panic!("Unsupported float bit width"),
        };

        let compute_res = match op.method {
            "trunc" => quote! { trunc },
            "floor" => quote! { trunc.simd_gt(a).select(trunc - 1.0, trunc) },
            "ceil" => quote! { trunc.simd_lt(a).select(trunc + 1.0, trunc) },
            _ => panic!("Unsupported method"),
        };

        let float_ident = vec_ty.rust();
        let int_ident = vec_ty.cast(ScalarType::Int).rust();
        let method_sig = op.simd_trait_method_sig(vec_ty);

        quote! {
            #method_sig {
                // Clear sign bit
                let abs = a.abs();

                // Determine which values to return unchanged
                let return_res = abs.simd_lt(#threshold);

                // Truncate using the native SSE2 fN <-> iN conversions
                let abs_trunc: #float_ident<Sse2> = #int_ident::truncate_from(abs).to_float();
                let trunc = abs_trunc.copysign(a);

                let res = #compute_res;

                return_res.select(res, a)
            }
        }
    }

    /// SSE2 doesn't have have a native round-to-nearest-even instruction and the sclarized
    /// fallback easily takes 300+ cycles per vector. This fallback emulates `fN::round_ties_even`.
    ///
    /// ## How it works
    ///
    /// The main trick is the old "add a large bias and subtract it" method. This almost works but
    /// has two issues that keep it from being bit-exact:
    ///
    /// 1. Signed zero. `(-0.0 + bias) - bias == +0.0` which is incorrect. This is solved by adding
    ///    the bias to the absolute value and restoring the original sign at the end.
    /// 2. Large integers. Certain large integers are incorrectly "rounded" due to limited
    ///    precision. E.g. let `x = bias + 1.0`, then `(x + bias) - bias == bias` even though x is
    ///    an integer and `x > bias`. This is fixed by returning all values smaller than the bias as is.
    fn see2_round_ties_even_fallback(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        assert_eq!(vec_ty.scalar, ScalarType::Float);
        assert_eq!(vec_ty.n_bits(), 128);

        // This is 2^23 for f32 and 2^52 for f64
        let bias = match vec_ty.scalar_bits {
            32 => quote! { 8388608.0_f32 },
            64 => quote! { 4503599627370496.0_f64 },
            _ => panic!("Unsupported float bit width"),
        };

        let float_ident = vec_ty.rust();
        let method_sig = op.simd_trait_method_sig(vec_ty);

        quote! {
            #method_sig {
                let abs = a.abs();
                let bias = #float_ident::splat(a.simd, #bias);
                let mask = abs.simd_lt(bias);
                let res = ((abs + bias) - bias).copysign(a);
                mask.select(res, a)
            }
        }
    }
}
