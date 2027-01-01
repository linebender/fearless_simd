// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::{format_ident, quote};

use crate::arch::wasm::{arch_prefix, v128_intrinsic};
use crate::generic::{
    CompactOptions, byte_compact_op, compact_128_op, composed_compact_op,
    concat_swizzle_dyn_precise_body, count_zeros_method, fallback_method, generic_block_combine,
    generic_block_split, generic_clamp_int, generic_classify, generic_mask_from_vector,
    generic_mask_set, generic_mask_to_vector, generic_op_name, generic_round,
    generic_saturating_abs_neg, generic_to_degrees_radians, integer_lane_mask_rotate,
    integer_lane_mask_splat_arg, recursive_swizzle_dyn_precise_body, reverse_method,
    reverse_vector_mask_method,
};
use crate::level::Level;
use crate::ops::{
    NarrowingMode, Op, Quantifier, SaturatingOp, SlideGranularity, relaxed_narrow_method,
};
use crate::{
    arch::wasm::{self, simple_intrinsic},
    ops::OpSig,
    types::{ScalarType, VecType},
};

#[derive(Clone, Copy)]
pub(crate) struct WasmSimd128;

fn mask_from_bitmask(method_sig: TokenStream, vec_ty: &VecType) -> TokenStream {
    assert_eq!(
        vec_ty.scalar,
        ScalarType::Mask,
        "mask bitmask conversion only operates on masks"
    );
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "WASM SIMD mask bitmask lowering only handles one native vector"
    );

    let expr = match vec_ty.scalar_bits {
        8 => quote! {
            let lo = i8x16_splat(bits as i8);
            let hi = i8x16_splat((bits >> 8) as i8);
            let bytes =
                u8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16>(lo, hi);
            let powers = u8x16(1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128);
            let selected = v128_and(bytes, powers);
            i8x16_ne(selected, i8x16_splat(0)).simd_into(self)
        },
        16 => quote! {
            let bitset = i16x8_splat(bits as i16);
            let powers = u16x8(1, 2, 4, 8, 16, 32, 64, 128);
            let selected = v128_and(bitset, powers);
            i16x8_ne(selected, i16x8_splat(0)).simd_into(self)
        },
        32 => quote! {
            let bitset = i32x4_splat(bits as i32);
            let powers = u32x4(1, 2, 4, 8);
            let selected = v128_and(bitset, powers);
            i32x4_ne(selected, i32x4_splat(0)).simd_into(self)
        },
        64 => quote! {
            let bitset = i64x2_splat(bits.cast_signed());
            let powers = u64x2(1, 2);
            let selected = v128_and(bitset, powers);
            i64x2_ne(selected, i64x2_splat(0)).simd_into(self)
        },
        _ => unreachable!("WASM only supports mask lane widths of 8, 16, 32, and 64 bits"),
    };

    quote! {
        #method_sig {
            #expr
        }
    }
}

fn mask_to_bitmask(method_sig: TokenStream, vec_ty: &VecType) -> TokenStream {
    assert_eq!(
        vec_ty.scalar,
        ScalarType::Mask,
        "mask bitmask conversion only operates on masks"
    );
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "WASM SIMD mask bitmask lowering only handles one native vector"
    );

    let intrinsic = format_ident!("i{}x{}_bitmask", vec_ty.scalar_bits, vec_ty.len);

    quote! {
        #method_sig {
            #intrinsic(a.into()) as u64
        }
    }
}

fn count_ones_method(op: Op, vec_ty: &VecType) -> TokenStream {
    let method_sig = op.simd_trait_method_sig(vec_ty);
    let expr = match vec_ty.scalar_bits {
        8 => quote! { i8x16_popcnt(a.into()) },
        16 => quote! {
            u16x8_extadd_pairwise_u8x16(i8x16_popcnt(a.into()))
        },
        32 => quote! {
            u32x4_extadd_pairwise_u16x8(
                u16x8_extadd_pairwise_u8x16(i8x16_popcnt(a.into()))
            )
        },
        64 => quote! {
            {
                let counts = u32x4_extadd_pairwise_u16x8(
                    u16x8_extadd_pairwise_u8x16(i8x16_popcnt(a.into()))
                );
                let even = u32x4_shuffle::<0, 2, 0, 2>(counts, counts);
                let odd = u32x4_shuffle::<1, 3, 1, 3>(counts, counts);
                i64x2_add(
                    u64x2_extend_low_u32x4(even),
                    u64x2_extend_low_u32x4(odd),
                )
            }
        },
        _ => unreachable!(),
    };
    quote! {
        #method_sig {
            #expr.simd_into(self)
        }
    }
}

fn reduce_min_max(method_sig: TokenStream, vec_ty: &VecType, lane_op: &str) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "wide reductions must use the generic 128-bit-grained implementation"
    );

    let combine = generic_op_name(lane_op, vec_ty);
    let shuffle = match (vec_ty.scalar, vec_ty.scalar_bits) {
        (ScalarType::Float, 32) => quote! { i32x4_shuffle },
        (ScalarType::Float, 64) => quote! { i64x2_shuffle },
        (ScalarType::Int | ScalarType::Unsigned, _) => {
            let shuffle = simple_intrinsic("shuffle", vec_ty);
            quote! { #shuffle }
        }
        _ => unreachable!("min/max reductions only operate on numeric vectors"),
    };
    let extract = simple_intrinsic("extract_lane", vec_ty);

    let mut stages = Vec::new();
    let mut offset = vec_ty.len / 2;
    while offset > 0 {
        let indices =
            (0..vec_ty.len).map(|index| Literal::usize_unsuffixed((index + offset) % vec_ty.len));
        stages.push(quote! {
            let shuffled = #shuffle::<#(#indices),*>(reduced.into(), reduced.into())
                .simd_into(self);
            let reduced = self.#combine(reduced, shuffled);
        });
        offset /= 2;
    }

    quote! {
        #method_sig {
            let reduced = a;
            #(#stages)*
            #extract::<0>(reduced.into())
        }
    }
}

fn reduce_sum(method_sig: TokenStream, vec_ty: &VecType) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "wide reductions must use the generic 128-bit-grained implementation"
    );

    let body = match (vec_ty.scalar, vec_ty.scalar_bits) {
        (ScalarType::Float, 32) => quote! {
            let a: v128 = a.into();
            let adjacent = f32x4_add(a, i32x4_shuffle::<1, 0, 3, 2>(a, a));
            let result = f32x4_add(
                adjacent,
                i32x4_shuffle::<2, 3, 2, 3>(adjacent, adjacent),
            );
            f32x4_extract_lane::<0>(result)
        },
        (ScalarType::Float, 64) => quote! {
            let a: v128 = a.into();
            let result = f64x2_add(a, i64x2_shuffle::<1, 1>(a, a));
            f64x2_extract_lane::<0>(result)
        },
        (ScalarType::Int | ScalarType::Unsigned, _) => {
            let add = simple_intrinsic("add", vec_ty);
            let shuffle = simple_intrinsic("shuffle", vec_ty);
            let extract = simple_intrinsic("extract_lane", vec_ty);
            let mut stages = Vec::new();
            let mut offset = vec_ty.len / 2;
            while offset > 0 {
                let indices = (0..vec_ty.len)
                    .map(|index| Literal::usize_unsuffixed((index + offset) % vec_ty.len));
                stages.push(quote! {
                    let sum = #add(sum, #shuffle::<#(#indices),*>(sum, sum));
                });
                offset /= 2;
            }
            quote! {
                let sum: v128 = a.into();
                #(#stages)*
                #extract::<0>(sum)
            }
        }
        _ => unreachable!("reduce_sum only operates on numeric vectors"),
    };

    quote! {
        #method_sig {
            #body
        }
    }
}

fn reduce_product(method_sig: TokenStream, vec_ty: &VecType) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "wide reductions must use the generic 128-bit-grained implementation"
    );

    let body = match (vec_ty.scalar, vec_ty.scalar_bits) {
        (ScalarType::Float, 32) => quote! {
            let a: v128 = a.into();
            // Shifting each 64-bit half places lanes 1 and 3 in lanes 0 and 2,
            // respectively. Only those two products feed the result, preserving
            // the promised adjacent balanced tree exactly. The multiplications by
            // zero in the unused lanes have no observable status flags in WASM.
            let adjacent = f32x4_mul(a, u64x2_shr(a, 32));
            f32x4_extract_lane::<0>(adjacent) * f32x4_extract_lane::<2>(adjacent)
        },
        (ScalarType::Float, 64) => quote! {
            let a: v128 = a.into();
            f64x2_extract_lane::<0>(a) * f64x2_extract_lane::<1>(a)
        },
        (ScalarType::Int | ScalarType::Unsigned, 8) => {
            // WASM has no packed 8-bit multiply. Reinterpret each adjacent byte pair as
            // the 16-bit value `even + 256 * odd`, shift out `odd`, and multiply. The low
            // byte is `even * odd` modulo 2^8; pollution in the high byte cannot affect
            // the final low byte through subsequent multiplications.
            let widened_ty = VecType::new(vec_ty.scalar, 16, 8);
            let mul = simple_intrinsic("mul", &widened_ty);
            let extract = simple_intrinsic("extract_lane", &widened_ty);
            let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);

            quote! {
                let a: v128 = a.into();
                let product = #mul(a, u16x8_shr(a, 8));
                let product = #mul(product, u64x2_shr(product, 32));
                let product = #mul(product, u32x4_shr(product, 16));
                #extract::<0>(product)
                    .wrapping_mul(#extract::<4>(product)) as #scalar
            }
        }
        (ScalarType::Int | ScalarType::Unsigned, 16) => {
            let mul = simple_intrinsic("mul", vec_ty);
            let extract = simple_intrinsic("extract_lane", vec_ty);

            quote! {
                let a: v128 = a.into();
                let product = #mul(a, u64x2_shr(a, 32));
                let product = #mul(product, u32x4_shr(product, 16));
                #extract::<0>(product).wrapping_mul(#extract::<4>(product))
            }
        }
        (ScalarType::Int | ScalarType::Unsigned, 32) => {
            let mul = simple_intrinsic("mul", vec_ty);
            let extract = simple_intrinsic("extract_lane", vec_ty);

            quote! {
                let a: v128 = a.into();
                let product = #mul(a, u64x2_shr(a, 32));
                #extract::<0>(product).wrapping_mul(#extract::<2>(product))
            }
        }
        (ScalarType::Int | ScalarType::Unsigned, 64) => {
            let extract = simple_intrinsic("extract_lane", vec_ty);
            quote! {
                let a: v128 = a.into();
                #extract::<0>(a).wrapping_mul(#extract::<1>(a))
            }
        }
        _ => unreachable!("reduce_product only operates on numeric vectors"),
    };

    quote! {
        #method_sig {
            #body
        }
    }
}

fn saturating_add_sub_method(op: Op, vec_ty: &VecType, arithmetic: SaturatingOp) -> TokenStream {
    use SaturatingOp::{Add, Sub};

    assert_eq!(
        vec_ty.n_bits(),
        128,
        "WASM saturating add/sub lowering only handles one native vector"
    );
    assert!(
        matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned),
        "saturating add/sub is only defined for integers"
    );

    let method_sig = op.simd_trait_method_sig(vec_ty);
    if matches!(vec_ty.scalar_bits, 8 | 16) {
        let method = match arithmetic {
            Add => "saturating_add",
            Sub => "saturating_sub",
        };
        let expr = wasm::expr(method, vec_ty, &[quote! { a.into() }, quote! { b.into() }]);
        return quote! {
            #method_sig {
                #expr.simd_into(self)
            }
        };
    }

    let wrapping = simple_intrinsic(
        match arithmetic {
            Add => "add",
            Sub => "sub",
        },
        vec_ty,
    );
    let body = match (vec_ty.scalar, vec_ty.scalar_bits) {
        (ScalarType::Unsigned, 32) => {
            let clamped = match arithmetic {
                Add => {
                    // Clamp `a` to the greatest value that can be added to `b`.
                    // `!b` is `u32::MAX - b` lane-wise.
                    let min = simple_intrinsic("min", vec_ty);
                    quote! { #min(a, v128_not(b)) }
                }
                Sub => {
                    // Raising `a` to at least `b` makes an underflowing difference zero.
                    let max = simple_intrinsic("max", vec_ty);
                    quote! { #max(a, b) }
                }
            };
            quote! {
                #wrapping(#clamped, b)
            }
        }
        (ScalarType::Unsigned, 64) => {
            let signed_ty = vec_ty.cast(ScalarType::Int);
            let signed_gt = simple_intrinsic("gt", &signed_ty);
            let signed_splat = simple_intrinsic("splat", &signed_ty);
            let signed_scalar = signed_ty.scalar.rust(signed_ty.scalar_bits);
            match arithmetic {
                Add => quote! {
                    // WebAssembly has no unsigned i64x2 comparison. Flip the sign
                    // bit so signed ordering matches unsigned ordering, then detect
                    // carry by checking whether the sum is less than `a`.
                    let wrapped = #wrapping(a, b);
                    let sign_bit = #signed_splat(#signed_scalar::MIN);
                    let saturation_mask = #signed_gt(
                        v128_xor(a, sign_bit),
                        v128_xor(wrapped, sign_bit),
                    );
                    v128_or(wrapped, saturation_mask)
                },
                Sub => quote! {
                    // In sign-biased unsigned ordering, `b > a` identifies the lanes
                    // whose wrapping difference must be replaced with zero.
                    let wrapped = #wrapping(a, b);
                    let sign_bit = #signed_splat(#signed_scalar::MIN);
                    let saturation_mask = #signed_gt(
                        v128_xor(b, sign_bit),
                        v128_xor(a, sign_bit),
                    );
                    v128_andnot(wrapped, saturation_mask)
                },
            }
        }
        (ScalarType::Int, 32 | 64) => {
            let shr = simple_intrinsic("shr", vec_ty);
            let splat = simple_intrinsic("splat", vec_ty);
            let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
            let sign_shift = Literal::u32_unsuffixed((vec_ty.scalar_bits - 1).try_into().unwrap());
            let overflow_bits = match arithmetic {
                // `(a ^ wrapped) & (b ^ wrapped)` has its sign bit set exactly
                // when signed addition overflows.
                Add => quote! { v128_and(v128_xor(a, wrapped), v128_xor(b, wrapped)) },
                // `(a ^ b) & (a ^ wrapped)` has its sign bit set exactly when
                // signed subtraction overflows.
                Sub => quote! { v128_and(v128_xor(a, b), v128_xor(a, wrapped)) },
            };
            quote! {
                let wrapped = #wrapping(a, b);
                let overflow_mask = #shr(#overflow_bits, #sign_shift);
                // On overflow, the wrapped result has the opposite sign from the
                // saturation endpoint. This bound works for both add and subtract.
                let saturation = v128_xor(
                    #shr(wrapped, #sign_shift),
                    #splat(#scalar::MIN),
                );
                v128_bitselect(saturation, wrapped, overflow_mask)
            }
        }
        _ => unreachable!(),
    };

    quote! {
        #method_sig {
            let a: v128 = a.into();
            let b: v128 = b.into();
            #body.simd_into(self)
        }
    }
}

/// Convert element indices into byte indices for a WASM shuffle.
///
/// WebAssembly has packed multiply for every lane width, so all widths use the same
/// multiply-and-add conversion. The precise 64-bit clamp uses an unsigned-validity bitmask
/// because WebAssembly has no unsigned `i64x2` comparison.
fn wasm_shuffle_indices(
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
        let low_converted = wasm_shuffle_indices(
            &half_ty,
            &quote! { #low },
            precise,
            total_len,
            token,
            counter,
        );
        let high_converted = wasm_shuffle_indices(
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
                let len = Literal::u16_suffixed(u16::try_from(total_len).unwrap());
                quote! {
                    let indices = u16x8_min(indices, u16x8_splat(#len));
                }
            }
            4 => {
                let len = Literal::u32_suffixed(u32::try_from(total_len).unwrap());
                quote! {
                    let indices = u32x4_min(indices, u32x4_splat(#len));
                }
            }
            8 => {
                let invalid_mask = Literal::u64_suffixed(!((total_len - 1) as u64));
                let sentinel = Literal::u64_suffixed(total_len as u64);
                // WebAssembly SIMD has no 64-bit lane comparison, so i64x2_eq
                // scalarizes into per-lane extracts. Propagate whether any bit above
                // the lane index bits is set into the sign bit with arithmetic instead.
                quote! {
                    let outside = v128_and(indices, u64x2_splat(#invalid_mask));
                    let negated = i64x2_sub(u64x2_splat(0), outside);
                    let nonzero = v128_or(outside, negated);
                    let invalid = i64x2_shr(nonzero, 63);
                    let indices = v128_bitselect(u64x2_splat(#sentinel), indices, invalid);
                }
            }
            _ => unreachable!(),
        }
    } else {
        TokenStream::new()
    };

    let conversion = match width {
        2 => {
            let coefficient = Literal::u16_suffixed(0x0202);
            let offsets = Literal::u16_suffixed(0x0100);
            quote! {
                let converted = u16x8_add(
                    u16x8_mul(indices, u16x8_splat(#coefficient)),
                    u16x8_splat(#offsets),
                );
                let converted = #index_name {
                    val: #index_wrapper(converted),
                    simd: #token,
                };
                Bytes::to_bytes(converted)
            }
        }
        4 => {
            let coefficient = Literal::u32_suffixed(0x0404_0404);
            let offsets = Literal::u32_suffixed(0x0302_0100);
            quote! {
                let converted = u32x4_add(
                    u32x4_mul(indices, u32x4_splat(#coefficient)),
                    u32x4_splat(#offsets),
                );
                let converted = #index_name {
                    val: #index_wrapper(converted),
                    simd: #token,
                };
                Bytes::to_bytes(converted)
            }
        }
        8 => {
            let coefficient = Literal::i64_suffixed(0x0808_0808_0808_0808);
            let offsets = Literal::i64_suffixed(0x0706_0504_0302_0100);
            quote! {
                let converted = i64x2_add(
                    i64x2_mul(indices, i64x2_splat(#coefficient)),
                    i64x2_splat(#offsets),
                );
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

impl Level for WasmSimd128 {
    fn name(&self) -> &'static str {
        "WasmSimd128"
    }

    fn native_width(&self) -> usize {
        128
    }

    fn max_block_size(&self) -> usize {
        128
    }

    fn enabled_target_features(&self) -> Option<&'static str> {
        None
    }

    fn arch_ty(&self, _vec_ty: &VecType) -> TokenStream {
        quote! { v128 }
    }

    fn token_doc(&self) -> &'static str {
        r#"A token for WASM SIMD128, representing the "wasm128" level."#
    }

    fn make_module_prelude(&self) -> TokenStream {
        let float_ext = crate::mk_fallback::float_ext_prelude();
        quote! {
            use core::arch::wasm32::*;
            use core::ops::*;
            #float_ext
        }
    }

    fn make_module_footer(&self) -> TokenStream {
        mk_slide_helpers()
    }

    fn make_impl_body(&self) -> TokenStream {
        quote! {
            /// Create a SIMD token proving that the WebAssembly `simd128` feature is enabled.
            ///
            /// WebAssembly does not support runtime feature detection, so this function is only
            /// available when the library is compiled with `simd128` enabled.
            //
            // This cfg is redundant with the gate on the containing module.
            // Keep it here anyway to avoid relying on non-local invariants,
            // since the surrounding code might change in the future.
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            #[inline]
            pub const fn assume_supported() -> Self {
                Self { _private: () }
            }
        }
    }

    fn has_native_simd_ne(&self, _vec_ty: &VecType) -> bool {
        true
    }

    fn make_method(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let Op { sig, method, .. } = op;

        let method_sig = op.simd_trait_method_sig(vec_ty);
        match sig {
            OpSig::Splat => {
                let expr = wasm::expr(method, vec_ty, &[quote! { val }]);
                let normalize_mask = integer_lane_mask_splat_arg(vec_ty);
                quote! {
                    #method_sig {
                        #normalize_mask
                        #expr.simd_into(self)
                    }
                }
            }
            OpSig::Unary => {
                if method == "reverse" {
                    if vec_ty.scalar == ScalarType::Mask {
                        return reverse_vector_mask_method(op, vec_ty);
                    }
                    return reverse_method(op, vec_ty);
                }

                if method == "count_zeros" {
                    return count_zeros_method(op, vec_ty);
                }

                if method == "count_ones" {
                    return count_ones_method(op, vec_ty);
                }

                if method == "swap_bytes" {
                    if vec_ty.scalar_bits == 8 {
                        return quote! { #method_sig { a } };
                    }
                    let indexes_128 = match vec_ty.scalar_bits {
                        16 => quote! { 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 },
                        32 => quote! { 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12 },
                        64 => quote! { 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8 },
                        _ => unreachable!(),
                    };
                    return quote! {
                        #method_sig {
                            u8x16_shuffle::<#indexes_128>(a.into(), a.into()).simd_into(self)
                        }
                    };
                }

                if method == "reverse_bits" {
                    let vec_id = vec_ty.rust();
                    return quote! {
                        #method_sig {
                            let value = a.into();
                            let nibble_mask = u8x16_splat(0x0f);
                            let lookup_low =
                                u8x16(0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15);
                            // Precompute reversed nibbles in both output positions.
                            let lookup_high = u16x8_shl(lookup_low, 4);
                            let low = v128_and(value, nibble_mask);
                            // Clear bits shifted in from the neighboring byte so
                            // every swizzle index is in the range 0..16.
                            let high = v128_and(u16x8_shr(value, 4), nibble_mask);
                            let rev: #vec_id<_> = v128_or(
                                u8x16_swizzle(lookup_high, low),
                                u8x16_swizzle(lookup_low, high),
                            ).simd_into(self);
                            rev.swap_bytes()
                        }
                    };
                }

                if matches!(method, "saturating_neg" | "saturating_abs") {
                    // i64 has no native `max` operation
                    let has_native_max = matches!(vec_ty.scalar_bits, 8 | 16 | 32);
                    return generic_saturating_abs_neg(op, vec_ty, has_native_max);
                }

                if method == "round" {
                    return generic_round(method_sig, vec_ty);
                }

                if matches!(method, "to_degrees" | "to_radians") {
                    return generic_to_degrees_radians(method_sig, method, vec_ty);
                }

                let args = [quote! { a.into() }];
                let expr = if matches!(method, "fract") {
                    assert_eq!(
                        vec_ty.scalar,
                        ScalarType::Float,
                        "only float supports fract"
                    );

                    let trunc = generic_op_name("trunc", vec_ty);
                    let sub = generic_op_name("sub", vec_ty);
                    quote! {
                        self.#sub(a, self.#trunc(a))
                    }
                } else if matches!(method, "approximate_recip") {
                    assert_eq!(
                        vec_ty.scalar,
                        ScalarType::Float,
                        "only float supports approximate_recip"
                    );
                    quote! {
                        1.0 / a
                    }
                } else {
                    let expr = wasm::expr(method, vec_ty, &args);
                    quote! { #expr.simd_into(self) }
                };

                quote! {
                    #method_sig {
                        #expr
                    }
                }
            }
            OpSig::Reduce { lane_op } => {
                if lane_op == "add" {
                    reduce_sum(method_sig, vec_ty)
                } else if lane_op == "mul" {
                    reduce_product(method_sig, vec_ty)
                } else if vec_ty.scalar_bits == 64
                    && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned)
                {
                    fallback_method(op, vec_ty)
                } else {
                    reduce_min_max(method_sig, vec_ty, lane_op)
                }
            }
            OpSig::PairwiseWideningAdd { target_ty } => {
                let expr = if vec_ty.scalar_bits < 32 {
                    let intrinsic = format_ident!(
                        "{}_extadd_pairwise_{}",
                        target_ty.rust_name(),
                        vec_ty.rust_name(),
                    );
                    quote! { #intrinsic(a.into()) }
                } else if vec_ty.scalar == ScalarType::Unsigned {
                    quote! {
                        u64x2_add(
                            v128_and(a.into(), u64x2_splat(0xffff_ffff)),
                            u64x2_shr(a.into(), 32),
                        )
                    }
                } else {
                    quote! {
                        i64x2_add(
                            i64x2_shr(i64x2_shl(a.into(), 32), 32),
                            i64x2_shr(a.into(), 32),
                        )
                    }
                };
                quote! {
                    #method_sig {
                        #expr.simd_into(self)
                    }
                }
            }
            OpSig::PairwiseDotProduct { .. } => {
                if vec_ty.scalar == ScalarType::Int && vec_ty.scalar_bits == 16 {
                    quote! {
                        #method_sig {
                            i32x4_dot_i16x8(a.into(), b.into()).simd_into(self)
                        }
                    }
                } else {
                    crate::generic::pairwise_dot_product_method(op, vec_ty)
                }
            }
            OpSig::WideningBinary { .. } => crate::generic::widening_binary_method(op, vec_ty),
            OpSig::Widen { target_ty } => {
                if vec_ty.scalar == ScalarType::Float {
                    return quote! {
                        #method_sig {
                            let a = a.into();
                            (
                                f64x2_promote_low_f32x4(a).simd_into(self),
                                f64x2_promote_low_f32x4(i64x2_shuffle::<1, 1>(a, a))
                                    .simd_into(self),
                            )
                        }
                    };
                }

                let target = format!("i{}x{}", target_ty.scalar_bits, target_ty.len);
                let source = if vec_ty.scalar == ScalarType::Mask {
                    vec_ty.cast(ScalarType::Int).rust_name()
                } else {
                    vec_ty.rust_name()
                };
                let low = Ident::new(&format!("{target}_extend_low_{source}"), Span::call_site());
                let high = Ident::new(&format!("{target}_extend_high_{source}"), Span::call_site());
                quote! {
                    #method_sig {
                        (
                            #low(a.into()).simd_into(self),
                            #high(a.into()).simd_into(self),
                        )
                    }
                }
            }
            OpSig::Narrow { target_ty, mode } if vec_ty.scalar == ScalarType::Float => {
                if mode == NarrowingMode::Relaxed {
                    relaxed_narrow_method(op, vec_ty, target_ty, "narrow")
                } else if mode == NarrowingMode::Saturate {
                    let narrow = generic_op_name("narrow", vec_ty);
                    quote! {
                        #method_sig {
                            self.#narrow(a, b)
                        }
                    }
                } else {
                    quote! {
                        #method_sig {
                            let low = f32x4_demote_f64x2_zero(a.into());
                            let high = f32x4_demote_f64x2_zero(b.into());
                            i64x2_shuffle::<0, 2>(low, high).simd_into(self)
                        }
                    }
                }
            }
            OpSig::Narrow { target_ty, mode } if target_ty.scalar_bits <= 16 => {
                if mode == NarrowingMode::Relaxed {
                    let implementation = if vec_ty.scalar == ScalarType::Int {
                        "saturating_narrow"
                    } else {
                        "narrow"
                    };
                    return relaxed_narrow_method(op, vec_ty, target_ty, implementation);
                }

                // Signed saturation preserves both mask values, 0 and -1, directly.
                let saturating =
                    mode == NarrowingMode::Saturate || vec_ty.scalar == ScalarType::Mask;
                let target = if vec_ty.scalar == ScalarType::Mask {
                    target_ty.cast(ScalarType::Int).rust_name()
                } else if saturating {
                    target_ty.rust_name()
                } else {
                    format!("u{}x{}", target_ty.scalar_bits, target_ty.len)
                };
                let source = format!("i{}x{}", vec_ty.scalar_bits, vec_ty.len);
                let narrow = Ident::new(&format!("{target}_narrow_{source}"), Span::call_site());
                if saturating && vec_ty.scalar == ScalarType::Unsigned {
                    // The unsigned WASM narrowing instructions clamp to an unsigned
                    // destination, but still interpret their source lanes as signed.
                    // Clamp first so every source lane is representable as a positive
                    // signed value before narrowing.
                    let min = simple_intrinsic("min", vec_ty);
                    let splat = simple_intrinsic("splat", vec_ty);
                    let max_value = Literal::u64_unsuffixed((1_u64 << target_ty.scalar_bits) - 1);
                    quote! {
                        #method_sig {
                            let max = #splat(#max_value);
                            #narrow(
                                #min(a.into(), max),
                                #min(b.into(), max),
                            ).simd_into(self)
                        }
                    }
                } else if saturating {
                    quote! {
                        #method_sig {
                            #narrow(a.into(), b.into()).simd_into(self)
                        }
                    }
                } else {
                    let mask = simple_intrinsic("splat", vec_ty);
                    let mask_value = Literal::u64_unsuffixed((1_u64 << target_ty.scalar_bits) - 1);
                    quote! {
                        #method_sig {
                            let mask = #mask(#mask_value);
                            #narrow(
                                v128_and(a.into(), mask),
                                v128_and(b.into(), mask),
                            ).simd_into(self)
                        }
                    }
                }
            }
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Wrap,
            } => {
                assert_eq!(
                    target_ty.scalar_bits, 32,
                    "WASM truncating narrow only reaches this arm for 64-bit source lanes"
                );
                quote! {
                    #method_sig {
                        i8x16_shuffle::<0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27>(
                            a.into(),
                            b.into(),
                        ).simd_into(self)
                    }
                }
            }
            OpSig::Narrow {
                mode: NarrowingMode::Saturate,
                ..
            } => fallback_method(op, vec_ty),
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Relaxed,
            } => relaxed_narrow_method(op, vec_ty, target_ty, "narrow"),
            OpSig::Binary => {
                let saturating_op = match method {
                    "saturating_add" => Some(SaturatingOp::Add),
                    "saturating_sub" => Some(SaturatingOp::Sub),
                    _ => None,
                };
                if let Some(arithmetic) = saturating_op {
                    return saturating_add_sub_method(op, vec_ty, arithmetic);
                }

                if matches!(method, "shlv" | "shrv")
                    || (matches!(method, "min" | "max")
                        && vec_ty.scalar_bits == 64
                        && matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned))
                {
                    return fallback_method(op, vec_ty);
                }

                let args = [quote! { a.into() }, quote! { b.into() }];
                let expr = match method {
                    "mul" if vec_ty.scalar_bits == 8 && vec_ty.len == 16 => {
                        let (extmul_low, extmul_high) = match vec_ty.scalar {
                            ScalarType::Unsigned => (
                                quote! { u16x8_extmul_low_u8x16 },
                                quote! { u16x8_extmul_high_u8x16 },
                            ),
                            ScalarType::Int => (
                                quote! { i16x8_extmul_low_i8x16 },
                                quote! { i16x8_extmul_high_i8x16 },
                            ),
                            _ => unreachable!(),
                        };

                        quote! {
                            let low = #extmul_low(a.into(), b.into());
                            let high = #extmul_high(a.into(), b.into());
                            u8x16_shuffle::<0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30>(low, high).simd_into(self)
                        }
                    }
                    "max_precise" | "min_precise" => {
                        let intrinsic = simple_intrinsic(
                            if method == "max_precise" {
                                "pmax"
                            } else {
                                "pmin"
                            },
                            vec_ty,
                        );
                        let compare_ne = simple_intrinsic("ne", vec_ty);
                        quote! {
                            let intermediate = #intrinsic(b.into(), a.into());

                            // See the x86 min_precise/max_precise code in `arch::x86` for more info on how this
                            // works.
                            let b_is_nan = #compare_ne(b.into(), b.into());
                            v128_bitselect(a.into(), intermediate, b_is_nan).simd_into(self)
                        }
                    }
                    "max" | "min" if vec_ty.scalar == ScalarType::Float => {
                        let expr = wasm::expr(method, vec_ty, &args);
                        let relaxed_intrinsic = simple_intrinsic(
                            if method == "max" {
                                "relaxed_max"
                            } else {
                                "relaxed_min"
                            },
                            vec_ty,
                        );
                        let relaxed_expr = quote! { #relaxed_intrinsic ( #( #args ),* ) };

                        quote! {
                            #[cfg(target_feature = "relaxed-simd")]
                            { #relaxed_expr.simd_into(self) }

                            #[cfg(not(target_feature = "relaxed-simd"))]
                            { #expr.simd_into(self) }
                        }
                    }
                    "copysign" => {
                        let splat = simple_intrinsic("splat", vec_ty);
                        let sign_mask_literal = match vec_ty.scalar_bits {
                            32 => quote! { -0.0_f32 },
                            64 => quote! { -0.0_f64 },
                            _ => unimplemented!(),
                        };
                        quote! {
                            let sign_mask = #splat(#sign_mask_literal);
                            let sign_bits = v128_and(b.into(), sign_mask);
                            let magnitude = v128_andnot(a.into(), sign_mask);
                            v128_or(magnitude, sign_bits).simd_into(self)
                        }
                    }
                    _ => {
                        let expr = wasm::expr(method, vec_ty, &args);
                        quote! { #expr.simd_into(self) }
                    }
                };

                quote! {
                    #method_sig {
                        #expr
                    }
                }
            }
            OpSig::Ternary => {
                if method == "mul_add_precise" {
                    fallback_method(op, vec_ty)
                } else if method == "mul_sub_precise" {
                    let mul_add_precise = generic_op_name("mul_add_precise", vec_ty);
                    quote! {
                        #method_sig {
                            self.#mul_add_precise(a, b, -c)
                        }
                    }
                } else if matches!(method, "mul_add" | "mul_sub") {
                    let add_sub =
                        generic_op_name(if method == "mul_add" { "add" } else { "sub" }, vec_ty);
                    let mul = generic_op_name("mul", vec_ty);

                    let c = if method == "mul_sub" {
                        // WebAssembly just... forgot fused multiply-subtract? It seems the
                        // initial proposal
                        // (https://github.com/WebAssembly/relaxed-simd/issues/27) confused it
                        // with negate multiply-add, and nobody ever resolved the confusion.
                        let negate = simple_intrinsic("neg", vec_ty);
                        quote! { #negate(c.into()) }
                    } else {
                        quote! { c.into() }
                    };
                    let relaxed_madd = simple_intrinsic("relaxed_madd", vec_ty);

                    quote! {
                        #method_sig {
                            #[cfg(target_feature = "relaxed-simd")]
                            { #relaxed_madd(a.into(), b.into(), #c).simd_into(self) }

                            #[cfg(not(target_feature = "relaxed-simd"))]
                            { self.#add_sub(self.#mul(a, b), c) }
                        }
                    }
                } else if method == "clamp" {
                    if matches!(vec_ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
                        generic_clamp_int(method_sig)
                    } else {
                        // WASM's fmin/famx will return NaN if one of the operands is NaN.
                        // So a NaN value in `a` is naturally propagated through the clamp operation.
                        let max =
                            wasm::expr("max", vec_ty, &[quote! { a.into() }, quote! { b.into() }]);
                        let min = wasm::expr("min", vec_ty, &[max, quote! { c.into() }]);
                        quote! {
                            #method_sig {
                            debug_assert!(b.simd_le(c).all_true(), "clamp requires min <= max for all elements");
                                #min.simd_into(self)
                            }
                        }
                    }
                } else {
                    unimplemented!()
                }
            }
            OpSig::Compare => {
                if vec_ty.scalar == ScalarType::Unsigned
                    && vec_ty.scalar_bits == 64
                    && method != "simd_ne"
                {
                    return fallback_method(op, vec_ty);
                }

                // Inequality is independent of signedness; in particular, unsigned
                // 64-bit lanes can use i64x2_ne without falling back to scalar code.
                let compare_ty = if method == "simd_ne" && vec_ty.scalar != ScalarType::Float {
                    vec_ty.cast(ScalarType::Int)
                } else {
                    *vec_ty
                };
                let args = [quote! { a.into() }, quote! { b.into() }];
                let expr = wasm::expr(method, &compare_ty, &args);
                quote! {
                    #method_sig {
                        #expr.simd_into(self)
                    }
                }
            }
            OpSig::RotateElements { .. } => integer_lane_mask_rotate(op, vec_ty),
            OpSig::Select => {
                // Rust includes unsigned versions of the lane select intrinsics, but they're
                // just aliases for the signed ones
                let lane_ty = vec_ty.cast(ScalarType::Int);
                let lane_select = simple_intrinsic("relaxed_laneselect", &lane_ty);

                quote! {
                    #method_sig {
                        #[cfg(target_feature = "relaxed-simd")]
                        { #lane_select(b.into(), c.into(), a.into()).simd_into(self) }

                        #[cfg(not(target_feature = "relaxed-simd"))]
                        { v128_bitselect(b.into(), c.into(), a.into()).simd_into(self) }
                    }
                }
            }
            OpSig::Combine { combined_ty } => generic_block_combine(method_sig, &combined_ty, 128),
            OpSig::Split { half_ty } => generic_block_split(method_sig, &half_ty, 128),
            OpSig::Zip { select_low } => {
                let (indices, shuffle_fn) = match vec_ty.scalar_bits {
                    8 => {
                        let indices = if select_low {
                            quote! { 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23 }
                        } else {
                            quote! { 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31 }
                        };
                        (indices, quote! { u8x16_shuffle })
                    }
                    16 => {
                        let indices = if select_low {
                            quote! { 0, 8, 1, 9, 2, 10, 3, 11 }
                        } else {
                            quote! { 4, 12, 5, 13, 6, 14, 7, 15 }
                        };
                        (indices, quote! { u16x8_shuffle })
                    }
                    32 => {
                        let indices = if select_low {
                            quote! { 0, 4, 1, 5 }
                        } else {
                            quote! { 2, 6, 3, 7 }
                        };
                        (indices, quote! { u32x4_shuffle })
                    }
                    64 => {
                        let indices = if select_low {
                            quote! { 0, 2 }
                        } else {
                            quote! { 1, 3 }
                        };
                        (indices, quote! { u64x2_shuffle })
                    }
                    _ => panic!("unsupported scalar_bits for zip operation"),
                };

                quote! {
                    #method_sig {
                        #shuffle_fn::<#indices>(a.into(), b.into()).simd_into(self)
                    }
                }
            }
            OpSig::Unzip { select_even } => {
                let (indices, shuffle_fn) = match vec_ty.scalar_bits {
                    8 => {
                        let indices = if select_even {
                            quote! { 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 }
                        } else {
                            quote! { 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 }
                        };
                        (indices, quote! { u8x16_shuffle })
                    }
                    16 => {
                        let indices = if select_even {
                            quote! { 0, 2, 4, 6, 8, 10, 12, 14 }
                        } else {
                            quote! { 1, 3, 5, 7, 9, 11, 13, 15 }
                        };
                        (indices, quote! { u16x8_shuffle })
                    }
                    32 => {
                        let indices = if select_even {
                            quote! { 0, 2, 4, 6 }
                        } else {
                            quote! { 1, 3, 5, 7 }
                        };
                        (indices, quote! { u32x4_shuffle })
                    }
                    64 => {
                        let indices = if select_even {
                            quote! { 0, 2 }
                        } else {
                            quote! { 1, 3 }
                        };
                        (indices, quote! { u64x2_shuffle })
                    }
                    _ => panic!("unsupported scalar_bits for unzip operation"),
                };
                quote! {
                    #method_sig {
                        #shuffle_fn::<#indices>(a.into(), b.into()).simd_into(self)
                    }
                }
            }
            OpSig::Shift => {
                let prefix = vec_ty.scalar.prefix();
                let shift_name = format!("{prefix}{}x{}_{method}", vec_ty.scalar_bits, vec_ty.len);
                let shift_fn = Ident::new(&shift_name, Span::call_site());

                quote! {
                    #method_sig {
                        #shift_fn(a.into(), shift).simd_into(self)
                    }
                }
            }
            OpSig::Slide { granularity } => {
                use SlideGranularity::*;

                let block_wrapper = vec_ty.aligned_wrapper();
                let combined_bytes = vec_ty.reinterpret(ScalarType::Unsigned, 8).rust();
                let scalar_bytes = vec_ty.scalar_bits / 8;
                let num_items = vec_ty.len;

                let slide_op = match (granularity, vec_ty.n_bits()) {
                    (WithinBlocks, 128) => {
                        panic!("This should have been handled by generic_op");
                    }
                    (WithinBlocks, _) | (_, 128) => {
                        format_ident!("dyn_slide_{}", vec_ty.n_bits())
                    }
                    (AcrossBlocks, 256 | 512) => {
                        format_ident!("cross_block_slide_128x{}", vec_ty.n_bits() / 128)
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
                        if SHIFT >= #num_items {
                            return b;
                        }

                        let result = #slide_op(
                            Bytes::to_bytes(a).val.0,
                            Bytes::to_bytes(b).val.0,
                            #byte_shift,
                        );
                        Bytes::from_bytes(#combined_bytes {
                            val: #block_wrapper(result),
                            simd: self,
                        })
                    }
                }
            }
            OpSig::SwizzleDynWithinBlocks => {
                assert_eq!(
                    vec_ty.n_bits(),
                    self.native_width(),
                    "wide swizzles should use the generic split implementation"
                );

                let bytes_ty = vec_ty.bytes_ty();
                let bytes = bytes_ty.rust();
                let wrapper = bytes_ty.aligned_wrapper();

                quote! {
                    #method_sig {
                        let result =
                            u8x16_swizzle(Bytes::to_bytes(a).val.0, indices.into());
                        Bytes::from_bytes(#bytes {
                            val: #wrapper(result),
                            simd: self,
                        })
                    }
                }
            }
            OpSig::SwizzleDyn => {
                let precise = generic_op_name("swizzle_dyn_precise", vec_ty);

                // Relaxed SIMD's relaxed_swizzle is only used for 128-bit vectors
                // because the double-width swizzle path needs out-of-bounds indices
                // to be zeroed to work efficiently
                if vec_ty.n_bits() == 128 {
                    let bytes_ty = vec_ty.bytes_ty();
                    let bytes = bytes_ty.rust();
                    let wrapper = bytes_ty.aligned_wrapper();

                    quote! {
                        #method_sig {
                            #[cfg(target_feature = "relaxed-simd")]
                            {
                                let result = u8x16_relaxed_swizzle(
                                    Bytes::to_bytes(a).val.0,
                                    indices.into(),
                                );
                                Bytes::from_bytes(#bytes { val: #wrapper(result), simd: self })
                            }

                            #[cfg(not(target_feature = "relaxed-simd"))]
                            {
                                self.#precise(a, indices)
                            }
                        }
                    }
                } else {
                    quote! {
                        #method_sig {
                            self.#precise(a, indices)
                        }
                    }
                }
            }
            OpSig::SwizzleDynPrecise => match vec_ty.n_bits() {
                128 => {
                    let bytes_ty = vec_ty.bytes_ty();
                    let bytes = bytes_ty.rust();
                    let wrapper = bytes_ty.aligned_wrapper();

                    quote! {
                        #method_sig {
                            let result = u8x16_swizzle(Bytes::to_bytes(a).val.0, indices.into());
                            Bytes::from_bytes(#bytes { val: #wrapper(result), simd: self })
                        }
                    }
                }
                256 | 512 => {
                    let body = recursive_swizzle_dyn_precise_body(vec_ty, &quote! { self });

                    quote! {
                        #method_sig {
                            #body
                            Bytes::from_bytes(result_bytes)
                        }
                    }
                }
                _ => unreachable!(),
            },
            OpSig::ShuffleDyn | OpSig::ShuffleDynPrecise => {
                let precise = matches!(sig, OpSig::ShuffleDynPrecise);
                if vec_ty.scalar_bits == 64 && vec_ty.len == 2 {
                    let level = self.token();
                    return self.kernel_method(op, vec_ty, |_| {
                        let select = quote! {
                            let source: u64x2<#level> = a.bitcast();
                            let a = source.val.0;
                            let indices = indices.val.0;
                            // Valid indices are 0 or 1. Negating makes an all-ones mask
                            // for index 1 and zero for index 0, then select between
                            // broadcasts of the two lanes.
                            let mask = i64x2_sub(u64x2_splat(0), indices);
                            let b0 = i64x2_shuffle::<0, 0>(a, a);
                            let b1 = i64x2_shuffle::<1, 1>(a, a);
                            let selected = v128_bitselect(b1, b0, mask);
                        };
                        let result = if precise {
                            quote! {
                                let eq0 = i64x2_eq(indices, u64x2(0, 0));
                                let eq1 = i64x2_eq(indices, u64x2(1, 1));
                                // `eq0` and `eq1` are disjoint; avoid turning their union
                                // into an unsigned compare, which WASM would scalarize.
                                let valid = v128_bitselect(eq0, eq1, eq0);
                                let result = v128_and(selected, valid);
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
                    let byte_indices = wasm_shuffle_indices(
                        vec_ty,
                        &quote! { indices },
                        precise,
                        total_len,
                        token,
                        &mut counter,
                    );
                    quote! {
                        let byte_indices = #byte_indices;
                        Bytes::from_bytes(
                            #token.#swizzle(Bytes::to_bytes(a), byte_indices),
                        )
                    }
                })
            }
            OpSig::ConcatSwizzleDyn => {
                let precise = generic_op_name("concat_swizzle_dyn_precise", vec_ty);
                quote! {
                    #method_sig {
                        self.#precise(a, b, indices)
                    }
                }
            }
            OpSig::ConcatSwizzleDynPrecise => match vec_ty.n_bits() {
                128 => {
                    let bytes_ty = vec_ty.bytes_ty();
                    let bytes = bytes_ty.rust();
                    let wrapper = bytes_ty.aligned_wrapper();

                    quote! {
                        #method_sig {
                            let indices: v128 = indices.into();
                            let result = v128_or(
                                u8x16_swizzle(Bytes::to_bytes(a).val.0, indices),
                                u8x16_swizzle(
                                    Bytes::to_bytes(b).val.0,
                                    u8x16_sub(indices, u8x16_splat(16)),
                                ),
                            );
                            Bytes::from_bytes(#bytes { val: #wrapper(result), simd: self })
                        }
                    }
                }
                256 => {
                    let bytes_ty = vec_ty.bytes_ty();
                    let bytes = bytes_ty.rust();
                    let wrapper = bytes_ty.aligned_wrapper();
                    let blocks = (0..2).map(Literal::usize_unsuffixed);

                    quote! {
                        #method_sig {
                            let a = Bytes::to_bytes(a).val.0;
                            let b = Bytes::to_bytes(b).val.0;
                            let indices = indices.val.0;
                            let result = [#({
                                let indices = indices[#blocks];
                                v128_or(
                                    v128_or(
                                        u8x16_swizzle(a[0], indices),
                                        u8x16_swizzle(
                                            a[1],
                                            u8x16_sub(indices, u8x16_splat(16)),
                                        ),
                                    ),
                                    v128_or(
                                        u8x16_swizzle(
                                            b[0],
                                            u8x16_sub(indices, u8x16_splat(32)),
                                        ),
                                        u8x16_swizzle(
                                            b[1],
                                            u8x16_sub(indices, u8x16_splat(48)),
                                        ),
                                    ),
                                )
                            }),*];
                            Bytes::from_bytes(#bytes { val: #wrapper(result), simd: self })
                        }
                    }
                }
                512 => {
                    let body = concat_swizzle_dyn_precise_body(vec_ty, &quote! { self });

                    quote! {
                        #method_sig {
                            #body
                            Bytes::from_bytes(result_bytes)
                        }
                    }
                }
                _ => unreachable!(),
            },
            OpSig::Compress { .. } | OpSig::Expand { .. }
                if vec_ty.n_bits() == 128 && matches!(vec_ty.scalar_bits, 16 | 32 | 64) =>
            {
                compact_128_op(op, vec_ty, None)
            }
            OpSig::Compress { .. } | OpSig::Expand { .. } if *vec_ty != vec_ty.bytes_ty() => {
                byte_compact_op(op, vec_ty)
            }
            OpSig::Compress { .. } | OpSig::Expand { .. } => composed_compact_op(
                op,
                vec_ty,
                CompactOptions {
                    splice_wide_vectors: true,
                    hardware_popcount: true,
                    merge_swizzle: None,
                },
            ),
            OpSig::Cvt {
                target_ty,
                scalar_bits,
                precise,
            } => {
                if scalar_bits == 64 {
                    return fallback_method(op, vec_ty);
                }
                let (op, uses_relaxed) = match (vec_ty.scalar, target_ty, precise) {
                    (ScalarType::Float, ScalarType::Int | ScalarType::Unsigned, false) => {
                        ("relaxed_trunc", true)
                    }
                    (ScalarType::Float, ScalarType::Int | ScalarType::Unsigned, true) => {
                        ("trunc_sat", false)
                    }
                    (ScalarType::Int | ScalarType::Unsigned, ScalarType::Float, _) => {
                        ("convert", false)
                    }
                    _ => unimplemented!(),
                };
                let dst_ty = arch_prefix(&vec_ty.reinterpret(target_ty, scalar_bits));
                let src_ty = arch_prefix(vec_ty);
                let conversion_fn = format_ident!("{dst_ty}_{op}_{src_ty}");

                if uses_relaxed {
                    let precise = generic_op_name(&[method, "_precise"].join(""), vec_ty);
                    quote! {
                        #method_sig {
                            #[cfg(target_feature = "relaxed-simd")]
                            { #conversion_fn(a.into()).simd_into(self) }

                            #[cfg(not(target_feature = "relaxed-simd"))]
                            { self.#precise(a) }
                        }
                    }
                } else {
                    quote! {
                        #method_sig {
                            #conversion_fn(a.into()).simd_into(self)
                        }
                    }
                }
            }
            OpSig::MaskReduce {
                quantifier,
                condition,
            } => {
                let (intrinsic, negate) = match (quantifier, condition) {
                    (Quantifier::Any, true) => (v128_intrinsic("any_true"), None),
                    (Quantifier::Any, false) => {
                        (simple_intrinsic("all_true", vec_ty), Some(quote! { ! }))
                    }
                    (Quantifier::All, true) => (simple_intrinsic("all_true", vec_ty), None),
                    (Quantifier::All, false) => (v128_intrinsic("any_true"), Some(quote! { ! })),
                };

                quote! {
                    #method_sig {
                        #negate #intrinsic(a.into())
                    }
                }
            }
            OpSig::MaskFromBitmask => mask_from_bitmask(method_sig, vec_ty),
            OpSig::MaskToBitmask => mask_to_bitmask(method_sig, vec_ty),
            OpSig::MaskFromVector => generic_mask_from_vector(method_sig, vec_ty),
            OpSig::MaskToVector => generic_mask_to_vector(method_sig, vec_ty),
            OpSig::MaskSet => generic_mask_set(method_sig, vec_ty),
            OpSig::UnaryClassify => generic_classify(method_sig, method, vec_ty),
            OpSig::LoadInterleaved {
                block_size,
                block_count,
            } => {
                assert_eq!(block_count, 4, "only count of 4 is currently supported");
                let elems_per_vec = block_size as usize / vec_ty.scalar_bits;
                let scalar_ty = vec_ty.scalar.rust(vec_ty.scalar_bits);

                // For WASM we need to simulate interleaving with shuffle, and we only have
                // access to 2, 4 and 16 lanes. So, for 64 u8's, we need to split and recombine
                // the vectors.
                let (i1, i2, i3, i4, shuffle_fn) = match vec_ty.scalar_bits {
                    8 => (
                        quote! { 0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29 },
                        quote! { 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31 },
                        quote! { 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 },
                        quote! { 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 },
                        quote! { u8x16_shuffle },
                    ),
                    16 => (
                        quote! { 0, 4, 8, 12, 1, 5, 9, 13 },
                        quote! { 2, 6, 10, 14, 3, 7, 11, 15 },
                        quote! { 0, 1, 2, 3,  8, 9, 10, 11 },
                        quote! { 4, 5, 6, 7, 12, 13, 14, 15 },
                        quote! { u16x8_shuffle },
                    ),
                    32 => (
                        quote! { 0, 4, 1, 5 },
                        quote! { 2, 6, 3, 7 },
                        quote! { 0, 1, 4, 5 },
                        quote! { 2, 3, 6, 7 },
                        quote! { u32x4_shuffle },
                    ),
                    64 => (
                        quote! { 0, 2 },
                        quote! { 1, 3 },
                        quote! { 0, 2 },
                        quote! { 1, 3 },
                        quote! { u64x2_shuffle },
                    ),
                    _ => panic!("unsupported scalar_bits"),
                };

                let shuffle_code = if vec_ty.scalar_bits == 64 {
                    quote! {
                        let out0 = #shuffle_fn::<#i1>(v0, v2);
                        let out1 = #shuffle_fn::<#i2>(v0, v2);
                        let out2 = #shuffle_fn::<#i1>(v1, v3);
                        let out3 = #shuffle_fn::<#i2>(v1, v3);
                    }
                } else {
                    quote! {
                        // InterleaveLowerLanes(v0, v1) and InterleaveLowerLanes(v2, v3)
                        let v01_lower = #shuffle_fn::<#i1>(v0, v1);
                        let v23_lower = #shuffle_fn::<#i1>(v2, v3);

                        // InterleaveUpperLanes(v0, v1) and InterleaveUpperLanes(v2, v3)
                        let v01_upper = #shuffle_fn::<#i2>(v0, v1);
                        let v23_upper = #shuffle_fn::<#i2>(v2, v3);

                        // Interleave lower and upper to get final result
                        let out0 = #shuffle_fn::<#i3>(v01_lower, v23_lower);
                        let out1 = #shuffle_fn::<#i4>(v01_lower, v23_lower);
                        let out2 = #shuffle_fn::<#i3>(v01_upper, v23_upper);
                        let out3 = #shuffle_fn::<#i4>(v01_upper, v23_upper);
                    }
                };

                quote! {
                    #method_sig {
                            let (chunks, []) = src.as_chunks::<#elems_per_vec>() else {
                                unreachable!()
                            };
                            let v0: v128 = crate::transmute::checked_transmute_copy::<[#scalar_ty; #elems_per_vec], v128>(
                                &chunks[0],
                            );
                            let v1: v128 = crate::transmute::checked_transmute_copy::<[#scalar_ty; #elems_per_vec], v128>(
                                &chunks[1],
                            );
                            let v2: v128 = crate::transmute::checked_transmute_copy::<[#scalar_ty; #elems_per_vec], v128>(
                                &chunks[2],
                            );
                            let v3: v128 = crate::transmute::checked_transmute_copy::<[#scalar_ty; #elems_per_vec], v128>(
                                &chunks[3],
                            );

                            #shuffle_code
                            [
                                out0.simd_into(self),
                                out1.simd_into(self),
                                out2.simd_into(self),
                                out3.simd_into(self),
                            ]
                    }
                }
            }
            OpSig::StoreInterleaved {
                block_size,
                block_count,
            } => {
                assert_eq!(block_count, 4, "only count of 4 is currently supported");
                let elems_per_vec = block_size as usize / vec_ty.scalar_bits;
                let scalar_ty = vec_ty.scalar.rust(vec_ty.scalar_bits);

                let (lower_indices, upper_indices, shuffle_fn) = match vec_ty.scalar_bits {
                    8 => (
                        quote! { 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23 },
                        quote! { 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31 },
                        quote! { u8x16_shuffle },
                    ),
                    16 => (
                        quote! { 0, 8, 1, 9, 2, 10, 3, 11 },
                        quote! { 4, 12, 5, 13, 6, 14, 7, 15 },
                        quote! { u16x8_shuffle },
                    ),
                    32 => (
                        quote! { 0, 4, 1, 5 },
                        quote! { 2, 6, 3, 7 },
                        quote! { u32x4_shuffle },
                    ),
                    64 => (quote! { 0, 2 }, quote! { 1, 3 }, quote! { u64x2_shuffle }),
                    _ => panic!("unsupported scalar_bits"),
                };

                let split_code = quote! {
                    let v0: v128 = vectors[0].into();
                    let v1: v128 = vectors[1].into();
                    let v2: v128 = vectors[2].into();
                    let v3: v128 = vectors[3].into();
                };

                let shuffle_code = if vec_ty.scalar_bits == 64 {
                    quote! {
                        let out0 = #shuffle_fn::<#lower_indices>(v0, v1);
                        let out1 = #shuffle_fn::<#lower_indices>(v2, v3);
                        let out2 = #shuffle_fn::<#upper_indices>(v0, v1);
                        let out3 = #shuffle_fn::<#upper_indices>(v2, v3);
                    }
                } else {
                    quote! {
                        // InterleaveLowerLanes(v0, v2) and InterleaveLowerLanes(v1, v3)
                        let v02_lower = #shuffle_fn::<#lower_indices>(v0, v2);
                        let v13_lower = #shuffle_fn::<#lower_indices>(v1, v3);

                        // InterleaveUpperLanes(v0, v2) and InterleaveUpperLanes(v1, v3)
                        let v02_upper = #shuffle_fn::<#upper_indices>(v0, v2);
                        let v13_upper = #shuffle_fn::<#upper_indices>(v1, v3);

                        // Interleave lower and upper to get final result
                        let out0 = #shuffle_fn::<#lower_indices>(v02_lower, v13_lower);
                        let out1 = #shuffle_fn::<#upper_indices>(v02_lower, v13_lower);
                        let out2 = #shuffle_fn::<#lower_indices>(v02_upper, v13_upper);
                        let out3 = #shuffle_fn::<#upper_indices>(v02_upper, v13_upper);
                    }
                };

                quote! {
                    #method_sig {
                        #split_code

                        #shuffle_code

                        let (chunks, []) = dest.as_chunks_mut::<#elems_per_vec>() else {
                            unreachable!()
                        };

                        crate::transmute::checked_transmute_store::<v128, [#scalar_ty; #elems_per_vec]>(out0, &mut chunks[0]);
                        crate::transmute::checked_transmute_store::<v128, [#scalar_ty; #elems_per_vec]>(out1, &mut chunks[1]);
                        crate::transmute::checked_transmute_store::<v128, [#scalar_ty; #elems_per_vec]>(out2, &mut chunks[2]);
                        crate::transmute::checked_transmute_store::<v128, [#scalar_ty; #elems_per_vec]>(out3, &mut chunks[3]);
                    }
                }
            }
            OpSig::Interleave => {
                let zip_low = generic_op_name("zip_low", vec_ty);
                let zip_high = generic_op_name("zip_high", vec_ty);
                quote! {
                    #method_sig {
                        (self.#zip_low(a, b), self.#zip_high(a, b))
                    }
                }
            }
            OpSig::Deinterleave => {
                let unzip_low = generic_op_name("unzip_low", vec_ty);
                let unzip_high = generic_op_name("unzip_high", vec_ty);
                quote! {
                    #method_sig {
                        (self.#unzip_low(a, b), self.#unzip_high(a, b))
                    }
                }
            }
        }
    }
}

fn mk_slide_helpers() -> TokenStream {
    let mut fns = vec![];

    // This behaves like ARM's vext instruction: `a` is the "left" vector and `b` is the "right".
    let shifts = (0_usize..16).map(|shift| {
        let indices = (shift..shift + 16).map(Literal::usize_unsuffixed);
        let shift_literal = Literal::usize_unsuffixed(shift);
        quote! { #shift_literal => i8x16_shuffle::<#( #indices ),*>(a, b) }
    });

    fns.push(quote! {
        /// This is a vector extend, like `vext` on ARM or `alignr` on x86, that takes a non-const shift argument.
        /// The shift is still expected to be constant in practice, so the match statement will be optimized out.
        /// This exists because Rust doesn't currently let you do math on const generics.
        #[inline(always)]
        fn dyn_slide_128(a: v128, b: v128, shift: usize) -> v128 {
            match shift {
                #(#shifts,)*
                _ => unreachable!()
            }
        }
    });

    // Generate cross_block_alignr helper for N=2 and N=4 (256-bit and 512-bit vectors)
    for num_blocks in [2_usize, 4_usize] {
        let helper_name = format_ident!("cross_block_slide_128x{}", num_blocks);

        // Generate the explicit unrolled calls for each output block
        let block_calls: Vec<_> = (0..num_blocks)
            .map(|i| {
                quote! {
                    {
                        let [lo, hi] = crate::support::cross_block_slide_blocks_at(&a, &b, #i, shift_bytes);
                        dyn_slide_128(lo, hi, shift_bytes % 16)
                    }
                }
            })
            .collect();

        fns.push(quote! {
            /// Concatenates `a` and `b` (each N blocks) and extracts N blocks starting at byte offset `shift_bytes`.
            #[inline(always)]
            fn #helper_name(a: [v128; #num_blocks], b: [v128; #num_blocks], shift_bytes: usize) -> [v128; #num_blocks] {
                // Explicitly unrolled to help LLVM optimize
                [#(#block_calls),*]
            }
        });
    }

    quote! {
        #( #fns )*
    }
}
