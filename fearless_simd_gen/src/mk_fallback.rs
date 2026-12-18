// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::arch::fallback;
use crate::generic::{
    byte_compact_op, generic_classify, generic_mask_from_bitmask, generic_mask_from_vector,
    generic_mask_set, generic_mask_to_bitmask, generic_mask_to_vector, generic_op, generic_op_name,
    integer_lane_mask_rotate, integer_lane_mask_splat_arg, trait_default_op,
};
use crate::level::Level;
use crate::ops::{NarrowingMode, Op, OpSig, relaxed_narrow_method};
use crate::types::{ScalarType, VecType};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};

#[derive(Clone, Copy)]
pub(crate) struct Fallback;

pub(crate) fn float_ext_prelude() -> TokenStream {
    quote! {
        #[cfg(all(feature = "libm", not(feature = "std")))]
        #[allow(
            unused_imports,
            reason = "Generated backends use different subsets of these helpers"
        )]
        use crate::math::FloatExt as _;
    }
}

fn count_bits_method(op: Op, vec_ty: &VecType) -> TokenStream {
    let count = match op.method {
        "count_ones" => quote! { count_ones },
        "count_zeros" => quote! { count_zeros },
        _ => unreachable!("count_bits_method only implements bit-counting operations"),
    };
    let method_sig = op.simd_trait_method_sig(vec_ty);
    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
    let items = make_list(
        (0..vec_ty.len)
            .map(|idx| {
                let value = lane(quote! { a }, vec_ty, idx);
                match (vec_ty.scalar, vec_ty.scalar_bits) {
                    (ScalarType::Unsigned, 32) => quote! { #value.#count() },
                    (ScalarType::Int, 32) => quote! { #value.#count().cast_signed() },
                    (_, 64) => quote! { #scalar::from(#value.#count()) },
                    (_, 8 | 16) => {
                        quote! { #scalar::try_from(#value.#count()).unwrap() }
                    }
                    _ => unreachable!(),
                }
            })
            .collect::<Vec<_>>(),
    );

    quote! {
        #method_sig {
            #items.simd_into(self)
        }
    }
}

impl Level for Fallback {
    fn name(&self) -> &'static str {
        "Fallback"
    }

    fn make_module_attrs(&self) -> TokenStream {
        quote! {
            #![allow(
                clippy::needless_range_loop,
                reason = "Fixed-size lane loops are indexed deliberately for code generation and autovectorization"
            )]
        }
    }

    fn overrides_trait_default(&self, op: &Op, vec_ty: &VecType) -> bool {
        trait_default_op(op, vec_ty).is_some()
    }

    fn should_use_generic_op(&self, op: &Op, vec_ty: &VecType) -> bool {
        trait_default_op(op, vec_ty).is_none()
            && op.sig.should_use_generic_op(vec_ty, self.native_width())
    }

    fn native_width(&self) -> usize {
        128
    }

    fn max_block_size(&self) -> usize {
        512
    }

    fn enabled_target_features(&self) -> Option<&'static str> {
        None
    }

    fn arch_ty(&self, vec_ty: &VecType) -> TokenStream {
        let scalar_rust = vec_ty.scalar.rust(vec_ty.scalar_bits);
        let len = vec_ty.len;
        quote!([#scalar_rust; #len])
    }

    fn token_doc(&self) -> &'static str {
        r#"A token for scalar fallback SIMD, representing the "fallback" level."#
    }

    fn make_module_prelude(&self) -> TokenStream {
        let float_ext = float_ext_prelude();

        quote! {
            use core::ops::*;
            use crate::math::ScalarExt as _;

            #float_ext
        }
    }

    fn make_level_body(&self) -> TokenStream {
        let level_tok = Self.token();
        quote! {
            #[cfg(feature = "force_support_fallback")]
            return Level::#level_tok(self);
            #[cfg(not(feature = "force_support_fallback"))]
            Level::baseline()
        }
    }

    fn make_impl_body(&self) -> TokenStream {
        quote! {
            /// Create a scalar fallback token.
            #[inline]
            pub const fn new() -> Self {
                Self { _private: () }
            }
        }
    }

    fn make_method(&self, op: Op, vec_ty: &VecType) -> TokenStream {
        let Op { sig, method, .. } = op;
        let method_sig = op.simd_trait_method_sig(vec_ty);

        match sig {
            OpSig::Splat => {
                let num_elements = vec_ty.len;
                let normalize_mask = integer_lane_mask_splat_arg(vec_ty);
                quote! {
                    #method_sig {
                        #normalize_mask
                        [val; #num_elements].simd_into(self)
                    }
                }
            }
            OpSig::Unary => {
                if method == "reverse" {
                    let items = make_list(
                        (0..vec_ty.len)
                            .rev()
                            .map(|idx| lane(quote! { a }, vec_ty, idx))
                            .collect::<Vec<_>>(),
                    );
                    return quote! {
                        #method_sig {
                            #items.simd_into(self)
                        }
                    };
                }

                if matches!(method, "count_ones" | "count_zeros") {
                    return count_bits_method(op, vec_ty);
                }

                if method == "swap_bytes" && vec_ty.scalar_bits == 8 {
                    return quote! { #method_sig { a } };
                }

                if method == "approximate_recip" {
                    return quote! {
                        #method_sig {
                            1.0 / a
                        }
                    };
                }

                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let default = if vec_ty.scalar == ScalarType::Float {
                    quote! { 0.0 }
                } else {
                    quote! { 0 }
                };
                let args = [lane_at(quote! { a }, vec_ty, quote! { i })];
                let expr = fallback::expr(method, vec_ty, &args);
                quote! {
                    #method_sig {
                        let mut out: [#scalar; #len] = [#default; #len];
                        for i in 0..#len {
                            out[i] = #expr;
                        }
                        out.simd_into(self)
                    }
                }
            }
            OpSig::Reduce { lane_op } => {
                if matches!(lane_op, "add" | "mul") {
                    fallback_reduce_arithmetic(method_sig, vec_ty, lane_op)
                } else {
                    fallback_reduce_min_max(method_sig, vec_ty, lane_op)
                }
            }
            OpSig::RotateElements { .. } => integer_lane_mask_rotate(op, vec_ty),
            OpSig::PairwiseWideningAdd { target_ty } => {
                let scalar = target_ty.scalar.rust(target_ty.scalar_bits);
                let items = make_list(
                    (0..target_ty.len)
                        .map(|idx| {
                            let even = lane(quote! { a }, vec_ty, 2 * idx);
                            let odd = lane(quote! { a }, vec_ty, 2 * idx + 1);
                            quote! { (#even as #scalar) + (#odd as #scalar) }
                        })
                        .collect(),
                );
                quote! {
                    #method_sig {
                        #items.simd_into(self)
                    }
                }
            }
            OpSig::PairwiseDotProduct { .. } => {
                crate::generic::pairwise_dot_product_method(op, vec_ty)
            }
            OpSig::WideningBinary { .. } => crate::generic::widening_binary_method(op, vec_ty),
            OpSig::Widen { target_ty } => {
                let scalar = target_ty.scalar.rust(target_ty.scalar_bits);
                let half_len = vec_ty.len / 2;
                let low = make_list(
                    (0..half_len)
                        .map(|idx| {
                            let a = lane(quote! { a }, vec_ty, idx);
                            quote! { #a as #scalar }
                        })
                        .collect::<Vec<_>>(),
                );
                let high = make_list(
                    (half_len..vec_ty.len)
                        .map(|idx| {
                            let a = lane(quote! { a }, vec_ty, idx);
                            quote! { #a as #scalar }
                        })
                        .collect::<Vec<_>>(),
                );
                quote! {
                    #method_sig {
                        (#low.simd_into(self), #high.simd_into(self))
                    }
                }
            }
            OpSig::Narrow { target_ty, mode } => {
                if mode == NarrowingMode::Relaxed {
                    return relaxed_narrow_method(op, vec_ty, target_ty, "narrow");
                }

                let scalar = target_ty.scalar.rust(target_ty.scalar_bits);
                let src_scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let convert = |value: TokenStream| {
                    if vec_ty.scalar == ScalarType::Float || mode == NarrowingMode::Wrap {
                        quote! { #value as #scalar }
                    } else {
                        quote! {
                            #value.clamp(#scalar::MIN as #src_scalar, #scalar::MAX as #src_scalar) as #scalar
                        }
                    }
                };
                let items = make_list(
                    (0..vec_ty.len)
                        .map(|idx| convert(lane(quote! { a }, vec_ty, idx)))
                        .chain((0..vec_ty.len).map(|idx| convert(lane(quote! { b }, vec_ty, idx))))
                        .collect::<Vec<_>>(),
                );
                quote! {
                    #method_sig {
                        #items.simd_into(self)
                    }
                }
            }
            OpSig::Binary => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let default = if vec_ty.scalar == ScalarType::Float {
                    quote! { 0.0 }
                } else {
                    quote! { 0 }
                };
                let b_arg = if fallback::translate_op(method, vec_ty.scalar == ScalarType::Float)
                    .map(rhs_reference)
                    .unwrap_or(true)
                {
                    quote! { &b_lane }
                } else {
                    quote! { b_lane }
                };
                let a_expr = lane_at(quote! { a }, vec_ty, quote! { i });
                let b_expr = lane_at(quote! { b }, vec_ty, quote! { i });
                let args = [quote! { a_lane }, b_arg];
                let expr = fallback::expr(method, vec_ty, &args);
                let b_cast = if matches!(method, "shlv" | "shrv") {
                    quote! { as u32 }
                } else {
                    TokenStream::new()
                };
                quote! {
                    #method_sig {
                        let mut out: [#scalar; #len] = [#default; #len];
                        for i in 0..#len {
                            let a_lane = #a_expr;
                            let b_lane = #b_expr #b_cast;
                            out[i] = #expr;
                        }
                        out.simd_into(self)
                    }
                }
            }
            OpSig::Shift => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let default = if vec_ty.scalar == ScalarType::Float {
                    quote! { 0.0 }
                } else {
                    quote! { 0 }
                };
                let a_lane = lane_at(quote! { a }, vec_ty, quote! { i });
                let args = [quote! { a_lane }, quote! { shift }];
                let expr = fallback::expr(method, vec_ty, &args);
                quote! {
                    #method_sig {
                        let mut out: [#scalar; #len] = [#default; #len];
                        for i in 0..#len {
                            let a_lane = #a_lane;
                            out[i] = #expr;
                        }
                        out.simd_into(self)
                    }
                }
            }
            OpSig::Ternary => {
                if method == "mul_add" {
                    quote! {
                        #method_sig {
                            a.mul(b).add(c)
                        }
                    }
                } else if method == "mul_sub" {
                    quote! {
                        #method_sig {
                            a.mul(b).sub(c)
                        }
                    }
                } else if method == "mul_sub_precise" {
                    let mul_add_precise = generic_op_name("mul_add_precise", vec_ty);
                    quote! {
                        #method_sig {
                            self.#mul_add_precise(a, b, -c)
                        }
                    }
                } else if method == "mul_add_precise" && vec_ty.scalar == ScalarType::Float {
                    let math_op = match vec_ty.scalar_bits {
                        32 => quote!(crate::math::mul_add_precise_f32x4),
                        64 => quote!(crate::math::mul_add_precise_f64x2),
                        _ => unreachable!("only f32 and f64 are supported"),
                    };
                    quote! {
                        #method_sig {
                            #math_op(self, a, b, c)
                        }
                    }
                } else {
                    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                    let len = vec_ty.len;
                    let default = if vec_ty.scalar == ScalarType::Float {
                        quote! { 0.0 }
                    } else {
                        quote! { 0 }
                    };
                    let a_lane = lane_at(quote! { a }, vec_ty, quote! { i });
                    let b_lane = lane_at(quote! { b }, vec_ty, quote! { i });
                    let c_lane = lane_at(quote! { c }, vec_ty, quote! { i });
                    let args = [quote! { a_lane }, quote! { b_lane }, quote! { c_lane }];
                    let expr = fallback::expr(method, vec_ty, &args);
                    quote! {
                        #method_sig {
                            let mut out: [#scalar; #len] = [#default; #len];
                            for i in 0..#len {
                                let a_lane = #a_lane;
                                let b_lane = #b_lane;
                                let c_lane = #c_lane;
                                out[i] = #expr;
                            }
                            out.simd_into(self)
                        }
                    }
                }
            }
            OpSig::Compare => {
                let mask_type = vec_ty.cast(ScalarType::Mask);
                let mask_ty = mask_type.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let a_lane = lane_at(quote! { a }, vec_ty, quote! { i });
                let b_lane = lane_at(quote! { b }, vec_ty, quote! { i });
                let args = [quote! { &a_lane }, quote! { &b_lane }];
                let expr = fallback::expr(method, vec_ty, &args);
                quote! {
                    #method_sig {
                        let mut out: [#mask_ty; #len] = [0; #len];
                        for i in 0..#len {
                            let a_lane = #a_lane;
                            let b_lane = #b_lane;
                            out[i] = -(#expr as #mask_ty);
                        }
                        out.simd_into(self)
                    }
                }
            }
            OpSig::Select => {
                let mask_type = vec_ty.mask_ty();
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let len = vec_ty.len;
                let default = if vec_ty.scalar == ScalarType::Float {
                    quote! { 0.0 }
                } else {
                    quote! { 0 }
                };
                let a_lane = lane_at(quote! { a }, &mask_type, quote! { i });
                let b_lane = lane_at(quote! { b }, vec_ty, quote! { i });
                let c_lane = lane_at(quote! { c }, vec_ty, quote! { i });
                quote! {
                    #method_sig {
                        let mut out: [#scalar; #len] = [#default; #len];
                        for i in 0..#len {
                            let a_lane = #a_lane;
                            let b_lane = #b_lane;
                            let c_lane = #c_lane;
                            out[i] = core::hint::select_unpredictable(a_lane != 0, b_lane, c_lane);
                        }
                        out.simd_into(self)
                    }
                }
            }
            // Reinterpreting the arrays instead of using `copy_from_slice` lets LLVM keep the
            // values in locals at `opt-level = "z"`, instead of copying them through the stack.
            OpSig::Combine { combined_ty } => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let n = combined_ty.len;
                quote! {
                    #method_sig {
                        let combined: [#scalar; #n] =
                            crate::transmute::checked_transmute_copy(&[a.val.0, b.val.0]);
                        combined.simd_into(self)
                    }
                }
            }
            OpSig::Split { half_ty } => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                let n = half_ty.len;
                quote! {
                    #method_sig {
                        let [low, high]: [[#scalar; #n]; 2] =
                            crate::transmute::checked_transmute_copy(&a.val.0);
                        (low.simd_into(self), high.simd_into(self))
                    }
                }
            }
            OpSig::Zip { select_low } => {
                let indices = if select_low {
                    0..vec_ty.len / 2
                } else {
                    (vec_ty.len / 2)..vec_ty.len
                };

                let zip = make_list(
                    indices
                        .map(|idx| {
                            let a = lane(quote! { a }, vec_ty, idx);
                            let b = lane(quote! { b }, vec_ty, idx);
                            quote! { #a, #b }
                        })
                        .collect::<Vec<_>>(),
                );

                quote! {
                    #method_sig {
                        #zip.simd_into(self)
                    }
                }
            }
            OpSig::Unzip { select_even } => {
                let indices = if select_even {
                    (0..vec_ty.len).step_by(2)
                } else {
                    (1..vec_ty.len).step_by(2)
                };

                let unzip = make_list(
                    indices
                        .clone()
                        .map(|idx| lane(quote! { a }, vec_ty, idx))
                        .chain(indices.map(|idx| lane(quote! { b }, vec_ty, idx)))
                        .collect::<Vec<_>>(),
                );

                quote! {
                    #method_sig {
                        #unzip.simd_into(self)
                    }
                }
            }
            OpSig::Slide { .. } => {
                let n = vec_ty.len;
                quote! {
                    #method_sig {
                        let mut dest = [Default::default(); #n];
                        dest[..#n - SHIFT].copy_from_slice(&a.val.0[SHIFT..]);
                        dest[#n - SHIFT..].copy_from_slice(&b.val.0[..SHIFT]);
                        dest.simd_into(self)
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
                let bytes_rust = bytes_ty.rust();
                let byte_count = bytes_ty.len;
                let items = make_list(
                    (0..byte_count)
                        .map(|idx| {
                            quote! {
                                {
                                    let index = indices[#idx] as usize;
                                    bytes[index % #byte_count]
                                }
                            }
                        })
                        .collect::<Vec<_>>(),
                );

                quote! {
                    #method_sig {
                        let bytes = Bytes::to_bytes(a);
                        let result: #bytes_rust<Self> = #items.simd_into(self);
                        Bytes::from_bytes(result)
                    }
                }
            }
            OpSig::SwizzleDyn => {
                let bytes_ty = vec_ty.bytes_ty();
                let bytes_rust = bytes_ty.rust();
                let byte_count = bytes_ty.len;

                quote! {
                    #method_sig {
                        let bytes = Bytes::to_bytes(a);
                        let mut output = [0u8; #byte_count];
                        for lane in 0..#byte_count {
                            let index = indices[lane] as usize;
                            output[lane] = bytes[index % #byte_count];
                        }
                        let result: #bytes_rust<Self> = output.simd_into(self);
                        Bytes::from_bytes(result)
                    }
                }
            }
            OpSig::SwizzleDynPrecise => {
                let bytes_ty = vec_ty.bytes_ty();
                let bytes_rust = bytes_ty.rust();
                let byte_count = bytes_ty.len;
                // This formulation requests branchless selection on scalar targets
                // and autovectorizes on RISC-V.
                quote! {
                    #method_sig {
                        let bytes = Bytes::to_bytes(a);
                        let mut output = [0u8; #byte_count];
                        for lane in 0..#byte_count {
                            // Keep the load unconditionally in bounds so LLVM can always execute it,
                            // and select zero afterwards. This avoids a branch that could be mispredicted.
                            let index = indices[lane] as usize;
                            let value = bytes[index % #byte_count];
                            output[lane] = core::hint::select_unpredictable(
                                index < #byte_count,
                                value,
                                0u8,
                            );
                        }
                        let result: #bytes_rust<Self> = output.simd_into(self);
                        Bytes::from_bytes(result)
                    }
                }
            }
            OpSig::ConcatSwizzleDyn => {
                let bytes_ty = vec_ty.bytes_ty();
                let bytes_rust = bytes_ty.rust();
                let byte_count = bytes_ty.len;
                let table_byte_count = byte_count * 2;

                quote! {
                    #method_sig {
                        let first_table = Bytes::to_bytes(a);
                        let second_table = Bytes::to_bytes(b);
                        let mut output = [0u8; #byte_count];
                        for lane in 0..#byte_count {
                            let index = indices[lane] as usize % #table_byte_count;
                            output[lane] = if index < #byte_count {
                                first_table[index]
                            } else {
                                second_table[index - #byte_count]
                            };
                        }
                        let result: #bytes_rust<Self> = output.simd_into(self);
                        Bytes::from_bytes(result)
                    }
                }
            }
            OpSig::ConcatSwizzleDynPrecise => {
                let bytes_ty = vec_ty.bytes_ty();
                let bytes_rust = bytes_ty.rust();
                let byte_count = bytes_ty.len;
                let table_byte_count = byte_count * 2;

                quote! {
                    #method_sig {
                        let first_table = Bytes::to_bytes(a);
                        let second_table = Bytes::to_bytes(b);
                        let mut output = [0u8; #byte_count];
                        for lane in 0..#byte_count {
                            // Keep both possible loads in bounds so LLVM may execute them
                            // unconditionally, then select zero for an out-of-range index.
                            let index = indices[lane] as usize;
                            let table_index = index % #byte_count;
                            let value = if index < #byte_count {
                                first_table[table_index]
                            } else {
                                second_table[table_index]
                            };
                            output[lane] = if index < #table_byte_count { value } else { 0 };
                        }
                        let result: #bytes_rust<Self> = output.simd_into(self);
                        Bytes::from_bytes(result)
                    }
                }
            }
            OpSig::Compress { .. } | OpSig::Expand { .. } if *vec_ty != vec_ty.bytes_ty() => {
                byte_compact_op(op, vec_ty)
            }
            OpSig::Compress { .. } | OpSig::Expand { .. } => generic_op(&op, vec_ty),
            OpSig::Cvt {
                target_ty,
                scalar_bits,
                precise: _,
            } => {
                let to_ty = vec_ty.reinterpret(target_ty, scalar_bits);
                let scalar = to_ty.scalar.rust(scalar_bits);
                let items = make_list(
                    (0..vec_ty.len)
                        .map(|idx| {
                            let a = lane(quote! { a }, vec_ty, idx);
                            quote! { #a as #scalar }
                        })
                        .collect::<Vec<_>>(),
                );
                quote! {
                    #method_sig {
                        #items.simd_into(self)
                    }
                }
            }
            OpSig::MaskReduce {
                quantifier,
                condition,
            } => {
                let check = if condition {
                    quote! { != }
                } else {
                    quote! { == }
                };

                let expr = match quantifier {
                    crate::ops::Quantifier::Any => {
                        let lanes = (0..vec_ty.len).map(|idx| lane(quote! { a }, vec_ty, idx));
                        quote! { #(#lanes #check 0)||* }
                    }
                    crate::ops::Quantifier::All => {
                        let lanes = (0..vec_ty.len).map(|idx| lane(quote! { a }, vec_ty, idx));
                        quote! { #(#lanes #check 0)&&* }
                    }
                };

                quote! {
                    #method_sig {
                        #expr
                    }
                }
            }
            OpSig::MaskFromBitmask => generic_mask_from_bitmask(method_sig, vec_ty),
            OpSig::MaskToBitmask => generic_mask_to_bitmask(method_sig, vec_ty),
            OpSig::MaskFromVector => generic_mask_from_vector(method_sig, vec_ty),
            OpSig::MaskToVector => generic_mask_to_vector(method_sig, vec_ty),
            OpSig::MaskSet => generic_mask_set(method_sig, vec_ty),
            OpSig::UnaryClassify => generic_classify(method_sig, method, vec_ty),
            OpSig::LoadInterleaved {
                block_size,
                block_count,
            } => {
                let block_count = block_count as usize;
                let elems_per_vec = block_size as usize / vec_ty.scalar_bits;
                let vectors = (0..block_count).map(|channel| {
                    let items = make_list(
                        (0..elems_per_vec)
                            .map(|lane| {
                                let idx = lane * block_count + channel;
                                quote! { src[#idx] }
                            })
                            .collect(),
                    );
                    quote! { #items.simd_into(self) }
                });

                quote! {
                    #method_sig {
                        [#(#vectors),*]
                    }
                }
            }
            OpSig::StoreInterleaved {
                block_size,
                block_count,
            } => {
                let block_count = block_count as usize;
                let elems_per_vec = block_size as usize / vec_ty.scalar_bits;
                let items = make_list(
                    (0..elems_per_vec)
                        .flat_map(|lane| {
                            (0..block_count).map(move |channel| {
                                quote! { vectors[#channel][#lane] }
                            })
                        })
                        .collect(),
                );

                quote! {
                    #method_sig {
                        *dest = #items;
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

    fn make_type_impl(&self) -> TokenStream {
        TokenStream::new()
    }
}

fn lane(value: TokenStream, vec_ty: &VecType, idx: usize) -> TokenStream {
    if vec_ty.scalar == ScalarType::Mask {
        quote! { #value.val.0[#idx] }
    } else {
        quote! { #value[#idx] }
    }
}

/// Build an adjacent balanced min/max reduction one horizontal level at a time.
fn fallback_reduce_min_max(
    method_sig: TokenStream,
    vec_ty: &VecType,
    lane_op: &str,
) -> TokenStream {
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "wide reductions must use the generic 128-bit-grained implementation"
    );

    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
    let mut statements = Vec::new();
    let mut previous = quote! { a };
    let mut previous_len = vec_ty.len;

    while previous_len > 1 {
        let next_len = previous_len / 2;
        let results = (0..next_len).map(|index| {
            let left_index = index * 2;
            let right_index = left_index + 1;
            let args = [
                quote! { #previous[#left_index] },
                quote! { #previous[#right_index] },
            ];
            fallback::expr(lane_op, vec_ty, &args)
        });
        statements.push(quote! {
            let reduced: [#scalar; #next_len] = [#(#results),*];
        });
        previous = quote! { reduced };
        previous_len = next_len;
    }

    quote! {
        #method_sig {
            #(#statements)*
            #previous[0]
        }
    }
}

/// Build an adjacent balanced arithmetic reduction one horizontal level at a time.
fn fallback_reduce_arithmetic(
    method_sig: TokenStream,
    vec_ty: &VecType,
    lane_op: &str,
) -> TokenStream {
    // The structure directly mirrors the SIMD constructions for two reasons:
    // 1. We promise the same output across all platforms, which means
    //    we have to perform arithmetic in the same SIMD-friendly order,
    //    because floating-point arithmetic is not associative.
    // 2. Expressing individual stages as arrays allows for autovectorization
    //    on platforms we don't have explicit intrinsics for.
    assert!(matches!(lane_op, "add" | "mul"));
    assert_eq!(
        vec_ty.n_bits(),
        128,
        "wide reductions must use the generic 128-bit-grained implementation"
    );

    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
    let mut statements = Vec::new();
    let mut previous = quote! { a };
    let mut previous_len = vec_ty.len;
    let mut level = 0;

    while previous_len > 1 {
        let name = format_ident!("{lane_op}_level_{level}");
        let next_len = previous_len / 2;
        let operations = (0..next_len).map(|index| {
            let left_index = index * 2;
            let right_index = left_index + 1;
            match (lane_op, vec_ty.scalar) {
                ("add", ScalarType::Float) => {
                    quote! { #previous[#left_index] + #previous[#right_index] }
                }
                ("mul", ScalarType::Float) => {
                    quote! { #previous[#left_index] * #previous[#right_index] }
                }
                ("add", ScalarType::Int | ScalarType::Unsigned) => {
                    quote! { #previous[#left_index].wrapping_add(#previous[#right_index]) }
                }
                ("mul", ScalarType::Int | ScalarType::Unsigned) => {
                    quote! { #previous[#left_index].wrapping_mul(#previous[#right_index]) }
                }
                _ => unreachable!("arithmetic reductions only operate on numeric vectors"),
            }
        });
        statements.push(quote! {
            let #name: [#scalar; #next_len] = [#(#operations),*];
        });
        previous = quote! { #name };
        previous_len = next_len;
        level += 1;
    }

    quote! {
        #method_sig {
            #(#statements)*
            #previous[0]
        }
    }
}

/// Whether the second argument of the function needs to be passed by reference.
fn rhs_reference(method: &str) -> bool {
    !matches!(
        method,
        "copysign"
            | "min"
            | "max"
            | "wrapping_sub"
            | "wrapping_mul"
            | "wrapping_add"
            | "saturating_add"
            | "saturating_sub"
            | "wrapping_shl"
            | "wrapping_shr"
    )
}

fn make_list(items: Vec<TokenStream>) -> TokenStream {
    quote!([#( #items, )*])
}

fn lane_at(value: TokenStream, vec_ty: &VecType, idx: TokenStream) -> TokenStream {
    if vec_ty.scalar == ScalarType::Mask {
        quote! { #value.val.0[#idx] }
    } else {
        quote! { #value[#idx] }
    }
}
