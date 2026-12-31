// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::{format_ident, quote};

use crate::{
    generic::{generic_mask_doc, generic_op_name, unrolled_array},
    ops::{
        F32_TO_I32, F32_TO_I32_PRECISE, F32_TO_U32, F32_TO_U32_PRECISE, F64_TO_I64,
        F64_TO_I64_PRECISE, F64_TO_U64, F64_TO_U64_PRECISE, I32_TO_F32, I64_TO_F64, Op, OpSig,
        TyFlavor, U32_TO_F32, U64_TO_F64, base_trait_ops, vec_trait_ops_for,
    },
    types::{SIMD_TYPES, ScalarType, VecType, simd_mask_types},
};

pub(crate) fn mk_simd_types() -> TokenStream {
    let mut result = quote! {
        use crate::{Bytes, ExtractToken, Select, Simd, SimdBase, SimdFrom, SimdInto, SimdMask, SimdCvtFloat, SimdCvtTruncate, SimdInterleaved, SimdWiden, SimdIntWiden, SimdNarrow, MaskWiden, MaskNarrow, seal::Seal};
    };
    for ty in SIMD_TYPES {
        let name = ty.rust();
        let name_str = ty.rust_name();
        let doc = ty.docstring();
        let align = ty.align();
        let align_lit = Literal::usize_unsuffixed(align);
        let len = Literal::usize_unsuffixed(ty.len);
        let rust_scalar = ty.scalar.rust(ty.scalar_bits);
        let select = generic_op_name("select", ty);
        let bytes = ty.bytes_ty().rust();
        let mask = ty.mask_ty().rust();

        result.extend(quote! {
            impl<S: Simd> ExtractToken for #name<S> {
                type S = S;

                #[inline]
                fn token(&self) -> S {
                    self.simd
                }
            }
        });

        if ty.scalar == ScalarType::Mask {
            let splat = Ident::new(&format!("splat_{}", ty.rust_name()), Span::call_site());
            let impl_block = simd_mask_impl(ty);
            let conversions = mask_widen_narrow_impls(ty);
            let from_impls = mask_from_impls(ty);
            let mask_from_array = format_ident!("{}_from_array", ty.rust_name());
            let mask_to_array = format_ident!("{}_to_array", ty.rust_name());
            result.extend(quote! {
                #[doc = #doc]
                #[derive(Clone, Copy)]
                pub struct #name<S: Simd> {
                    pub(crate) val: S::#name,
                    pub(crate) simd: S,
                }

                impl<S: Simd> Seal for #name<S> {}

                impl<S: Simd> SimdFrom<[#rust_scalar; #len], S> for #name<S> {
                    #[inline(always)]
                    fn simd_from(simd: S, val: [#rust_scalar; #len]) -> Self {
                        Self {
                            val: <S as crate::arch_types::ArchTypes>::#mask_from_array(simd, val),
                            simd,
                        }
                    }
                }

                impl<S: Simd> From<#name<S>> for [#rust_scalar; #len] {
                    #[inline(always)]
                    fn from(value: #name<S>) -> Self {
                        <S as crate::arch_types::ArchTypes>::#mask_to_array(
                            value.simd,
                            value.val,
                        )
                    }
                }

                impl<S: Simd + core::fmt::Debug> core::fmt::Debug for #name<S> {
                    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                        let lanes: [#rust_scalar; #len] = (*self).into();
                        crate::support::simd_debug_impl(f, #name_str, &self.simd, &lanes)
                    }
                }

                impl<S: Simd> SimdFrom<bool, S> for #name<S> {
                    #[inline(always)]
                    fn simd_from(simd: S, value: bool) -> Self {
                        simd.#splat(value)
                    }
                }

                impl<S: Simd> Select<#name<S>> for #name<S> {
                    #[inline(always)]
                    fn select(self, if_true: #name<S>, if_false: #name<S>) -> #name<S> {
                        self.simd.#select(self, if_true, if_false)
                    }
                }

                #impl_block
                #conversions
                #from_impls
            });
            continue;
        }

        let scalar_impl = {
            let splat = Ident::new(&format!("splat_{}", ty.rust_name()), Span::call_site());
            quote! {
                impl<S: Simd> SimdFrom<#rust_scalar, S> for #name<S> {
                    #[inline(always)]
                    fn simd_from(simd: S, value: #rust_scalar) -> Self {
                        simd.#splat(value)
                    }
                }

                impl<S: Simd> core::ops::Index<usize> for #name<S> {
                    type Output = #rust_scalar;
                    #[inline(always)]
                    fn index(&self, i: usize) -> &Self::Output {
                        &self.as_array()[i]
                    }
                }

                impl<S: Simd> core::ops::IndexMut<usize> for #name<S> {
                    #[inline(always)]
                    fn index_mut (&mut self, i: usize) -> &mut Self::Output {
                        &mut self.as_mut_array()[i]
                    }
                }
            }
        };
        let impl_block = simd_vec_impl(ty);
        let mut conditional_impls = Vec::new();
        match ty.scalar {
            ScalarType::Float if matches!(ty.scalar_bits, 32 | 64) => {
                for src_scalar in [ScalarType::Unsigned, ScalarType::Int] {
                    let src_ty = ty.cast(src_scalar);
                    let method = format_ident!(
                        "cvt_{}_{}",
                        ty.scalar.rust_name(ty.scalar_bits),
                        src_ty.rust_name()
                    );
                    let src_ty = src_ty.rust();
                    let op = match (src_scalar, ty.scalar_bits) {
                        (ScalarType::Unsigned, 32) => U32_TO_F32,
                        (ScalarType::Int, 32) => I32_TO_F32,
                        (ScalarType::Unsigned, 64) => U64_TO_F64,
                        (ScalarType::Int, 64) => I64_TO_F64,
                        _ => unreachable!(),
                    };
                    let doc = op.format_docstring(TyFlavor::VecImpl);
                    conditional_impls.push(quote! {
                        impl<S: Simd> SimdCvtFloat<#src_ty<S>> for #name<S> {
                            #[doc = #doc]
                            #[inline(always)]
                            fn float_from(x: #src_ty<S>) -> Self {
                                x.simd.#method(x)
                            }
                        }
                    });
                }
            }
            ScalarType::Int | ScalarType::Unsigned if matches!(ty.scalar_bits, 32 | 64) => {
                let src_ty = ty.cast(ScalarType::Float);
                let method = format_ident!(
                    "cvt_{}_{}",
                    ty.scalar.rust_name(ty.scalar_bits),
                    src_ty.rust_name()
                );
                let op = match (ty.scalar, ty.scalar_bits) {
                    (ScalarType::Unsigned, 32) => F32_TO_U32,
                    (ScalarType::Int, 32) => F32_TO_I32,
                    (ScalarType::Unsigned, 64) => F64_TO_U64,
                    (ScalarType::Int, 64) => F64_TO_I64,
                    _ => unreachable!(),
                };
                let doc = op.format_docstring(TyFlavor::VecImpl);
                let method_precise = format_ident!(
                    "cvt_{}_precise_{}",
                    ty.scalar.rust_name(ty.scalar_bits),
                    src_ty.rust_name()
                );
                let op_precise = match (ty.scalar, ty.scalar_bits) {
                    (ScalarType::Unsigned, 32) => F32_TO_U32_PRECISE,
                    (ScalarType::Int, 32) => F32_TO_I32_PRECISE,
                    (ScalarType::Unsigned, 64) => F64_TO_U64_PRECISE,
                    (ScalarType::Int, 64) => F64_TO_I64_PRECISE,
                    _ => unreachable!(),
                };
                let doc_precise = op_precise.format_docstring(TyFlavor::VecImpl);
                let src_ty = src_ty.rust();
                conditional_impls.push(quote! {
                    impl<S: Simd> SimdCvtTruncate<#src_ty<S>> for #name<S> {
                        #[doc = #doc]
                        #[inline(always)]
                        fn truncate_from(x: #src_ty<S>) -> Self {
                            x.simd.#method(x)
                        }
                        #[doc = #doc_precise]
                        #[inline(always)]
                        fn truncate_from_precise(x: #src_ty<S>) -> Self {
                            x.simd.#method_precise(x)
                        }
                    }
                });
            }
            _ => {}
        }
        if let Some(widened_ty) = ty.widened() {
            let widened_ty = widened_ty.rust();
            let method = generic_op_name("widen", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> SimdWiden<S> for #name<S> {
                    type Widened = #widened_ty<S>;

                    #[inline(always)]
                    fn widen(self) -> (Self::Widened, Self::Widened) {
                        self.simd.#method(self)
                    }
                }
            });
        }
        if ty.widened().is_some() && matches!(ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
            let mul = generic_op_name("widening_mul", ty);
            let add = generic_op_name("widening_add", ty);
            let pairwise_add = generic_op_name("pairwise_widening_add", ty);
            let dot = generic_op_name("pairwise_dot_product", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> SimdIntWiden<S> for #name<S> {
                    #[inline(always)]
                    fn widening_mul(self, rhs: impl SimdInto<Self, S>) -> (Self::Widened, Self::Widened) {
                        self.simd.#mul(self, rhs.simd_into(self.simd))
                    }

                    #[inline(always)]
                    fn widening_add(self, rhs: impl SimdInto<Self, S>) -> (Self::Widened, Self::Widened) {
                        self.simd.#add(self, rhs.simd_into(self.simd))
                    }

                    #[inline(always)]
                    fn pairwise_widening_add(self) -> Self::Widened {
                        self.simd.#pairwise_add(self)
                    }

                    #[inline(always)]
                    fn pairwise_dot_product(self, rhs: impl SimdInto<Self, S>) -> Self::Widened {
                        self.simd.#dot(self, rhs.simd_into(self.simd))
                    }
                }
            });
        }
        if let Some(narrowed_ty) = ty.narrowed() {
            let narrowed_ty = narrowed_ty.rust();
            let narrow = generic_op_name("narrow", ty);
            let saturating_narrow = generic_op_name("saturating_narrow", ty);
            let relaxed_narrow = generic_op_name("relaxed_narrow", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> SimdNarrow<S> for #name<S> {
                    type Narrowed = #narrowed_ty<S>;

                    #[inline(always)]
                    fn narrow(self, high: Self) -> Self::Narrowed {
                        self.simd.#narrow(self, high)
                    }

                    #[inline(always)]
                    fn saturating_narrow(self, high: Self) -> Self::Narrowed {
                        self.simd.#saturating_narrow(self, high)
                    }

                    #[inline(always)]
                    fn relaxed_narrow(self, high: Self) -> Self::Narrowed {
                        self.simd.#relaxed_narrow(self, high)
                    }
                }
            });
        }
        if let Some(half_ty) = ty.split_operand() {
            let half_ty_rust = half_ty.rust();
            let split_method = generic_op_name("split", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> crate::SimdSplit<S> for #name<S> {
                    type Split = #half_ty_rust<S>;

                    #[inline(always)]
                    fn split(self) -> (Self::Split, Self::Split) {
                        self.simd.#split_method(self)
                    }
                }
            });
        }
        if let Some(combined_ty) = ty.combine_operand() {
            let combined_ty_rust = combined_ty.rust();
            let combine_method = generic_op_name("combine", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> crate::SimdCombine<S> for #name<S> {
                    type Combined = #combined_ty_rust<S>;

                    #[inline(always)]
                    fn combine(self, rhs: impl SimdInto<Self, S>) -> Self::Combined {
                        self.simd.#combine_method(self, rhs.simd_into(self.simd))
                    }
                }
            });
        }
        if ty.n_bits() == 128 {
            let four_interleaved_len = Literal::usize_unsuffixed(ty.len * 4);
            let load_four_interleaved = generic_op_name("load_four_interleaved", ty);
            let store_four_interleaved = generic_op_name("store_four_interleaved", ty);
            conditional_impls.push(quote! {
                impl<S: Simd> SimdInterleaved<S> for #name<S> {
                    #[inline(always)]
                    fn load_four_interleaved(
                        simd: S,
                        src: &[Self::Element],
                    ) -> [Self; 4] {
                        let src: &[#rust_scalar; #four_interleaved_len] = src.try_into().unwrap();
                        simd.#load_four_interleaved(src)
                    }

                    #[inline(always)]
                    fn store_four_interleaved(
                        vectors: [Self; 4],
                        dest: &mut [Self::Element],
                    ) {
                        let dest: &mut [#rust_scalar; #four_interleaved_len] =
                            dest.try_into().unwrap();
                        vectors[0].simd.#store_four_interleaved(vectors, dest);
                    }
                }
            });
        }
        // There are architecture-specific "load" intrinsics, but they can actually be *worse* for performance. If they
        // lower to LLVM intrinsics, they will likely not be optimized until much later in the pipeline (if at all),
        // resulting in substantially worse codegen. See https://github.com/linebender/fearless_simd/pull/185.
        result.extend(quote! {
            #[doc = #doc]
            #[derive(Clone, Copy)]
            #[repr(C, align(#align_lit))]
            pub struct #name<S: Simd> {
                pub(crate) val: S::#name,
                pub simd: S,
            }

            impl<S: Simd> Seal for #name<S> {}

            impl<S: Simd> SimdFrom<[#rust_scalar; #len], S> for #name<S> {
                #[inline(always)]
                fn simd_from(simd: S, val: [#rust_scalar; #len]) -> Self {
                    Self {
                        val: crate::transmute::checked_transmute_copy(&val),
                        simd,
                    }
                }
            }

            impl<S: Simd> From<#name<S>> for [#rust_scalar; #len] {
                #[inline(always)]
                fn from(value: #name<S>) -> Self {
                    crate::transmute::checked_transmute_copy(&value.val)
                }
            }

            impl<S: Simd> core::ops::Deref for #name<S> {
                type Target = [#rust_scalar; #len];
                #[inline(always)]
                fn deref(&self) -> &Self::Target {
                    crate::transmute::checked_cast_ref(&self.val)
                }
            }

            impl<S: Simd> core::ops::DerefMut for #name<S> {
                #[inline(always)]
                fn deref_mut(&mut self) -> &mut Self::Target {
                    crate::transmute::checked_cast_mut(&mut self.val)
                }
            }

            impl<S: Simd + core::fmt::Debug> core::fmt::Debug for #name<S> {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    crate::support::simd_debug_impl(f, #name_str, &self.simd, self.as_array())
                }
            }

            #scalar_impl

            impl<S: Simd> Select<#name<S>> for #mask<S> {
                #[inline(always)]
                fn select(self, if_true: #name<S>, if_false: #name<S>) -> #name<S> {
                    self.simd.#select(self, if_true, if_false)
                }
            }

            impl<S: Simd> Bytes for #name<S> {
                type Bytes = #bytes<S>;

                #[inline(always)]
                fn to_bytes(self) -> Self::Bytes {
                    #bytes {
                        val: crate::transmute::checked_transmute_copy(&self.val),
                        simd: self.simd,
                    }
                }

                #[inline(always)]
                fn from_bytes(value: Self::Bytes) -> Self {
                    Self {
                        val: crate::transmute::checked_transmute_copy(&value.val),
                        simd: value.simd,
                    }
                }
            }

            #impl_block

            #( #conditional_impls )*
        });
    }
    result
}

fn mask_widen_narrow_impls(ty: &VecType) -> TokenStream {
    let name = ty.rust();
    let widen = ty.widened().map(|target| {
        let target = target.rust();
        let method = generic_op_name("widen", ty);
        quote! {
            impl<S: Simd> MaskWiden<S> for #name<S> {
                type Widened = #target<S>;

                #[inline(always)]
                fn widen(self) -> (Self::Widened, Self::Widened) {
                    self.simd.#method(self)
                }
            }
        }
    });
    let narrow = ty.narrowed().map(|target| {
        let target = target.rust();
        let method = generic_op_name("narrow", ty);
        quote! {
            impl<S: Simd> MaskNarrow<S> for #name<S> {
                type Narrowed = #target<S>;

                #[inline(always)]
                fn narrow(self, high: Self) -> Self::Narrowed {
                    self.simd.#method(self, high)
                }
            }
        }
    });
    quote! { #widen #narrow }
}

fn mask_from_impls(ty: &VecType) -> TokenStream {
    let name = ty.rust();

    let mut impls = Vec::new();
    for from_ty in simd_mask_types().filter(|t| t.len == ty.len) {
        if from_ty == ty {
            continue; // skip reflexive
        }

        let from_name = from_ty.rust();
        let cast_op = format_ident!("cast_{}_to_{}", from_ty.rust_name(), ty.rust_name());
        let docs = generic_mask_doc(from_ty, ty);

        impls.push(quote! {
            impl<S: Simd> From<#from_name<S>> for #name<S> {
                #docs
                #[inline(always)]
                fn from(value: #from_name<S>) -> Self {
                    value.simd.#cast_op(value)
                }
            }
        });
    }

    quote! { #(#impls)* }
}

fn simd_mask_impl(ty: &VecType) -> TokenStream {
    let name = ty.rust();
    let int_ty = ty.cast(ScalarType::Int);
    let int_ty_name = int_ty.rust();
    let scalar = ty.scalar.rust(ty.scalar_bits);
    let len = Literal::usize_unsuffixed(ty.len);
    let splat = generic_op_name("splat", ty);
    let from_bitmask_op = generic_op_name("from_bitmask", ty);
    let to_bitmask_op = generic_op_name("to_bitmask", ty);
    let from_vector_op = generic_op_name("from_vector", ty);
    let to_vector_op = generic_op_name("to_vector", ty);
    let set_op = generic_op_name("set", ty);
    let mut methods = vec![];
    for op in vec_trait_ops_for(ty.scalar) {
        let Op { sig, method, .. } = op;
        let trait_method = generic_op_name(method, ty);
        let method_sig = if matches!(sig, OpSig::Compare) {
            let method = format_ident!("{method}");
            Some(quote! { fn #method(self, rhs: impl SimdInto<Self, S>) -> Self })
        } else {
            op.vec_trait_method_sig()
        };
        if let Some(method_sig) = method_sig {
            let call = if matches!(sig, OpSig::RotateElements { .. }) {
                quote! { self.simd.#trait_method::<OFFSET>(self) }
            } else {
                let call_args = sig
                    .forwarding_call_args(op.vec_trait_arg_names())
                    .expect("this method can be forwarded to a specific Simd function");
                quote! { self.simd.#trait_method(#call_args) }
            };
            methods.push(quote! {
                #[inline(always)]
                #method_sig {
                    #call
                }
            });
        }
    }

    quote! {
        impl<S: Simd> SimdMask<S> for #name<S> {
            type Element = #scalar;
            type Ints = #int_ty_name<S>;
            const LEN: usize = #len;

            #[inline(always)]
            fn splat(simd: S, val: bool) -> Self {
                simd.#splat(val)
            }

            #[inline(always)]
            fn from_bitmask(simd: S, bits: u64) -> Self {
                simd.#from_bitmask_op(bits)
            }

            #[inline(always)]
            fn to_bitmask(self) -> u64 {
                self.simd.#to_bitmask_op(self)
            }

            #[inline(always)]
            fn from_vector(vector: Self::Ints) -> Self {
                vector.token().#from_vector_op(vector)
            }

            #[inline(always)]
            fn to_vector(self) -> Self::Ints {
                self.simd.#to_vector_op(self)
            }

            #[inline(always)]
            fn set(&mut self, index: usize, value: bool) {
                self.simd.#set_op(self, index, value);
            }

            #[inline(always)]
            fn from_slice(simd: S, slice: &[#scalar]) -> Self {
                let slice: &[#scalar; #len] = slice.try_into().unwrap();
                Self::simd_from(simd, *slice)
            }

            #[inline(always)]
            fn store_slice(&self, slice: &mut [#scalar]) {
                let slice: &mut [#scalar; #len] = slice.try_into().unwrap();
                *slice = (*self).into();
            }

            #( #methods )*
        }
    }
}

fn simd_vec_impl(ty: &VecType) -> TokenStream {
    let name = ty.rust();
    let scalar = ty.scalar.rust(ty.scalar_bits);
    let byte_vector = ty.bytes_ty().rust();
    let len = Literal::usize_unsuffixed(ty.len);
    let from_fn_items = unrolled_array(ty.len, |idx| quote! { f(#idx) });
    let splat = generic_op_name("splat", ty);
    let mut base_methods = vec![];
    for op in base_trait_ops() {
        let Op { sig, method, .. } = op;
        if matches!(sig, OpSig::Splat) {
            continue;
        }
        let Some(call_args) = sig.forwarding_call_args(op.vec_trait_arg_names()) else {
            continue;
        };
        // Integer min/max have no precision-related edge cases, so the precise
        // variants deliberately forward to the regular backend operations.
        let backend_method = if matches!(ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
            match method {
                "min_precise" => "min",
                "max_precise" => "max",
                "reduce_min_precise" => "reduce_min",
                "reduce_max_precise" => "reduce_max",
                _ => method,
            }
        } else {
            method
        };
        let trait_method = generic_op_name(backend_method, ty);
        let method_sig = op
            .vec_trait_method_sig()
            .expect("base trait operation must have a vector method signature");
        base_methods.push(quote! {
            #[inline(always)]
            #method_sig {
                self.simd.#trait_method(#call_args)
            }
        });
    }

    let mask_ty = ty.mask_ty().rust();
    let block_ty = ty.block_ty().rust();
    let uints = ty.cast(ScalarType::Unsigned).rust();
    let block_splat_body = match ty.n_bits() {
        128 => quote! {
            block
        },
        256 => {
            let n2 = ty.len / 2;
            let combine = generic_op_name("combine", &VecType::new(ty.scalar, ty.scalar_bits, n2));
            quote! {
                block.simd.#combine(block, block)
            }
        }
        512 => {
            let n2 = ty.len / 2;
            let combine2 = generic_op_name("combine", &VecType::new(ty.scalar, ty.scalar_bits, n2));
            let n4 = ty.len / 4;
            let combine4 = generic_op_name("combine", &VecType::new(ty.scalar, ty.scalar_bits, n4));
            quote! {
                let block2 = block.simd.#combine4(block, block);
                block2.simd.#combine2(block2, block2)
            }
        }
        _ => unreachable!(),
    };
    let slide_op = generic_op_name("slide", ty);
    let slide_blockwise_op = generic_op_name("slide_within_blocks", ty);
    let swizzle_dyn_within_blocks_op = generic_op_name("swizzle_dyn_within_blocks", ty);
    let swizzle_dyn_op = generic_op_name("swizzle_dyn", ty);
    let swizzle_dyn_precise_op = generic_op_name("swizzle_dyn_precise", ty);
    let shuffle_dyn_op = generic_op_name("shuffle_dyn", ty);
    let shuffle_dyn_precise_op = generic_op_name("shuffle_dyn_precise", ty);

    let scalar_impl = simd_vec_scalar_type_impl(ty);

    quote! {
        impl<S: Simd> SimdBase<S> for #name<S> {
            type Element = #scalar;
            type ByteVector = #byte_vector<S>;
            type Uints = #uints<S>;
            const LEN: usize = #len;
            type Mask = #mask_ty<S>;
            type Block = #block_ty<S>;
            type Array = [#scalar; #len];

            #[inline(always)]
            fn as_slice(&self) -> &[#scalar] {
                self.as_array().as_slice()
            }

            #[inline(always)]
            fn as_mut_slice(&mut self) -> &mut [#scalar] {
                self.as_mut_array().as_mut_slice()
            }

            #[inline(always)]
            fn from_slice(simd: S, slice: &[#scalar]) -> Self {
                Self::load_array_ref(simd, slice.try_into().unwrap())
            }

            #[inline(always)]
            fn store_slice(&self, slice: &mut [#scalar]) {
                (*self).store_array(slice.try_into().unwrap());
            }

            #[inline(always)]
            fn splat(simd: S, val: #scalar) -> Self {
                simd.#splat(val)
            }

            #[inline(always)]
            fn block_splat(block: Self::Block) -> Self {
                #block_splat_body
            }

            #[inline(always)]
            fn from_fn(simd: S, mut f: impl FnMut(usize) -> #scalar) -> Self {
                Self::load_array(simd, #from_fn_items)
            }

            #[inline(always)]
            fn slide<const SHIFT: usize>(self, rhs: impl SimdInto<Self, S>) -> Self {
                self.simd.#slide_op::<SHIFT>(self, rhs.simd_into(self.simd))
            }

            #[inline(always)]
            fn slide_within_blocks<const SHIFT: usize>(self, rhs: impl SimdInto<Self, S>) -> Self {
                self.simd.#slide_blockwise_op::<SHIFT>(self, rhs.simd_into(self.simd))
            }

            #[inline(always)]
            fn swizzle_dyn_within_blocks(self, indices: impl SimdInto<Self::Bytes, S>) -> Self {
                self.simd.#swizzle_dyn_within_blocks_op(self, indices.simd_into(self.simd))
            }

            #[inline(always)]
            fn swizzle_dyn(self, indices: impl SimdInto<Self::Bytes, S>) -> Self {
                self.simd.#swizzle_dyn_op(self, indices.simd_into(self.simd))
            }

            #[inline(always)]
            fn swizzle_dyn_precise(self, indices: impl SimdInto<Self::Bytes, S>) -> Self {
                self.simd.#swizzle_dyn_precise_op(self, indices.simd_into(self.simd))
            }

            #[inline(always)]
            fn shuffle_dyn(self, indices: impl SimdInto<Self::Uints, S>) -> Self {
                self.simd.#shuffle_dyn_op(self, indices.simd_into(self.simd))
            }

            #[inline(always)]
            fn shuffle_dyn_precise(self, indices: impl SimdInto<Self::Uints, S>) -> Self {
                self.simd.#shuffle_dyn_precise_op(self, indices.simd_into(self.simd))
            }

            #( #base_methods )*
        }

        #scalar_impl
    }
}
fn simd_vec_scalar_type_impl(ty: &VecType) -> TokenStream {
    let name = ty.rust();
    let vec_trait = match ty.scalar {
        ScalarType::Float => "SimdFloat",
        ScalarType::Unsigned | ScalarType::Int => "SimdInt",
        ScalarType::Mask => unreachable!(),
    };
    let vec_trait_id = Ident::new(vec_trait, Span::call_site());

    let mut types = vec![];
    match ty.scalar {
        ScalarType::Float => {
            let bits = ty.cast(ScalarType::Unsigned).rust();
            types.push(quote! {
                type Bits = #bits<S>;
            });
        }
        ScalarType::Unsigned | ScalarType::Int => {
            let unsigned = ty.cast(ScalarType::Unsigned).rust();
            let signed = ty.cast(ScalarType::Int).rust();
            types.push(quote! {
                type Unsigned = #unsigned<S>;
                type Signed = #signed<S>;
            });
        }
        ScalarType::Mask => unreachable!(),
    };

    let mut methods = vec![];
    for op in vec_trait_ops_for(ty.scalar) {
        let Op { sig, method, .. } = op;
        let trait_method = generic_op_name(method, ty);
        if let Some(method_sig) = op.vec_trait_method_sig() {
            let call_args = sig
                .forwarding_call_args(op.vec_trait_arg_names())
                .expect("this method can be forwarded to a specific Simd function");
            let cfg_attr = op.cfg_attr();
            methods.push(quote! {
                #cfg_attr
                #[inline(always)]
                #method_sig {
                    self.simd.#trait_method(#call_args)
                }
            });
        }
    }

    quote! {
        impl<S: Simd> crate::#vec_trait_id<S> for #name<S> {
            #( #types )*
            #( #methods )*
        }
    }
}
