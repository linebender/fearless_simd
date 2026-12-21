// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use anyhow::{Context, anyhow};
use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};
use std::fmt::Write;

use crate::{
    generic::generic_op_name,
    types::{ScalarType, VecType},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quantifier {
    Any,
    All,
}

impl Quantifier {
    /// The element-wise op that combines two mask halves such that reducing the result is
    /// equivalent to reducing each half and combining the booleans.
    pub(crate) fn mask_combine_op(&self, condition: bool) -> &'static str {
        if (*self == Self::Any) == condition {
            "or"
        } else {
            "and"
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlideGranularity {
    WithinBlocks,
    AcrossBlocks,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementDirection {
    Left,
    Right,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NarrowingMode {
    Wrap,
    Saturate,
    Relaxed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SaturatingOp {
    Add,
    Sub,
}

#[derive(Clone, Copy)]
pub(crate) enum OpSig {
    /// Takes a single scalar argument, and returns the corresponding vector type.
    /// Mask splats take a boolean and convert it to the backend's mask representation.
    Splat,
    /// Takes a single argument of the vector type, and returns that same vector type.
    Unary,
    /// Takes two argument of the vector type, and returns that same vector type.
    Binary,
    /// Takes one numeric vector and reduces its elements to a scalar using the named
    /// element-wise operation.
    Reduce { lane_op: &'static str },
    /// Takes three argument of the vector type, and returns that same vector type.
    Ternary,
    /// Takes two argument of the vector type, and returns the corresponding mask type.
    Compare,
    /// Takes a single argument of the vector type, which must be a mask type, and two elements of another vector type
    /// of the same scalar width and length. Returns that latter vector type.
    Select,
    /// Takes two arguments of a vector type, and returns a vector type that's twice as wide.
    Combine { combined_ty: VecType },
    /// Takes a single argument of a vector type, and returns a tuple of two vector types that are each half as wide.
    Split { half_ty: VecType },
    /// Takes two arguments of a vector type, and returns that same vector type.
    Zip { select_low: bool },
    /// Takes two arguments of a vector type, and returns that same vector type.
    Unzip { select_even: bool },
    /// Takes two arguments of a vector type, and returns a tuple of two vectors of the same type.
    /// This is equivalent to calling `zip_low` and `zip_high` and returning both results.
    Interleave,
    /// Takes two arguments of a vector type, and returns a tuple of two vectors of the same type.
    /// This is equivalent to calling `unzip_low` and `unzip_high` and returning both results.
    /// This is the inverse of `Interleave`.
    Deinterleave,
    /// Takes two arguments of a vector type, plus a const generic shift amount, and returns that same vector type.
    Slide { granularity: SlideGranularity },
    /// Takes a mask and a const generic offset, and rotates its logical lanes.
    RotateElements { direction: ElementDirection },
    /// Takes a vector and a same-width byte-index vector, and returns the original vector type with its bytes
    /// dynamically swizzled within each 128-bit block.
    SwizzleDynWithinBlocks,
    /// Takes a vector and a same-width byte-index vector, and returns the original vector type with its bytes
    /// dynamically swizzled across the whole vector. Out-of-range indices produce implementation-defined bytes.
    SwizzleDyn,
    /// Takes a vector and a same-width byte-index vector, and returns the original vector type with its bytes
    /// dynamically swizzled across the whole vector. Out-of-range indices produce zero.
    SwizzleDynPrecise,
    /// Takes two vectors and a same-width byte-index vector, and returns the original vector type with its bytes
    /// dynamically selected from the concatenation of both vectors. Out-of-range indices produce
    /// implementation-defined bytes.
    ConcatSwizzleDyn,
    /// Takes two vectors and a same-width byte-index vector, and returns the original vector type with its bytes
    /// dynamically selected from the concatenation of both vectors. Out-of-range indices produce zero.
    ConcatSwizzleDynPrecise,
    /// Takes a vector, a same-width lane selector, and optionally a merge vector.
    ///
    /// When `bitmask` is true the selector is a compact `u64` bitmask; otherwise it is the
    /// native mask type.
    Compress { merge: bool, bitmask: bool },
    /// Takes a vector, a same-width lane selector, and optionally a merge vector.
    ///
    /// When `bitmask` is true the selector is a compact `u64` bitmask; otherwise it is the
    /// native mask type.
    Expand { merge: bool, bitmask: bool },
    /// Takes a single argument of the source vector type, and returns a vector type of the target scalar type and the
    /// same length.
    Cvt {
        target_ty: ScalarType,
        scalar_bits: usize,
        precise: bool,
    },
    /// Widens every lane, returning the lower and upper halves as two same-width vectors.
    Widen { target_ty: VecType },
    /// Applies binary integer arithmetic with twice-wide lanes, returning lower and upper halves.
    WideningBinary { target_ty: VecType },
    /// Sums adjacent lanes exactly into one vector with twice-wide lanes.
    PairwiseWideningAdd { target_ty: VecType },
    /// Multiplies corresponding lanes and sums adjacent products into one widened vector.
    PairwiseDotProduct { target_ty: VecType },
    /// Narrows two vectors and concatenates them into one same-width vector.
    Narrow {
        target_ty: VecType,
        mode: NarrowingMode,
    },
    /// Takes an argument of a vector type and another u32 argument (the shift amount), and returns that same vector
    /// type.
    Shift,
    /// Takes an argument of a mask vector type, and returns a boolean.
    MaskReduce {
        quantifier: Quantifier,
        condition: bool,
    },
    /// Takes a compact bitmask and returns its mask vector representation.
    MaskFromBitmask,
    /// Takes a mask vector type and returns its compact bitmask representation.
    MaskToBitmask,
    /// Takes an integer vector type and converts it to the corresponding mask vector type.
    MaskFromVector,
    /// Takes a mask vector type and converts it to the corresponding integer vector type.
    MaskToVector,
    /// Takes a mutable mask vector, a lane index, and a boolean, and updates the lane in place.
    MaskSet,
    /// Takes a single argument of the vector type, and returns the associated mask type.
    UnaryClassify,
    /// Takes an argument of an array of a certain scalar type, with the length (`block_size` * `block_count`) / [scalar
    /// type's byte size]. Returns `block_count` vectors whose width is `block_size`.
    ///
    /// First argument is the base block size (i.e. 128), second argument is how many blocks. For example,
    /// `LoadInterleaved(128, 4)` would correspond to the NEON instructions `vld4q_f32`, while `LoadInterleaved(64, 4)`
    /// would correspond to `vld4_f32`.
    LoadInterleaved { block_size: u16, block_count: u16 },
    /// The inverse of [`OpSig::LoadInterleaved`]. Takes `block_count` vectors whose width is `block_size` and a mutable
    /// reference to a scalar array with the length (`block_size` * `block_count`) / [scalar type's byte size], and
    /// returns nothing.
    StoreInterleaved { block_size: u16, block_count: u16 },
}

/// Where this operation is defined, and how it is called.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpKind {
    /// This operation is implemented as a `core::ops` overloaded operation (e.g. `core::ops::Add`).
    Overloaded(CoreOpTrait),
    /// This operation is a method on the `SimdBase` type.
    BaseTraitMethod,
    /// This operation is a method on `SimdBase` and `Simd`, implemented only as a default on
    /// `Simd`. Backends inherit the default instead of emitting a method.
    TraitDefaultMethod,
    /// This operation is a method on the `SimdInt`, `SimdFloat`, or `SimdMask` type.
    VecTraitMethod,
    /// This operation is a method on its own bespoke trait.
    OwnTrait,
    /// This operation is only available as a method on the `Simd` trait.
    AssociatedOnly,
}

#[derive(Clone, Copy)]
pub(crate) struct Op {
    /// The method name. Used for the `Simd` trait's implementation of this method, with the specific vector type
    /// suffixed.
    pub(crate) method: &'static str,
    /// Where the operation is defined.
    pub(crate) kind: OpKind,
    /// The method signature.
    pub(crate) sig: OpSig,
    /// The documentation string for this method. Basic templating facilities are available: currently `{arg0}`,
    /// `{arg1}`, etc. correspond to the argument names, which are different between the `Simd` trait methods and the
    /// ones defined on the vector types themselves (for instance, the first argument is always `self` in the latter).
    pub(crate) doc: &'static str,
    /// Custom argument names for the vector trait method (e.g. `SimdBase::clamp`). The first name is typically `self`.
    custom_vec_trait_arg_names: Option<&'static [&'static str]>,
    /// Whether some backend implements this operation with scalar floating-point functions that are only available
    /// through `std` or `libm`. Such operations are not available unless one of those features is enabled.
    requires_float_math: bool,
}

struct SimdTraitSigParts {
    const_params: TokenStream,
    const_args: TokenStream,
    arg_names: Vec<Ident>,
    arg_tys: Vec<TokenStream>,
    ret: TokenStream,
}

impl SimdTraitSigParts {
    fn arg_decls(&self) -> Vec<TokenStream> {
        self.arg_names
            .iter()
            .zip(&self.arg_tys)
            .map(|(name, ty)| quote! { #name: #ty })
            .collect()
    }
}

impl Op {
    const fn new(method: &'static str, kind: OpKind, sig: OpSig, doc: &'static str) -> Self {
        Self {
            method,
            kind,
            sig,
            doc,
            custom_vec_trait_arg_names: None,
            requires_float_math: false,
        }
    }
    const fn with_custom_vec_trait_arg_names(mut self, names: &'static [&'static str]) -> Self {
        self.custom_vec_trait_arg_names = Some(names);
        self
    }
    const fn with_float_math(mut self) -> Self {
        self.requires_float_math = true;
        self
    }

    /// The `cfg` attribute that gates this operation's generated items, if any.
    pub(crate) fn cfg_attr(&self) -> TokenStream {
        if self.requires_float_math {
            quote! { #[cfg(any(feature = "std", feature = "libm"))] }
        } else {
            TokenStream::new()
        }
    }

    pub(crate) fn doc_alias(&self) -> Option<&'static str> {
        match self.method {
            "load_four_interleaved" => Some("load_interleaved"),
            "store_four_interleaved" => Some("store_interleaved"),
            _ => None,
        }
    }

    /// Return the comparison with equivalent semantics when its arguments are reversed.
    pub(crate) fn reversed_compare_method(&self) -> Option<&'static str> {
        match self.method {
            "simd_gt" => Some("simd_lt"),
            "simd_ge" => Some("simd_le"),
            _ => None,
        }
    }

    pub(crate) fn simd_trait_method_sig(&self, vec_ty: &VecType) -> TokenStream {
        let method_ident = generic_op_name(self.method, vec_ty);
        let sig = self.simd_trait_sig_parts(vec_ty, quote! { Self });
        let const_params = &sig.const_params;
        let arg_decls = sig.arg_decls();
        let ret = &sig.ret;

        quote! {
            fn #method_ident #const_params(self #(, #arg_decls)*) -> #ret
        }
    }

    /// Generate a `Simd` trait method that delegates its body to a local `kernel!` function.
    ///
    /// The generated method keeps the trait signature using `Self`, while the local kernel uses
    /// the concrete SIMD token type required by `kernel!`. The method's const parameters are
    /// forwarded to the kernel.
    pub(crate) fn simd_trait_kernel_method(
        &self,
        level: Ident,
        vec_ty: &VecType,
        body: impl FnOnce(&Ident) -> TokenStream,
    ) -> TokenStream {
        let method_sig = self.simd_trait_method_sig(vec_ty);
        let token = Ident::new("token", Span::call_site());
        let kernel_body = body(&token);
        let sig = self.simd_trait_sig_parts(vec_ty, quote! { #level });
        let const_params = &sig.const_params;
        let const_args = &sig.const_args;
        let arg_decls = sig.arg_decls();
        let call_args = &sig.arg_names;
        let ret = &sig.ret;
        let kernel_call = if matches!(self.sig, OpSig::StoreInterleaved { .. }) {
            quote! { kernel #const_args(self #(, #call_args)*); }
        } else {
            quote! { kernel #const_args(self #(, #call_args)*) }
        };

        quote! {
            #method_sig {
                crate::kernel!(
                    #[inline(always)]
                    fn kernel #const_params(#token: #level #(, #arg_decls)*) -> #ret {
                        #kernel_body
                    }
                );

                #kernel_call
            }
        }
    }

    fn simd_trait_sig_parts(&self, vec_ty: &VecType, simd_ty: TokenStream) -> SimdTraitSigParts {
        let ty = vec_ty.rust();
        let arg_names = self
            .sig
            .simd_trait_arg_names()
            .iter()
            .map(|n| Ident::new(n, Span::call_site()))
            .collect::<Vec<_>>();
        let vec = quote! { #ty<#simd_ty> };
        let (const_params, const_args) = match self.sig {
            OpSig::Slide { .. } => (quote! { <const SHIFT: usize> }, quote! { ::<SHIFT> }),
            OpSig::RotateElements { .. } => {
                (quote! { <const OFFSET: usize> }, quote! { ::<OFFSET> })
            }
            _ => (TokenStream::new(), TokenStream::new()),
        };

        let (arg_tys, ret) = match &self.sig {
            OpSig::Splat => {
                let arg_ty = splat_arg_ty(vec_ty);
                (vec![arg_ty], vec)
            }
            OpSig::LoadInterleaved {
                block_size,
                block_count,
            } => {
                let arg_ty = load_interleaved_arg_ty(*block_size, *block_count, vec_ty);
                let block_count = *block_count as usize;
                (vec![arg_ty], quote! { [#vec; #block_count] })
            }
            OpSig::StoreInterleaved {
                block_size,
                block_count,
            } => {
                let arg_ty = store_interleaved_arg_ty(*block_size, *block_count, vec_ty);
                let block_count = *block_count as usize;
                (vec![quote! { [#vec; #block_count] }, arg_ty], quote! { () })
            }
            OpSig::Compare => {
                let result = vec_ty.mask_ty().rust();
                (vec![vec.clone(), vec.clone()], quote! { #result<#simd_ty> })
            }
            OpSig::Split { half_ty } => {
                let result = half_ty.rust();
                (vec![vec], quote! { (#result<#simd_ty>, #result<#simd_ty>) })
            }
            OpSig::Combine { combined_ty } => {
                let result = combined_ty.rust();
                (vec![vec.clone(), vec], quote! { #result<#simd_ty> })
            }
            OpSig::Unary => (vec![vec.clone()], vec),
            OpSig::Reduce { .. } => {
                let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
                (vec![vec], scalar)
            }
            OpSig::Binary | OpSig::Zip { .. } | OpSig::Unzip { .. } => {
                (vec![vec.clone(), vec.clone()], vec)
            }
            OpSig::Interleave | OpSig::Deinterleave => {
                (vec![vec.clone(), vec.clone()], quote! { (#vec, #vec) })
            }
            OpSig::Slide { .. } => (vec![vec.clone(), vec.clone()], vec),
            OpSig::RotateElements { .. } => (vec![vec.clone()], vec),
            OpSig::SwizzleDynWithinBlocks | OpSig::SwizzleDyn | OpSig::SwizzleDynPrecise => {
                let bytes_ty = vec_ty.bytes_ty().rust();
                (vec![vec.clone(), quote! { #bytes_ty<#simd_ty> }], vec)
            }
            OpSig::ConcatSwizzleDyn | OpSig::ConcatSwizzleDynPrecise => {
                let bytes_ty = vec_ty.bytes_ty().rust();
                (
                    vec![vec.clone(), vec.clone(), quote! { #bytes_ty<#simd_ty> }],
                    vec,
                )
            }
            OpSig::Compress {
                merge: false,
                bitmask,
            }
            | OpSig::Expand {
                merge: false,
                bitmask,
            } => {
                let mask = if *bitmask {
                    quote! { u64 }
                } else {
                    let mask = vec_ty.mask_ty().rust();
                    quote! { #mask<#simd_ty> }
                };
                (vec![vec.clone(), mask], vec)
            }
            OpSig::Compress {
                merge: true,
                bitmask,
            }
            | OpSig::Expand {
                merge: true,
                bitmask,
            } => {
                let mask = if *bitmask {
                    quote! { u64 }
                } else {
                    let mask = vec_ty.mask_ty().rust();
                    quote! { #mask<#simd_ty> }
                };
                (vec![vec.clone(), mask, vec.clone()], vec)
            }
            OpSig::Cvt {
                target_ty,
                scalar_bits,
                ..
            } => {
                let result = vec_ty.reinterpret(*target_ty, *scalar_bits).rust();
                (vec![vec], quote! { #result<#simd_ty> })
            }
            OpSig::Widen { target_ty } => {
                let result = target_ty.rust();
                (vec![vec], quote! { (#result<#simd_ty>, #result<#simd_ty>) })
            }
            OpSig::WideningBinary { target_ty } => {
                let result = target_ty.rust();
                (
                    vec![vec.clone(), vec],
                    quote! { (#result<#simd_ty>, #result<#simd_ty>) },
                )
            }
            OpSig::PairwiseWideningAdd { target_ty } => {
                let result = target_ty.rust();
                (vec![vec], quote! { #result<#simd_ty> })
            }
            OpSig::PairwiseDotProduct { target_ty } | OpSig::Narrow { target_ty, .. } => {
                let result = target_ty.rust();
                (vec![vec.clone(), vec], quote! { #result<#simd_ty> })
            }
            OpSig::MaskReduce { .. } => (vec![vec], quote! { bool }),
            OpSig::MaskFromBitmask => (vec![quote! { u64 }], vec),
            OpSig::MaskToBitmask => (vec![vec], quote! { u64 }),
            OpSig::MaskFromVector => {
                let ints_ty = vec_ty.cast(ScalarType::Int).rust();
                (vec![quote! { #ints_ty<#simd_ty> }], vec)
            }
            OpSig::MaskToVector => {
                let ints_ty = vec_ty.cast(ScalarType::Int).rust();
                (vec![vec], quote! { #ints_ty<#simd_ty> })
            }
            OpSig::MaskSet => (
                vec![quote! { &mut #vec }, quote! { usize }, quote! { bool }],
                quote! { () },
            ),
            OpSig::UnaryClassify => {
                let result = vec_ty.mask_ty().rust();
                (vec![vec], quote! { #result<#simd_ty> })
            }
            OpSig::Shift => (vec![vec.clone(), quote! { u32 }], vec),
            OpSig::Ternary => (vec![vec.clone(), vec.clone(), vec.clone()], vec),
            OpSig::Select => {
                let mask_ty = vec_ty.mask_ty().rust();
                (
                    vec![quote! { #mask_ty<#simd_ty> }, vec.clone(), vec.clone()],
                    vec,
                )
            }
        };

        SimdTraitSigParts {
            const_params,
            const_args,
            arg_names,
            arg_tys,
            ret,
        }
    }

    pub(crate) fn vec_trait_arg_names(&self) -> &'static [&'static str] {
        let default = self.sig.default_vec_trait_arg_names();
        let names = self.custom_vec_trait_arg_names.unwrap_or(default);
        assert_eq!(
            names.len(),
            default.len(),
            "Custom vec trait arg names {names:?} have the wrong number of arguments"
        );
        names
    }
    pub(crate) fn vec_trait_method_sig(&self) -> Option<TokenStream> {
        let arg_names = self
            .vec_trait_arg_names()
            .iter()
            .map(|n| Ident::new(n, Span::call_site()))
            .collect::<Vec<_>>();
        let method_ident = Ident::new(self.method, Span::call_site());
        let sig_inner = match &self.sig {
            OpSig::Splat => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0: S, #arg1: Self::Element) -> Self }
            }
            OpSig::LoadInterleaved { .. } | OpSig::StoreInterleaved { .. } => {
                return None;
            }
            OpSig::Compress {
                merge: false,
                bitmask,
            }
            | OpSig::Expand {
                merge: false,
                bitmask,
            } => {
                if *bitmask {
                    quote! { (self, bits: u64) -> Self }
                } else {
                    quote! { (self, mask: Self::Mask) -> Self }
                }
            }
            OpSig::Compress {
                merge: true,
                bitmask,
            }
            | OpSig::Expand {
                merge: true,
                bitmask,
            } => {
                if *bitmask {
                    quote! { (self, bits: u64, merge: impl SimdInto<Self, S>) -> Self }
                } else {
                    quote! { (self, mask: Self::Mask, merge: impl SimdInto<Self, S>) -> Self }
                }
            }
            OpSig::MaskFromBitmask
            | OpSig::MaskToBitmask
            | OpSig::MaskFromVector
            | OpSig::MaskToVector
            | OpSig::MaskSet => return None,
            OpSig::Unary | OpSig::Cvt { .. } => {
                let arg0 = &arg_names[0];
                quote! { (#arg0) -> Self }
            }
            OpSig::Reduce { .. } => {
                let arg0 = &arg_names[0];
                quote! { (#arg0) -> Self::Element }
            }
            OpSig::MaskReduce { .. } => {
                let arg0 = &arg_names[0];
                quote! { (#arg0) -> bool }
            }
            OpSig::Binary | OpSig::Zip { .. } | OpSig::Unzip { .. } => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0, #arg1: impl SimdInto<Self, S>) -> Self }
            }
            OpSig::Interleave | OpSig::Deinterleave => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0, #arg1: impl SimdInto<Self, S>) -> (Self, Self) }
            }
            OpSig::Widen { .. }
            | OpSig::WideningBinary { .. }
            | OpSig::PairwiseWideningAdd { .. }
            | OpSig::PairwiseDotProduct { .. }
            | OpSig::Narrow { .. } => {
                return None;
            }
            OpSig::Slide { .. } => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { <const SHIFT: usize>(#arg0, #arg1: impl SimdInto<Self, S>) -> Self }
            }
            OpSig::RotateElements { .. } => {
                let arg0 = &arg_names[0];
                quote! { <const OFFSET: usize>(#arg0) -> Self }
            }
            OpSig::SwizzleDynWithinBlocks | OpSig::SwizzleDyn | OpSig::SwizzleDynPrecise => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0, #arg1: impl SimdInto<Self::Bytes, S>) -> Self }
            }
            OpSig::ConcatSwizzleDyn | OpSig::ConcatSwizzleDynPrecise => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                let arg2 = &arg_names[2];
                quote! {
                    (#arg0, #arg1: impl SimdInto<Self, S>, #arg2: impl SimdInto<Self::Bytes, S>) -> Self
                }
            }
            OpSig::Compare => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0, #arg1: impl SimdInto<Self, S>) -> Self::Mask }
            }
            OpSig::Shift => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { (#arg0, #arg1: u32) -> Self }
            }
            OpSig::Ternary => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                let arg2 = &arg_names[2];
                quote! { (#arg0, #arg1: impl SimdInto<Self, S>, #arg2: impl SimdInto<Self, S>) -> Self }
            }
            OpSig::UnaryClassify => {
                let arg0 = &arg_names[0];
                quote! { (#arg0) -> Self::Mask }
            }
            // select is currently done by trait, but maybe we'll implement for
            // masks.
            OpSig::Select => return None,
            // These signatures involve types not in the Simd trait
            OpSig::Split { .. } | OpSig::Combine { .. } => return None,
        };
        Some(quote! { fn #method_ident #sig_inner })
    }

    pub(crate) fn format_docstring(&self, flavor: TyFlavor) -> String {
        let arg_names = match flavor {
            TyFlavor::SimdTrait => self.sig.simd_trait_arg_names(),
            TyFlavor::VecImpl => self.vec_trait_arg_names(),
        };

        let interpolate_var_into = |dest: &mut String, template_var: &str| {
            if let Some(arg_num) = template_var.strip_prefix("arg") {
                let arg_num: usize = arg_num
                    .parse()
                    .with_context(|| format!("Invalid arg number: {arg_num:?}"))?;
                let arg_name = *arg_names.get(arg_num).with_context(|| {
                    format!("Arg number {arg_num} out of range (args are {arg_names:?})")
                })?;
                dest.write_str(arg_name)?;
                Ok(())
            } else {
                Err(anyhow!("Unknown template variable: {template_var:?}"))
            }
        };

        let docstring = self.doc;
        let mut remaining = self.doc;
        let mut dest = String::new();
        loop {
            let var_start = loop {
                let Some((left, right)) = remaining.split_once('{') else {
                    // no more braces = no more interpolation
                    dest.push_str(remaining);
                    break None;
                };

                dest.push_str(left);

                // variable interpolation has to start with `{` followed by a letter.
                if right
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic())
                {
                    break Some(right);
                }

                // we found a brace that isn't a variable interpolation
                dest.push('{');
                remaining = right;
            };

            let Some(var_start) = var_start else {
                break;
            };

            let Some((template_var, rest)) = var_start.split_once('}') else {
                panic!("Unmatched closing brace: {docstring:?}");
            };
            if let Err(e) = interpolate_var_into(&mut dest, template_var) {
                panic!("{e}\nIn docstring: {docstring:?}");
            }

            remaining = rest;
        }

        dest
    }
}

pub(crate) fn relaxed_narrow_method(
    op: Op,
    vec_ty: &VecType,
    target_ty: VecType,
    implementation: &'static str,
) -> TokenStream {
    assert!(
        matches!(
            op.sig,
            OpSig::Narrow {
                mode: NarrowingMode::Relaxed,
                ..
            }
        ),
        "This method only handles Relaxed mode"
    );

    let method_sig = op.simd_trait_method_sig(vec_ty);
    let implementation = generic_op_name(implementation, vec_ty);
    let bounds_assertion = relaxed_narrow_assertion(vec_ty, &target_ty);

    quote! {
        #method_sig {
            #bounds_assertion
            self.#implementation(a, b)
        }
    }
}

/// The debug-only range check shared by routed and directly lowered relaxed narrowing.
pub(crate) fn relaxed_narrow_assertion(vec_ty: &VecType, target_ty: &VecType) -> TokenStream {
    if vec_ty.scalar == ScalarType::Float {
        TokenStream::new()
    } else {
        let source_scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
        let target_scalar = target_ty.scalar.rust(target_ty.scalar_bits);
        quote! {
            debug_assert!(
                a.as_slice().iter().chain(b.as_slice()).all(|&value| {
                    value >= #target_scalar::MIN as #source_scalar
                        && value <= #target_scalar::MAX as #source_scalar
                }),
                "relaxed_narrow inputs must fit in the destination type",
            );
        }
    }
}

fn splat_arg_ty(vec_ty: &VecType) -> TokenStream {
    if vec_ty.scalar == ScalarType::Mask {
        quote! { bool }
    } else {
        vec_ty.scalar.rust(vec_ty.scalar_bits)
    }
}

const BASE_OPS: &[Op] = &[
    Op::new(
        "abs",
        OpKind::BaseTraitMethod,
        OpSig::Unary,
        "Compute the absolute value of each element.\n\n\
        Unsigned integers are unchanged. Signed integers use wrapping absolute value: \
        the minimum representable value remains unchanged. This matches `i32::abs()`.\n\n\
        For floating-point elements, clear the sign bit, preserving all other bits. \
        For example, negative zero becomes positive zero.",
    ),
    Op::new(
        "splat",
        OpKind::BaseTraitMethod,
        OpSig::Splat,
        "Create a SIMD vector with all elements set to the given value.",
    ),
    Op::new(
        "reverse",
        OpKind::BaseTraitMethod,
        OpSig::Unary,
        "Reverse the order of the vector's elements.",
    ),
    Op::new(
        "slide",
        OpKind::BaseTraitMethod,
        OpSig::Slide {
            granularity: SlideGranularity::AcrossBlocks,
        },
        "Concatenate `[self, rhs]` and extract `Self::LEN` elements starting at index `SHIFT`.\n\n\
         `SHIFT` must be within [0, `Self::LEN`].\n\n\
         This can be used to implement a \"shift items\" operation by providing all zeroes as one operand. For a left shift, the right-hand side should be all zeroes. For a right shift by `M` items, the left-hand side should be all zeroes, and the shift amount will be `Self::LEN - M`.\n\n\
         This can also be used to rotate items within a vector by providing the same vector as both operands.\n\n\
         ```text\n\n\
         slide::<1>([a b c d], [e f g h]) == [b c d e]\n\n\
         ```",
    ),
    Op::new(
        "slide_within_blocks",
        OpKind::BaseTraitMethod,
        OpSig::Slide {
            granularity: SlideGranularity::WithinBlocks,
        },
        "Like `slide`, but operates independently on each 128-bit block.",
    ),
    Op::new(
        "swizzle_dyn_within_blocks",
        OpKind::BaseTraitMethod,
        OpSig::SwizzleDynWithinBlocks,
        "Dynamically swizzle this vector's bytes independently within each 128-bit block.\n\n\
        The `indices` operand is a same-width byte vector. For each output byte, index values `0..=15` select the corresponding byte from the same 128-bit input block.\n\n\
        Out-of-range index behavior varies by platform.",
    ),
    Op::new(
        "swizzle_dyn",
        OpKind::BaseTraitMethod,
        OpSig::SwizzleDyn,
        "Dynamically swizzle this vector's bytes across the whole vector.\n\n\
        The `indices` operand is a same-width byte vector. For each output byte, index values within the vector's byte length select the corresponding byte from the input vector. Out-of-range indices safely produce implementation-defined byte values.\n\n\
        Use [`SimdBase::swizzle_dyn_precise`] if out-of-range indices must produce zero.",
    ),
    Op::new(
        "swizzle_dyn_precise",
        OpKind::BaseTraitMethod,
        OpSig::SwizzleDynPrecise,
        "Dynamically swizzle this vector's bytes across the whole vector.\n\n\
        The `indices` operand is a same-width byte vector. For each output byte, index values within the vector's byte length select the corresponding byte from the input vector. Out-of-range indices produce zero.",
    ),
    Op::new(
        "concat_swizzle_dyn",
        OpKind::BaseTraitMethod,
        OpSig::ConcatSwizzleDyn,
        "Dynamically select bytes from the concatenation of this vector and `rhs`.\n\n\
        The `indices` operand is a same-width byte vector. For each output byte, index values within the concatenated vectors' byte length select the corresponding byte: the first vector comes first, followed by `rhs`. Out-of-range indices safely produce implementation-defined byte values.\n\n\
        Use [`SimdBase::concat_swizzle_dyn_precise`] if out-of-range indices must produce zero.",
    ),
    Op::new(
        "concat_swizzle_dyn_precise",
        OpKind::BaseTraitMethod,
        OpSig::ConcatSwizzleDynPrecise,
        "Dynamically select bytes from the concatenation of this vector and `rhs`.\n\n\
        The `indices` operand is a same-width byte vector. For each output byte, index values within the concatenated vectors' byte length select the corresponding byte: the first vector comes first, followed by `rhs`. Out-of-range indices produce zero.",
    ),
    Op::new(
        "compress_bitmask",
        OpKind::BaseTraitMethod,
        OpSig::Compress { merge: false, bitmask: true },
        "Compact the elements selected by `{arg1}` into consecutive low lanes, preserving their order.\n\n\
         Bit `i` of the bitmask selects lane `i`, with the least significant bit selecting lane 0. Bits above the lane count are ignored.\n\n\
         Lanes above the number of selected elements are zero (positive zero for floats).\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         This is equivalent to [`SimdBase::compress_bitmask_merge`] with a zeroed merge vector.",
    ),
    Op::new(
        "compress_merge_bitmask",
        OpKind::BaseTraitMethod,
        OpSig::Compress { merge: true, bitmask: true },
        "Compact the elements selected by `{arg1}` into consecutive low lanes, preserving their order.\n\n\
         Bit `i` of the bitmask selects lane `i`, with the least significant bit selecting lane 0. Bits above the lane count are ignored.\n\n\
         Lanes above the number of selected elements retain the corresponding values from `{arg2}`.\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.",
    ),
    Op::new(
        "expand_bitmask",
        OpKind::BaseTraitMethod,
        OpSig::Expand { merge: false, bitmask: true },
        "Expand consecutive low elements from `{arg0}` into the lanes selected by `{arg1}`, preserving their order.\n\n\
         Bit `i` of the bitmask selects lane `i`, with the least significant bit selecting lane 0. Bits above the lane count are ignored.\n\n\
         Unselected lanes are zero (positive zero for floats).\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         This is equivalent to [`SimdBase::expand_bitmask_merge`] with a zeroed merge vector.",
    ),
    Op::new(
        "expand_merge_bitmask",
        OpKind::BaseTraitMethod,
        OpSig::Expand { merge: true, bitmask: true },
        "Expand consecutive low elements from `{arg0}` into the lanes selected by `{arg1}`, preserving their order.\n\n\
         Bit `i` of the bitmask selects lane `i`, with the least significant bit selecting lane 0. Bits above the lane count are ignored.\n\n\
         Unselected lanes retain the corresponding values from `{arg2}`.\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.",
    ),
    Op::new(
        "compress",
        OpKind::TraitDefaultMethod,
        OpSig::Compress { merge: false, bitmask: false },
        "Compact the elements selected by `{arg1}` into consecutive low lanes, preserving their order.\n\n\
         Lanes above the number of selected elements are zero (positive zero for floats).\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         This is equivalent to [`SimdBase::compress_merge`] with a zeroed merge vector.",
    ),
    Op::new(
        "compress_merge",
        OpKind::TraitDefaultMethod,
        OpSig::Compress { merge: true, bitmask: false },
        "Compact the elements selected by `{arg1}` into consecutive low lanes, preserving their order.\n\n\
         Lanes above the number of selected elements retain the corresponding values from `{arg2}`.\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         ## Pseudo code\n\n\
```ignore
let mut result = {arg2};
let mut k = 0;
for i in 0..LEN {
    if {arg1}[i] {
        result[k] = {arg0}[i];
        k += 1;
    }
}
return result;
```",
    ),
    Op::new(
        "expand",
        OpKind::TraitDefaultMethod,
        OpSig::Expand { merge: false, bitmask: false },
        "Expand consecutive low elements from `{arg0}` into the lanes selected by `{arg1}`, preserving their order.\n\n\
         Unselected lanes are zero (positive zero for floats).\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         This is equivalent to [`SimdBase::expand_merge`] with a zeroed merge vector.",
    ),
    Op::new(
        "expand_merge",
        OpKind::TraitDefaultMethod,
        OpSig::Expand { merge: true, bitmask: false },
        "Expand consecutive low elements from `{arg0}` into the lanes selected by `{arg1}`, preserving their order.\n\n\
         Unselected lanes retain the corresponding values from `{arg2}`.\n\n\
         Elements are moved without changing their bits, including floating-point NaN payloads and signed zeros.\n\n\
         ## Pseudo code\n\n\
```ignore
let mut result = {arg2};
let mut k = 0;
for i in 0..LEN {
    if {arg1}[i] {
        result[i] = {arg0}[k];
        k += 1;
    }
}
return result;
```",
    ),
];

const COMMON_BASE_OPS: &[Op] = &[
    Op::new(
        "reduce_max",
        OpKind::BaseTraitMethod,
        OpSig::Reduce { lane_op: "max" },
        "Return the maximum element in the vector. Integer vectors always return the exact maximum.\n\n\
        For floating-point vectors with no NaNs, this returns the true maximum. If any lane is NaN, the entire result is implementation-defined: it may be NaN or a numeric lane that is not the true maximum. See `reduce_max_precise` for a version that ignores quiet NaNs.\n\n\
        If the floating-point vector contains both positive zero and negative zero, either sign of zero may be returned.",
    ),
    Op::new(
        "reduce_min",
        OpKind::BaseTraitMethod,
        OpSig::Reduce { lane_op: "min" },
        "Return the minimum element in the vector. Integer vectors always return the exact minimum.\n\n\
        For floating-point vectors with no NaNs, this returns the true minimum. If any lane is NaN, the entire result is implementation-defined: it may be NaN or a numeric lane that is not the true minimum. See `reduce_min_precise` for a version that ignores quiet NaNs.\n\n\
        If the floating-point vector contains both positive zero and negative zero, either sign of zero may be returned.",
    ),
    Op::new(
        "reduce_max_precise",
        OpKind::BaseTraitMethod,
        OpSig::Reduce {
            lane_op: "max_precise",
        },
        "Return the maximum element in the vector, ignoring quiet NaNs.\n\n\
        For integer vectors, this operation is the same as `reduce_max`.\n\n\
        For floating-point vectors, quiet NaNs are ignored. If there is at least one numeric lane, this returns the true maximum of the numeric lanes. If all lanes are quiet NaNs, this returns NaN, with an unspecified payload and sign.\n\n\
        If the floating-point vector contains both positive zero and negative zero, either sign of zero may be returned.\n\n\
        If any lane is a *signaling* NaN, the result is fully non-deterministic: it may be NaN or a numeric lane and is not guaranteed to be the true maximum.\n\
        Signaling NaN values are not produced by floating-point math operations, only from manual initialization with specific bit patterns. You probably don't need to worry about them.",
    ),
    Op::new(
        "reduce_min_precise",
        OpKind::BaseTraitMethod,
        OpSig::Reduce {
            lane_op: "min_precise",
        },
        "Return the minimum element in the vector, ignoring quiet NaNs.\n\n\
        For integer vectors, this operation is the same as `reduce_min`.\n\n\
        For floating-point vectors, quiet NaNs are ignored. If there is at least one numeric lane, this returns the true minimum of the numeric lanes. If all lanes are quiet NaNs, this returns NaN, with an unspecified payload and sign.\n\n\
        If the floating-point vector contains both positive zero and negative zero, either sign of zero may be returned.\n\n\
        If any lane is a *signaling* NaN, the result is fully non-deterministic: it may be NaN or a numeric lane and is not guaranteed to be the true minimum.\n\
        Signaling NaN values are not produced by floating-point math operations, only from manual initialization with specific bit patterns. You probably don't need to worry about them.",
    ),
    Op::new(
        "reduce_sum",
        OpKind::BaseTraitMethod,
        OpSig::Reduce { lane_op: "add" },
        "Return the sum of all elements in the vector. Integer addition wraps.\n\n\
        # Floating-point accuracy\n\n\
        For an input vector with N lanes, any lane's contribution may be rounded at most `log2(N)` times.\n\n\
        For a fixed vector type and lane count, this operation produces the same result on all platforms and backends down to the bit pattern, except that when the result is NaN, its exact bit pattern is unspecified. \
        This fixed-width guarantee does not make code using native-width associated types such as `S::f32s` independent of the selected SIMD level, because their lane counts can differ.\n\n\
        Because floating-point addition is not associative, separately reducing smaller vectors and then adding their results can differ from reducing their combined wider vector. See [Taming Floating-Point Sums](https://orlp.net/blog/taming-float-sums/) for more information and for other summation algorithms, including exact summation without accumulated rounding error. In that article's terms, our method has the precision properties of pairwise summation, although the exact pairing of values is different.",
    ),
    Op::new(
        "reduce_product",
        OpKind::BaseTraitMethod,
        OpSig::Reduce { lane_op: "mul" },
        "Return the product of all elements in the vector. Integer multiplication wraps.\n\n\
        # Floating-point behavior\n\n\
        For a vector with N elements, this operation performs N-1 roundings.\n\n\
        For a given vector type and lane count, this operation produces the same result on all platforms and backends down to the bit pattern, except that when the result is NaN, its exact bit pattern is unspecified. \
        This fixed-width guarantee does not make code using native-width associated types such as `S::f32s` independent of the selected SIMD level, because their lane counts can differ.\n\n\
        The result of this operation is **not** bit-exact to scalar product of the elements because it multiplies elements in a different (but fixed) order.\n\n\
        Intermediate operations can overflow, underflow, or multiply infinity by zero to produce NaN even when the exact real-number product is representable.\n\n\
        Because floating-point multiplication is not associative, separately reducing smaller vectors and then multiplying their results can differ from reducing their combined wider vector.",
    ),
    Op::new(
        "max",
        OpKind::BaseTraitMethod,
        OpSig::Binary,
        "Return the element-wise maximum of two vectors.\n\n\
        For floating-point vectors, if either operand is NaN, the result for that lane is implementation-defined-- it could be either the first or second operand. See `max_precise` for a version that returns the non-NaN operand if only one is NaN.\n\n\
        If one floating-point operand is positive zero and the other is negative zero, the result is also implementation-defined, and it could be either one.",
    ),
    Op::new(
        "min",
        OpKind::BaseTraitMethod,
        OpSig::Binary,
        "Return the element-wise minimum of two vectors.\n\n\
        For floating-point vectors, if either operand is NaN, the result for that lane is implementation-defined-- it could be either the first or second operand. See `min_precise` for a version that returns the non-NaN operand if only one is NaN.\n\n\
        If one floating-point operand is positive zero and the other is negative zero, the result is also implementation-defined, and it could be either one.",
    ),
    Op::new(
        "max_precise",
        OpKind::BaseTraitMethod,
        OpSig::Binary,
        "Return the element-wise maximum of two vectors.\n\n\
        For integer vectors, this operation is the same as `max`.\n\n\
        For floating-point vectors, if one operand is a quiet NaN and the other is not, this operation will choose the non-NaN operand.\n\n\
        If one floating-point operand is positive zero and the other is negative zero, the result is implementation-defined, and it could be either one.\n\n\
        If a floating-point operand is a *signaling* NaN, the result is not just implementation-defined, but fully non-deterministic: it may be either NaN or the non-NaN operand.\n\
        Signaling NaN values are not produced by floating-point math operations, only from manual initialization with specific bit patterns. You probably don't need to worry about them.",
    ),
    Op::new(
        "min_precise",
        OpKind::BaseTraitMethod,
        OpSig::Binary,
        "Return the element-wise minimum of two vectors.\n\n\
        For integer vectors, this operation is the same as `min`.\n\n\
        For floating-point vectors, if one operand is a quiet NaN and the other is not, this operation will choose the non-NaN operand.\n\n\
        If one floating-point operand is positive zero and the other is negative zero, the result is implementation-defined, and it could be either one.\n\n\
        If a floating-point operand is a *signaling* NaN, the result is not just implementation-defined, but fully non-deterministic: it may be either NaN or the non-NaN operand.\n\
        Signaling NaN values are not produced by floating-point math operations, only from manual initialization with specific bit patterns. You probably don't need to worry about them.",
    ),
    Op::new(
        "clamp",
        OpKind::BaseTraitMethod,
        OpSig::Ternary,
        "Clamp each element to the interval `[{arg1}, {arg2}]`.\n\n\
        If `{arg1} > {arg2}`, or `{arg1}` or `{arg2}` are NaN, the result is implementation-defined for that lane.\n\n\
        If `{arg0}` is NaN, the result is an implementation-defined non-deterministic NaN value. I.e. the result of the lane will be a NaN value but its exact bit pattern is not specified.\n\n\
        If one floating-point operand is positive zero and the other is negative zero, the result is implementation-defined, and it could be either one.\n\n\
        # Panics\n\
        Panics with debug assertions if `{arg1} > {arg2}` for any element or any element of `{arg1}` or `{arg2}` is NaN.",
    ).with_custom_vec_trait_arg_names(&["self", "min", "max"]),
    Op::new(
        "simd_eq",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for equality.\n\n\
        Returns a mask where each logical lane is true if the corresponding elements are equal, and false if not.",
    ),
    Op::new(
        "simd_ne",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for inequality.\n\n\
        Returns a mask where each logical lane is true if the corresponding elements are unequal, and false if equal.\n\n\
        For floating-point vectors, this follows Rust's `!=` semantics: a lane is true if either operand is NaN, including when both are NaN. Positive and negative zero compare equal.\n\n\
        This is equivalent to negating the mask returned by `simd_eq`.",
    ),
    Op::new(
        "simd_lt",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for less than.\n\n\
        Returns a mask where each logical lane is true if `{arg0}` is less than `{arg1}`, and false if not.",
    ),
    Op::new(
        "simd_le",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for less than or equal.\n\n\
        Returns a mask where each logical lane is true if `{arg0}` is less than or equal to `{arg1}`, and false if not.",
    ),
    Op::new(
        "simd_ge",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for greater than or equal.\n\n\
        Returns a mask where each logical lane is true if `{arg0}` is greater than or equal to `{arg1}`, and false if not.",
    ),
    Op::new(
        "simd_gt",
        OpKind::BaseTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for greater than.\n\n\
        Returns a mask where each logical lane is true if `{arg0}` is greater than `{arg1}`, and false if not.",
    ),
    Op::new(
        "zip_low",
        OpKind::BaseTraitMethod,
        OpSig::Zip { select_low: true },
        "Interleave the lower half elements of two vectors.\n\n\
        For vectors `[a0, a1, a2, a3]` and `[b0, b1, b2, b3]`, returns `[a0, b0, a1, b1]`.\n\n\
        **Note:** This operation is only useful if you need to discard elements `a2, a3, b2, b3`.
        For fully interleaving two vectors prefer `interleave`,
        which is faster than `zip_low` followed by `zip_high` on some platforms.",
    ),
    Op::new(
        "zip_high",
        OpKind::BaseTraitMethod,
        OpSig::Zip { select_low: false },
        "Interleave the upper half elements of two vectors.\n\n\
        For vectors `[a0, a1, a2, a3]` and `[b0, b1, b2, b3]`, returns `[a2, b2, a3, b3]`.\n\n\
        **Note:** This operation is only useful if you need to discard elements `a0, a1, b0, b1`.\
        For fully interleaving two vectors prefer `interleave`,
        which is faster than `zip_low` followed by `zip_high` on some platforms.",
    ),
    Op::new(
        "unzip_low",
        OpKind::BaseTraitMethod,
        OpSig::Unzip { select_even: true },
        "Extract even-indexed elements from two vectors.\n\n\
        For vectors `[a0, a1, a2, a3]` and `[b0, b1, b2, b3]`, returns `[a0, a2, b0, b2]`.\n\n\
        **Note:** This operation is only useful if you need to discard elements `a1, a3, b1, b3`.\
        For fully deinterleaving two vectors prefer `deinterleave`,
        which is faster than `unzip_low` followed by `unzip_high` on some platforms.",
    ),
    Op::new(
        "unzip_high",
        OpKind::BaseTraitMethod,
        OpSig::Unzip { select_even: false },
        "Extract odd-indexed elements from two vectors.\n\n\
        For vectors `[a0, a1, a2, a3]` and `[b0, b1, b2, b3]`, returns `[a1, a3, b1, b3]`.\n\n\
        **Note:** This operation is only useful if you need to discard elements `a0, a2, b0, b2`.\
        For fully deinterleaving two vectors prefer `deinterleave`,
        which is faster than `unzip_low` followed by `unzip_high` on some platforms.",
    ),
    Op::new(
        "interleave",
        OpKind::BaseTraitMethod,
        OpSig::Interleave,
        "Interleave two vectors.\n\n\
        The resulting vectors contain elements taken alternately from `{arg0}` and `{arg1}`, \
        first filling the first result, and then the second.\n\n\
        The reverse of this operation is `deinterleave`.\n\n\
        For vectors `[a0, a1, a2, a3]` and `[b0, b1, b2, b3]`, returns `([a0, b0, a1, b1], [a2, b2, a3, b3])`.",
    ),
    Op::new(
        "deinterleave",
        OpKind::BaseTraitMethod,
        OpSig::Deinterleave,
        "Deinterleave two vectors.\n\n\
        The first result contains all even-indexed elements from `{arg0}` followed by all even-indexed elements from `{arg1}`. \
        The second result contains all odd-indexed elements from `{arg0}` followed by all odd-indexed elements from `{arg1}`.\n\n\
        The reverse of this operation is `interleave`.\n\n\
        For vectors `[a0, b0, a1, b1]` and `[a2, b2, a3, b3]`, returns `([a0, a1, a2, a3], [b0, b1, b2, b3])`.",
    ),
];

const MASK_REPRESENTATION_OPS: &[Op] = &[
    Op::new(
        "splat",
        OpKind::BaseTraitMethod,
        OpSig::Splat,
        "Create a SIMD mask with all lanes set from the given boolean value.",
    ),
    Op::new(
        "from_bitmask",
        OpKind::AssociatedOnly,
        OpSig::MaskFromBitmask,
        "Create a SIMD mask from a compact bitmask.\n\nBit `i` maps to lane `i`, with lane 0 in the least significant bit. Bits above the number of lanes in this mask are ignored.",
    ),
    Op::new(
        "to_bitmask",
        OpKind::AssociatedOnly,
        OpSig::MaskToBitmask,
        "Convert a SIMD mask to a compact bitmask.\n\nBit `i` maps to lane `i`, with lane 0 in the least significant bit. Bits above the number of lanes in this mask are cleared.",
    ),
    Op::new(
        "from_vector",
        OpKind::VecTraitMethod,
        OpSig::MaskFromVector,
        "Create a SIMD mask from an integer vector of the same width.\n\nA lane value of -1 means \"true\", a lane value of 0 means \"false\", and all other lane values result in unspecified behavior.",
    ),
    Op::new(
        "to_vector",
        OpKind::VecTraitMethod,
        OpSig::MaskToVector,
        "Convert a SIMD mask to an integer vector of the same width.\n\n\"True\" maps to -1 and \"false\" maps to 0.",
    ),
    Op::new(
        "set",
        OpKind::AssociatedOnly,
        OpSig::MaskSet,
        "Set one logical lane of a SIMD mask.",
    ),
];

const FLOAT_OPS: &[Op] = &[
    Op::new(
        "neg",
        OpKind::Overloaded(CoreOpTrait::Neg),
        OpSig::Unary,
        "Negate each element of the vector.",
    ),
    Op::new(
        "sqrt",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Compute the square root of each element.\n\n\
        Negative elements other than `-0.0` will become NaN.",
    ).with_float_math(),
    Op::new(
        "approximate_recip",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Compute an approximate reciprocal (`1. / x`) for each element.\n\n\
         This uses a fast hardware estimate where available, and falls back to exact division otherwise.\n\n\
         On x86 for `f32`, this has a relative error less than `1.5 × 2^-12`. \
         On `AArch64` (`f32` and `f64`), this has a relative error less than `2^-8`. \
         The precision of this operation may change as new platform support is added.",
    ),
    Op::new(
        "add",
        OpKind::Overloaded(CoreOpTrait::Add),
        OpSig::Binary,
        "Add two vectors element-wise.",
    ),
    Op::new(
        "sub",
        OpKind::Overloaded(CoreOpTrait::Sub),
        OpSig::Binary,
        "Subtract two vectors element-wise.",
    ),
    Op::new(
        "mul",
        OpKind::Overloaded(CoreOpTrait::Mul),
        OpSig::Binary,
        "Multiply two vectors element-wise.",
    ),
    Op::new(
        "div",
        OpKind::Overloaded(CoreOpTrait::Div),
        OpSig::Binary,
        "Divide two vectors element-wise.",
    ),
    Op::new(
        "copysign",
        OpKind::VecTraitMethod,
        OpSig::Binary,
        "Return a vector with the magnitude of `{arg0}` and the sign of `{arg1}` for each element.\n\n\
        This operation copies the sign bit, so if an input element is NaN, the output element will be a NaN with the same payload and a copied sign bit.",
    ),
    Op::new(
        "mul_add",
        OpKind::VecTraitMethod,
        OpSig::Ternary,
        "Compute `({arg0} * {arg1}) + {arg2}` (potentially fused multiply-add) for each element.\n\n\
        The result may be computed with one or two rounding errors depending on which can be computed faster on the current platform.",
    ).with_custom_vec_trait_arg_names(&["self", "a", "b"]),
    Op::new(
        "mul_add_precise",
        OpKind::VecTraitMethod,
        OpSig::Ternary,
        "Compute `({arg0} * {arg1}) + {arg2}` for each element, with a single rounding at the end.\n\n\
        The result is the infinite-precision product-plus-add rounded once to the element type. This may be substantially slower than `mul_add` on platforms without fused multiply-add instructions, including WebAssembly.\n\n\
        # Precision guarantees\n\n\
        This function is **not** susceptible to [the bug](https://github.com/rust-lang/compiler-builtins/issues/1262) in Rust standard library \
        and in musl libc that causes incorrect rounding for near-zero values on CPUs without hardware support for this operation.\n\n\
        On the tier-2 i586-* targets, this function is correct if and only if SSE2 is available on the CPU.\n\n\
        The exact `NaN` payloads as well as signaling `NaN`s are not preserved.\n\n\
        # Performance\n\n\
        The following platforms will use a single fused multiply-add instruction for this operation: ARM NEON, x86 AVX2, and x86 AVX512.",
    ).with_custom_vec_trait_arg_names(&["self", "a", "b"]).with_float_math(),
    Op::new(
        "mul_sub",
        OpKind::VecTraitMethod,
        OpSig::Ternary,
        "Compute `({arg0} * {arg1}) - {arg2}` (potentially fused multiply-subtract) for each element.\n\n\
        The result may be computed with one or two rounding errors depending on which can be computed faster on the current platform.",
    ).with_custom_vec_trait_arg_names(&["self", "a", "b"]),
    Op::new(
        "mul_sub_precise",
        OpKind::VecTraitMethod,
        OpSig::Ternary,
        "Compute `({arg0} * {arg1}) - {arg2}` for each element, with a single rounding at the end.\n\n\
        The result is the infinite-precision product-minus-subtrahend rounded once to the element type. This may be substantially slower than `mul_sub` on platforms without fused multiply-add instructions, including WebAssembly.\n\n\
        # Precision guarantees\n\n\
        This function is **not** susceptible to [the bug](https://github.com/rust-lang/compiler-builtins/issues/1262) in Rust standard library \
        and in musl libc that causes incorrect rounding for near-zero values on CPUs without hardware support for this operation.\n\n\
        On the tier-2 i586-* targets, this function is correct if and only if SSE2 is available on the CPU.\n\n\
        The exact `NaN` payloads as well as signaling `NaN`s are not preserved.\n\n\
        # Performance\n\n\
        The following platforms will use a single fused multiply-subtract instruction for this operation: ARM NEON, x86 AVX2, and x86 AVX512.",
    ).with_custom_vec_trait_arg_names(&["self", "a", "b"]).with_float_math(),
    Op::new(
        "floor",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the largest integer less than or equal to each element, that is, round towards negative infinity.",
    ).with_float_math(),
    Op::new(
        "ceil",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the smallest integer greater than or equal to each element, that is, round towards positive infinity.",
    ).with_float_math(),
    Op::new(
        "round_ties_even",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Round each element to the nearest integer, with ties rounding to the nearest even integer.",
    ).with_float_math(),
    Op::new(
        "round",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Round each element to the nearest integer, with ties rounding away from zero.\n\n\
        ## Performance considerations\n\n\
        Only `AArch64` has native instructions for this operation. `round` has to be emulated on all other platforms which is around 2-4x slower than `round_ties_even`. Prefer using [`round_ties_even`](SimdFloat::round_ties_even) if possible."
    ).with_float_math(),
    Op::new(
        "fract",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the fractional part of each element.\n\nThis is equivalent to `{arg0} - {arg0}.trunc()`.",
    ).with_float_math(),
    Op::new(
        "trunc",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the integer part of each element, rounding towards zero.",
    ).with_float_math(),
    Op::new(
        "to_degrees",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Converts radians to degrees.\n\nThe precision of this function is non-deterministic. This means it varies by platform, Rust version, and can even differ within the same execution from one invocation to the next.",
    ),
    Op::new(
        "to_radians",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Converts degrees to radians.\n\nThe precision of this function is non-deterministic. This means it varies by platform, Rust version, and can even differ within the same execution from one invocation to the next.",
    ),
    Op::new(
        "is_nan",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements are NaN.",
    ),
    Op::new(
        "is_infinite",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements are positive or negative infinite.",
    ),
    Op::new(
        "is_finite",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements are neither infinite nor NaN.",
    ),
    Op::new(
        "is_subnormal",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements are subnormal.\n\n\
        This classifies the stored bit pattern, even when floating-point operations treat subnormals as zero.",
    ),
    Op::new(
        "is_normal",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements are neither zero, infinite, subnormal, or NaN.",
    ),
    Op::new(
        "is_sign_positive",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements have a positive sign, including `+0.0`, NaNs with positive sign bit and positive infinity.\n\n\
        NaN inputs may produce an unexpected or non-portable result, see [`f32::is_sign_positive`] for details.",
    ),
    Op::new(
        "is_sign_negative",
        OpKind::VecTraitMethod,
        OpSig::UnaryClassify,
        "Return a mask indicating which elements have a negative sign, including `-0.0`, NaNs with negative sign bit and negative infinity.\n\n\
        NaN inputs may produce an unexpected or non-portable result, see [`f32::is_sign_negative`] for details.",
    ),
    Op::new(
        "select",
        OpKind::OwnTrait,
        OpSig::Select,
        "Select elements from {arg1} and {arg2} based on the mask operand {arg0}.\n\n\
    This operation's behavior is unspecified if {arg0} was constructed from signed integer lanes that are neither all-zeroes (integer value 0) nor all-ones (integer value -1). See the [`Select`] trait's documentation for more information.",
    ),
];

const INT_OPS: &[Op] = &[
    Op::new(
        "count_ones",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the number of ones in the binary representation of each element.",
    ),
    Op::new(
        "count_zeros",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Return the number of zeros in the binary representation of each element.",
    ),
    Op::new(
        "swap_bytes",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Reverses the byte order of the integer.\n\n# Examples\n\n\
```
# use fearless_simd::*;
# dispatch!(Level::new(), simd => {
let a = u16x8::from_slice(simd, &[0x00_01, 0x02_03, 0x04_05, 0x06_07, 0x08_09, 0x0A_0B, 0x0C_0D, 0x0E_0F]);
assert_eq!(*a.swap_bytes(), [0x01_00, 0x03_02, 0x05_04, 0x07_06, 0x09_08, 0x0B_0A, 0x0D_0C, 0x0F_0E]);

let b = u32x4::from_slice(simd, &[0x00_01_02_03, 0x04_05_06_07, 0x08_09_0A_0B, 0x0C_0D_0E_0F]);
assert_eq!(*b.swap_bytes(), [0x03_02_01_00, 0x07_06_05_04, 0x0B_0A_09_08, 0x0F_0E_0D_0C]);

let c = u64x2::from_slice(simd, &[0x00_01_02_03_04_05_06_07, 0x08_09_0A_0B_0C_0D_0E_0F]);
assert_eq!(*c.swap_bytes(), [0x07_06_05_04_03_02_01_00, 0x0F_0E_0D_0C_0B_0A_09_08]);
# });
```",
    ),
    Op::new(
        "reverse_bits",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Reverses the order bits in an integer. I.e. the least significant bit becomes the most significant bit and vice versa.\n\n# Examples\n\n\
```
# use fearless_simd::*;
# dispatch!(Level::new(), simd => {
let i = u32x4::from_slice(simd, &[0x01_23_45_67, 0x89_AB_CD_EF, 0x08_09_0A_0B, 0x0C_0D_0E_0F]);
assert_eq!(*i.reverse_bits(), [0xE6_A2_C4_80, 0xF7_B3_D5_91, 0xD0_50_90_10, 0xF0_70_B0_30]);
# });
```",
    ),
    Op::new(
        "add",
        OpKind::Overloaded(CoreOpTrait::Add),
        OpSig::Binary,
        "Add two vectors element-wise, wrapping on overflow.",
    ),
    Op::new(
        "saturating_add",
        OpKind::VecTraitMethod,
        OpSig::Binary,
        "Add two vectors element-wise, saturating on overflow.\n\n\
        \"Saturating\" means that if the result is not representable, \
        the closest representable value (either `Element::MAX` or `Element::MIN`) is returned.\n\n\
        On x86 it is implemented in hardware only for 8-bit and 16-bit elements. \
        For 32-bit and 64-bit vectors this operation is slower than wrapping addition on x86.",
    ),
    Op::new(
        "sub",
        OpKind::Overloaded(CoreOpTrait::Sub),
        OpSig::Binary,
        "Subtract two vectors element-wise, wrapping on overflow.",
    ),
    Op::new(
        "saturating_sub",
        OpKind::VecTraitMethod,
        OpSig::Binary,
        "Subtract two vectors element-wise, saturating on overflow.\n\n\
        \"Saturating\" means that if the result is not representable, \
        the closest representable value (either `Element::MAX` or `Element::MIN`) is returned.\n\n\
        On x86 it is implemented in hardware only for 8-bit and 16-bit elements. \
        For 32-bit and 64-bit vectors this operation is slower than wrapping subtraction on x86.",
    ),
    Op::new(
        "saturating_neg",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Negate each element of the vector, saturating on overflow.\n\n\
        For unsigned integers, this will always return zero. For signed integers, this returns the same as `-self`, except when negating the minimum value. For example, `saturating_neg(-128i8)` returns `127i8`.",
    ),
    Op::new(
        "saturating_abs",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Compute the absolute value of each element of the vector, saturating on overflow.\n\n\
        For unsigned integers, this will always return the same value. For signed integers, this returns the same as `self.abs()`, except when applied to the minimum value. For example, `saturating_abs(-128i8)` returns `127i8`.",
    ),
    Op::new(
        "mul",
        OpKind::Overloaded(CoreOpTrait::Mul),
        OpSig::Binary,
        "Multiply two vectors element-wise, wrapping on overflow.",
    ),
    Op::new(
        "and",
        OpKind::Overloaded(CoreOpTrait::BitAnd),
        OpSig::Binary,
        "Compute the bitwise AND of two vectors.",
    ),
    Op::new(
        "or",
        OpKind::Overloaded(CoreOpTrait::BitOr),
        OpSig::Binary,
        "Compute the bitwise OR of two vectors.",
    ),
    Op::new(
        "xor",
        OpKind::Overloaded(CoreOpTrait::BitXor),
        OpSig::Binary,
        "Compute the bitwise XOR of two vectors.",
    ),
    Op::new(
        "not",
        OpKind::Overloaded(CoreOpTrait::Not),
        OpSig::Unary,
        "Compute the bitwise NOT of the vector.",
    ),
    Op::new(
        "shl",
        OpKind::Overloaded(CoreOpTrait::Shl),
        OpSig::Shift,
        "Shift each element left by the given number of bits.\n\n\
        Bits shifted out of the left side are discarded, and zeros are shifted in on the right.\n\n\
        When shifting out of bounds (e.g. shifting a 32-bit value by 32 or more), the result is implementation-defined and may vary by platform.",
    ),
    Op::new(
        "shlv",
        OpKind::Overloaded(CoreOpTrait::ShlVectored),
        OpSig::Binary,
        "Shift each element left by the given number of bits.\n\n\
        Bits shifted out of the left side are discarded, and zeros are shifted in on the right.\n\n\
        When shifting out of bounds (e.g. shifting a 32-bit value by 32 or more), the result is implementation-defined and may vary by platform.\n\n\
        # Performance\n\
        This per-lane shift is slower than shifting the entire vector by a scalar. \
        It is not vectorized at all on WebAssembly, SSE4.2, and for `u8` and `i8` elements on AVX2. \
        Prefer shifting by a single scalar value instead of by a vector whenever possible.",
    ),
    Op::new(
        "shr",
        OpKind::Overloaded(CoreOpTrait::Shr),
        OpSig::Shift,
        "Shift each element right by the given number of bits.\n\n\
        For unsigned integers, zeros are shifted in on the left. For signed integers, the sign bit is replicated.\n\n\
        When shifting out of bounds (e.g. shifting a 32-bit value by 32 or more), the result is implementation-defined and may vary by platform.",
    ),
    Op::new(
        "shrv",
        OpKind::Overloaded(CoreOpTrait::ShrVectored),
        OpSig::Binary,
        "Shift each element right by the corresponding element in another vector.\n\n\
        For unsigned integers, zeros are shifted in on the left. For signed integers, the sign bit is replicated.\n\n\
        When shifting out of bounds (e.g. shifting a 32-bit value by 32 or more), the result is implementation-defined and may vary by platform.\n\n\
        # Performance\n\
        This per-lane shift is slower than shifting the entire vector by a scalar. \
        It is not vectorized at all on WebAssembly, SSE4.2, and for `u8` and `i8` elements on AVX2. \
        Prefer shifting by a single scalar value instead of by a vector whenever possible.",
    ),
    Op::new(
        "select",
        OpKind::OwnTrait,
        OpSig::Select,
        "Select elements from {arg1} and {arg2} based on the mask operand {arg0}.\n\n\
    This operation's behavior is unspecified if {arg0} was constructed from signed integer lanes that are neither all-zeroes (integer value 0) nor all-ones (integer value -1). See the [`Select`] trait's documentation for more information.",
    ),
];

// Long blurb shared between all the mask reduction operations. Needs to be a macro because consts don't work in the
// `concat!` macro.
macro_rules! mask_reduce_blurb {
    () => {
        "Masks may be converted to and from signed integer lane arrays for compatibility with older APIs. For those conversions, false is encoded as all zeroes (integer value 0) and true is encoded as all ones (integer value -1).\n\n\
        Behavior on masks constructed from any other integer bit pattern is unspecified. It may vary depending on architecture, feature level, the mask elements' width, the mask vector's width, or library version.\n\n\
        The behavior is also not guaranteed to be logically consistent for such non-canonical masks. `any_true` may not return the same result as `!all_false`, and `all_true` may not return the same result as `!any_false`.\n\n\
        The [`select`](crate::Select::select) operation also has unspecified behavior for non-canonical masks. That behavior may not match the behavior of this operation."
    }
}

const MASK_OPS: &[Op] = &[
    Op::new(
        "rotate_elements_left",
        OpKind::VecTraitMethod,
        OpSig::RotateElements {
            direction: ElementDirection::Left,
        },
        "Rotate the mask elements to the left by `OFFSET`.\n\n\
        If `OFFSET` is greater than or equal to `Self::LEN`, it wraps modulo `Self::LEN`.",
    ),
    Op::new(
        "rotate_elements_right",
        OpKind::VecTraitMethod,
        OpSig::RotateElements {
            direction: ElementDirection::Right,
        },
        "Rotate the mask elements to the right by `OFFSET`.\n\n\
        If `OFFSET` is greater than or equal to `Self::LEN`, it wraps modulo `Self::LEN`.",
    ),
    Op::new(
        "and",
        OpKind::Overloaded(CoreOpTrait::BitAnd),
        OpSig::Binary,
        "Compute the logical AND of two masks.",
    ),
    Op::new(
        "or",
        OpKind::Overloaded(CoreOpTrait::BitOr),
        OpSig::Binary,
        "Compute the logical OR of two masks.",
    ),
    Op::new(
        "xor",
        OpKind::Overloaded(CoreOpTrait::BitXor),
        OpSig::Binary,
        "Compute the logical XOR of two masks.",
    ),
    Op::new(
        "not",
        OpKind::Overloaded(CoreOpTrait::Not),
        OpSig::Unary,
        "Compute the logical NOT of the mask.",
    ),
    Op::new(
        "reverse",
        OpKind::VecTraitMethod,
        OpSig::Unary,
        "Reverse the order of the mask's logical lanes.",
    ),
    Op::new(
        "select",
        OpKind::OwnTrait,
        OpSig::Select,
        "Select elements from `{arg1}` and `{arg2}` based on the mask operand `{arg0}`.\n\n\
    This operation's behavior is unspecified if {arg0} was constructed from signed integer lanes that are neither all-zeroes (integer value 0) nor all-ones (integer value -1). See the [`Select`] trait's documentation for more information.",
    ),
    Op::new(
        "simd_eq",
        OpKind::VecTraitMethod,
        OpSig::Compare,
        "Compare two vectors element-wise for equality.\n\n\
        Returns a mask where each logical lane is true if the corresponding elements are equal, and false if not.",
    ),
    Op::new(
        "simd_ne",
        OpKind::VecTraitMethod,
        OpSig::Compare,
        "Compare two masks element-wise for inequality.\n\n\
        Returns a mask where each logical lane is true if the corresponding elements are unequal, and false if equal.\n\n\
        This is equivalent to negating the mask returned by `simd_eq`.",
    ),
    Op::new(
        "any_true",
        OpKind::VecTraitMethod,
        OpSig::MaskReduce {
            quantifier: Quantifier::Any,
            condition: true,
        },
        concat!(
            "Returns true if any logical lanes in this mask are true.\n\n",
            mask_reduce_blurb!()
        ),
    ),
    Op::new(
        "all_true",
        OpKind::VecTraitMethod,
        OpSig::MaskReduce {
            quantifier: Quantifier::All,
            condition: true,
        },
        concat!(
            "Returns true if all logical lanes in this mask are true.\n\n",
            mask_reduce_blurb!()
        ),
    ),
    Op::new(
        "any_false",
        OpKind::VecTraitMethod,
        OpSig::MaskReduce {
            quantifier: Quantifier::Any,
            condition: false,
        },
        concat!(
            "Returns true if any logical lanes in this mask are false.\n\n\
            This is logically equivalent to `!all_true`, but may be faster.\n\n",
            mask_reduce_blurb!()
        ),
    ),
    Op::new(
        "all_false",
        OpKind::VecTraitMethod,
        OpSig::MaskReduce {
            quantifier: Quantifier::All,
            condition: false,
        },
        concat!(
            "Returns true if all logical lanes in this mask are false.\n\n\
            This is logically equivalent to `!any_true`, but may be faster.\n\n",
            mask_reduce_blurb!()
        ),
    ),
];

pub(crate) fn base_trait_ops() -> Vec<Op> {
    BASE_OPS
        .iter()
        .chain(COMMON_BASE_OPS.iter())
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::BaseTraitMethod | OpKind::TraitDefaultMethod
            )
        })
        .copied()
        .collect()
}

pub(crate) fn vec_trait_ops_for(scalar: ScalarType) -> Vec<Op> {
    let base = match scalar {
        ScalarType::Float => FLOAT_OPS,
        ScalarType::Int | ScalarType::Unsigned => INT_OPS,
        ScalarType::Mask => MASK_OPS,
    };
    BASE_OPS
        .iter()
        .chain(base.iter())
        .filter(|op| matches!(op.kind, OpKind::VecTraitMethod))
        .copied()
        .collect()
}

const NEGATE_INT: Op = Op::new(
    "neg",
    OpKind::Overloaded(CoreOpTrait::Neg),
    OpSig::Unary,
    "Negate each element of the vector, wrapping on overflow.",
);

pub(crate) fn overloaded_ops_for(scalar: ScalarType) -> Vec<Op> {
    let base = match scalar {
        ScalarType::Float => FLOAT_OPS,
        ScalarType::Int | ScalarType::Unsigned => INT_OPS,
        ScalarType::Mask => MASK_OPS,
    };
    // We prepend the negate operation only for signed integer types.
    BASE_OPS
        .iter()
        .copied()
        .chain((scalar == ScalarType::Int).then_some(NEGATE_INT))
        .chain(base.iter().copied())
        .collect()
}

pub(crate) const F32_TO_U32: Op = Op::new(
    "cvt_u32",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Unsigned,
        scalar_bits: 32,
        precise: false,
    },
    "Convert each floating-point element to an unsigned 32-bit integer, truncating towards zero.\n\n\
    Out-of-range values or NaN will produce implementation-defined results.\n\n\
    On x86 platforms below AVX-512, this operation will still be slower than converting to `i32`, because there is no native instruction for converting to `u32`.\n\
    If you know your values fit within range of an `i32`, you should convert to an `i32` and cast to your desired datatype afterwards.",
);
pub(crate) const F32_TO_U32_PRECISE: Op = Op::new(
    "cvt_u32_precise",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Unsigned,
        scalar_bits: 32,
        precise: true,
    },
    "Convert each floating-point element to an unsigned 32-bit integer, truncating towards zero.\n\n\
    Out-of-range values are saturated to the closest in-range value. NaN becomes 0.",
);
pub(crate) const F32_TO_I32: Op = Op::new(
    "cvt_i32",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Int,
        scalar_bits: 32,
        precise: false,
    },
    "Convert each floating-point element to a signed 32-bit integer, truncating towards zero.\n\n\
    Out-of-range values or NaN will produce implementation-defined results.",
);
pub(crate) const F32_TO_I32_PRECISE: Op = Op::new(
    "cvt_i32_precise",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Int,
        scalar_bits: 32,
        precise: true,
    },
    "Convert each floating-point element to a signed 32-bit integer, truncating towards zero.\n\n\
    Out-of-range values are saturated to the closest in-range value. NaN becomes 0.",
);
pub(crate) const U32_TO_F32: Op = Op::new(
    "cvt_f32",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Float,
        scalar_bits: 32,
        precise: false,
    },
    "Convert each unsigned 32-bit integer element to a floating-point value.\n\n\
    Values that cannot be exactly represented are rounded to the nearest representable value.",
);
pub(crate) const I32_TO_F32: Op = Op::new(
    "cvt_f32",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Float,
        scalar_bits: 32,
        precise: false,
    },
    "Convert each signed 32-bit integer element to a floating-point value.\n\n\
    Values that cannot be exactly represented are rounded to the nearest representable value.",
);
pub(crate) const F64_TO_U64: Op = Op::new(
    "cvt_u64",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Unsigned,
        scalar_bits: 64,
        precise: false,
    },
    "Convert each floating-point element to an unsigned 64-bit integer, truncating towards zero.\n\n\
    Out-of-range values or NaN will produce implementation-defined results.",
);
pub(crate) const F64_TO_U64_PRECISE: Op = Op::new(
    "cvt_u64_precise",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Unsigned,
        scalar_bits: 64,
        precise: true,
    },
    "Convert each floating-point element to an unsigned 64-bit integer, truncating towards zero.\n\n\
    Out-of-range values are saturated to the closest in-range value. NaN becomes 0.",
);
pub(crate) const F64_TO_I64: Op = Op::new(
    "cvt_i64",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Int,
        scalar_bits: 64,
        precise: false,
    },
    "Convert each floating-point element to a signed 64-bit integer, truncating towards zero.\n\n\
    Out-of-range values or NaN will produce implementation-defined results.",
);
pub(crate) const F64_TO_I64_PRECISE: Op = Op::new(
    "cvt_i64_precise",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Int,
        scalar_bits: 64,
        precise: true,
    },
    "Convert each floating-point element to a signed 64-bit integer, truncating towards zero.\n\n\
    Out-of-range values are saturated to the closest in-range value. NaN becomes 0.",
);
pub(crate) const U64_TO_F64: Op = Op::new(
    "cvt_f64",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Float,
        scalar_bits: 64,
        precise: false,
    },
    "Convert each unsigned 64-bit integer element to a floating-point value.\n\n\
    Values that cannot be exactly represented are rounded to the nearest representable value.",
);
pub(crate) const I64_TO_F64: Op = Op::new(
    "cvt_f64",
    OpKind::OwnTrait,
    OpSig::Cvt {
        target_ty: ScalarType::Float,
        scalar_bits: 64,
        precise: false,
    },
    "Convert each signed 64-bit integer element to a floating-point value.\n\n\
    Values that cannot be exactly represented are rounded to the nearest representable value.",
);

pub(crate) fn ops_for_type(ty: &VecType) -> Vec<Op> {
    let base = match ty.scalar {
        ScalarType::Float => FLOAT_OPS,
        ScalarType::Int | ScalarType::Unsigned => INT_OPS,
        ScalarType::Mask => MASK_OPS,
    };
    let representation_ops = match ty.scalar {
        ScalarType::Mask => MASK_REPRESENTATION_OPS,
        _ => BASE_OPS,
    };
    let mut ops: Vec<Op> = representation_ops.to_vec();
    for op in base {
        ops.push(*op);
        let common_ops_follow = match ty.scalar {
            ScalarType::Float => op.method == "copysign",
            ScalarType::Int | ScalarType::Unsigned => op.method == "shrv",
            ScalarType::Mask => false,
        };
        if common_ops_follow {
            // Integer precise min/max operations are exposed by `SimdBase`, but
            // forward to the ordinary integer backend operations in `simd_vec_impl`.
            ops.extend(COMMON_BASE_OPS.iter().copied().filter(|op| {
                ty.scalar == ScalarType::Float
                    || !matches!(
                        op.method,
                        "min_precise" | "max_precise" | "reduce_min_precise" | "reduce_max_precise"
                    )
            }));
        }
    }

    if let Some(combined_ty) = ty.combine_operand() {
        ops.push(Op::new(
            "combine",
            OpKind::OwnTrait,
            OpSig::Combine { combined_ty },
            "Combine two vectors into a single vector with twice the width.\n\n`{arg0}` provides the lower elements and `{arg1}` provides the upper elements.",
        ));
    }
    if let Some(half_ty) = ty.split_operand() {
        ops.push(Op::new(
            "split",
            OpKind::OwnTrait,
            OpSig::Split { half_ty },
            "Split a vector into two vectors of half the width.\n\nReturns a tuple of (lower half, upper half).",
        ));
    }
    if ty.scalar == ScalarType::Int {
        ops.push(NEGATE_INT);
    }

    if matches!(
        ty.scalar,
        ScalarType::Int | ScalarType::Unsigned | ScalarType::Float
    ) && ty.n_bits() == 128
    {
        ops.push(Op::new(
            "load_four_interleaved",
            OpKind::AssociatedOnly,
            OpSig::LoadInterleaved {
                block_size: 128,
                block_count: 4,
            },
            "Load four 128-bit vectors from an array with 4-way interleaving.\n\n\
            This is useful e.g. in image processing to turn interleaved RGBA pixels into vectors of each color component.\n\n\
            For example, with 32-bit lanes, memory laid out as\
            `[r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2, r3, g3, b3, a3]` loads as\
            `[[r0, r1, r2, r3], [g0, g1, g2, g3], [b0, b1, b2, b3], [a0, a1, a2, a3]]`.",
        ));
    }

    if matches!(
        ty.scalar,
        ScalarType::Int | ScalarType::Unsigned | ScalarType::Float
    ) && ty.n_bits() == 128
    {
        ops.push(Op::new(
            "store_four_interleaved",
            OpKind::AssociatedOnly,
            OpSig::StoreInterleaved {
                block_size: 128,
                block_count: 4,
            },
            "Store four 128-bit vectors to an array with 4-way interleaving.\n\n\
            This is the inverse of `load_four_interleaved`.\n\n\
            This is useful e.g. in image processing to turn vectors of each color component into interleaved RGBA pixels.\n\n\
            For example, with 32-bit lanes, vectors containing \
            `[[r0, r1, r2, r3], [g0, g1, g2, g3], [b0, b1, b2, b3], [a0, a1, a2, a3]]` get stored as \
            `[r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2, r3, g3, b3, a3]`.",
        ));
    }

    let is_f64 = ty.scalar == ScalarType::Float && ty.scalar_bits == 64;
    if is_f64 {
        let target_ty = ty.narrowed().expect("f64 vectors support narrowing");
        ops.push(Op::new(
            "narrow",
            OpKind::OwnTrait,
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Wrap,
            },
            "Convert the lanes of two `f64` vectors to `f32` and concatenate them into one same-width vector.\n\n\
            Values are rounded to the nearest representable `f32`, with ties resolved to even; overflow produces signed infinity.\
            This is the same as the `as` operator, and follows the IEEE 754 narrowing behavior in round-to-even mode.\n\n\
            `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
        ));
        ops.push(Op::new(
            "saturating_narrow",
            OpKind::OwnTrait,
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Saturate,
            },
            "Convert the lanes of two `f64` vectors to `f32` and concatenate them into one same-width vector.\n\n\
            For floating-point vectors this is identical to `narrow`, including its rounding and overflow behavior.\n\n\
            `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
        ));
        ops.push(Op::new(
            "relaxed_narrow",
            OpKind::OwnTrait,
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Relaxed,
            },
            "Convert the lanes of two `f64` vectors to `f32` and concatenate them into one same-width vector.\n\n\
            For floating-point vectors this is identical to `narrow`, including its rounding and overflow behavior.\n\n\
            `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
        ));
    }

    if let Some(target_ty) = ty.widened() {
        let doc = if ty.scalar == ScalarType::Mask {
            "Widen each boolean lane into two masks of the same logical width, preserving its value.\n\nThe first result contains the lower lanes and the second contains the upper lanes. Masks constructed from integer lanes other than 0 or -1 have unspecified behavior."
        } else if ty.scalar == ScalarType::Float {
            "Widen every `f32` lane exactly into two same-width `f64` vectors.\n\nThe first result contains the widened lower lanes and the second contains the widened upper lanes."
        } else {
            "Widen every lane into two same-width vectors.\n\nThe first result contains the widened lower lanes and the second contains the widened upper lanes."
        };
        ops.push(Op::new(
            "widen",
            OpKind::OwnTrait,
            OpSig::Widen { target_ty },
            doc,
        ));
        if matches!(ty.scalar, ScalarType::Int | ScalarType::Unsigned) {
            ops.push(Op::new(
                "widening_mul",
                OpKind::OwnTrait,
                OpSig::WideningBinary { target_ty },
                "Multiply corresponding integer lanes exactly into twice-wide lanes. The first result contains the lower lanes and the second contains the upper lanes.",
            ));
            ops.push(Op::new(
                "widening_add",
                OpKind::OwnTrait,
                OpSig::WideningBinary { target_ty },
                "Add corresponding integer lanes exactly into twice-wide lanes. The first result contains the lower lanes and the second contains the upper lanes.",
            ));
            ops.push(Op::new(
                "pairwise_widening_add",
                OpKind::OwnTrait,
                OpSig::PairwiseWideningAdd { target_ty },
                "Add adjacent integer lanes exactly into twice-wide lanes.\n\nOutput lane `i` is `widen(a[2*i]) + widen(a[2*i+1])`. The result has half as many lanes, twice the lane width, and unchanged signedness and total bit width. The sum cannot overflow the widened type.\n\nFor example, `[1, 2, 3, 4, 5, 6, 7, 8]` produces `[3, 7, 11, 15]`. See [`SimdIntWiden::pairwise_widening_add`] for supported types and examples.",
            ));
            ops.push(Op::new(
                "pairwise_dot_product",
                OpKind::OwnTrait,
                OpSig::PairwiseDotProduct { target_ty },
                "Multiply corresponding integer lanes exactly in the widened type, then sum adjacent pairs of products.\n\nThe result has half as many lanes, twice the lane width, and unchanged signedness and total bit width. Lane `i` is `widen(a[2*i]) * widen(b[2*i]) + widen(a[2*i+1]) * widen(b[2*i+1])`; addition wraps in the destination type, including in debug builds.\n\nFor example, `[1, 2, 3, 4, 5, 6, 7, 8]` and `[10, 20, 30, 40, 50, 60, 70, 80]` produce `[50, 250, 610, 1130]`. See [`SimdIntWiden::pairwise_dot_product`] for examples.",
            ));
        }
    }

    if ty.scalar == ScalarType::Mask
        && let Some(target_ty) = ty.narrowed()
    {
        ops.push(Op::new(
            "narrow",
            OpKind::OwnTrait,
            OpSig::Narrow {
                target_ty,
                mode: NarrowingMode::Wrap,
            },
            "Narrow each boolean lane of two masks and concatenate them into one mask of the same logical width, preserving each value.\n\n`{arg0}` supplies the lower result lanes and `{arg1}` supplies the upper result lanes. Masks constructed from integer lanes other than 0 or -1 have unspecified behavior.",
        ));
    }

    if !is_f64
        && ty.scalar != ScalarType::Mask
        && let Some(target_ty) = ty.narrowed()
    {
        ops.push(Op::new(
                "narrow",
                OpKind::OwnTrait,
                OpSig::Narrow {
                    target_ty,
                    mode: NarrowingMode::Wrap,
                },
                "Truncate the lanes of two vectors and concatenate them into one same-width vector.\n\nEach lane retains its low destination-width bits. `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
            ));
        ops.push(Op::new(
                "saturating_narrow",
                OpKind::OwnTrait,
                OpSig::Narrow {
                    target_ty,
                    mode: NarrowingMode::Saturate,
                },
                "Narrow the lanes of two vectors with saturation and concatenate them into one same-width vector.\n\nEach lane is clamped to the destination type's range. `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
            ));
        ops.push(Op::new(
                "relaxed_narrow",
                OpKind::OwnTrait,
                OpSig::Narrow {
                    target_ty,
                    mode: NarrowingMode::Relaxed,
                },
                "Narrow the lanes of two vectors using the cheapest operation for the active SIMD backend and concatenate them into one same-width vector.\n\n\
                Inputs must fit in the destination type; in debug mode this function will panic if any of the inputs do not fit. Out-of-range results in release builds produce arbitrary values (but remain memory-safe).\n\n\
                `{arg0}` provides the lower result lanes and `{arg1}` provides the upper result lanes.",
            ));
    }

    match (ty.scalar, ty.scalar_bits) {
        (ScalarType::Float, 32) => {
            ops.push(F32_TO_U32);
            ops.push(F32_TO_U32_PRECISE);
            ops.push(F32_TO_I32);
            ops.push(F32_TO_I32_PRECISE);
        }
        (ScalarType::Unsigned, 32) => ops.push(U32_TO_F32),
        (ScalarType::Int, 32) => ops.push(I32_TO_F32),
        (ScalarType::Float, 64) => {
            ops.push(F64_TO_U64);
            ops.push(F64_TO_U64_PRECISE);
            ops.push(F64_TO_I64);
            ops.push(F64_TO_I64_PRECISE);
        }
        (ScalarType::Unsigned, 64) => ops.push(U64_TO_F64),
        (ScalarType::Int, 64) => ops.push(I64_TO_F64),
        _ => (),
    }

    ops
}

/// Operations on SIMD types that correspond to `core::ops` traits for overloadable operators.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum CoreOpTrait {
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    BitAnd,
    BitOr,
    BitXor,
    Not,
    Shl,
    ShlVectored,
    Shr,
    ShrVectored,
}

impl CoreOpTrait {
    pub(crate) fn trait_name(&self) -> &'static str {
        match self {
            Self::Neg => "Neg",
            Self::Add => "Add",
            Self::Sub => "Sub",
            Self::Mul => "Mul",
            Self::Div => "Div",
            Self::BitAnd => "BitAnd",
            Self::BitOr => "BitOr",
            Self::BitXor => "BitXor",
            Self::Not => "Not",
            Self::Shl | Self::ShlVectored => "Shl",
            Self::Shr | Self::ShrVectored => "Shr",
        }
    }

    pub(crate) fn op_fn(&self) -> &'static str {
        match self {
            Self::BitAnd => "bitand",
            Self::BitOr => "bitor",
            Self::BitXor => "bitxor",
            Self::ShlVectored => "shl",
            Self::ShrVectored => "shr",
            _ => self.simd_name(),
        }
    }

    pub(crate) fn simd_name(&self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::BitAnd => "and",
            Self::BitOr => "or",
            Self::BitXor => "xor",
            Self::Not => "not",
            Self::Shl => "shl",
            Self::ShlVectored => "shlv",
            Self::Shr => "shr",
            Self::ShrVectored => "shrv",
        }
    }

    fn is_unary(&self) -> bool {
        matches!(self, Self::Neg | Self::Not)
    }

    pub(crate) fn trait_bounds(&self) -> impl Iterator<Item = TokenStream> {
        let trait_name = Ident::new(self.trait_name(), Span::call_site());
        let trait_name_assign = format_ident!("{trait_name}Assign");
        match self {
            // Shifts always use a u32 as the shift amount
            Self::Shl | Self::Shr => vec![
                quote! { core::ops::#trait_name<u32, Output = Self> },
                quote! { core::ops::#trait_name_assign<u32> },
            ]
            .into_iter(),
            Self::ShlVectored | Self::ShrVectored => vec![
                quote! { core::ops::#trait_name<Output = Self> },
                quote! { core::ops::#trait_name_assign },
            ]
            .into_iter(),
            _ if self.is_unary() => {
                vec![quote! { core::ops::#trait_name<Output = Self> }].into_iter()
            }
            _ => vec![
                quote! { core::ops::#trait_name<Output = Self> },
                quote! { core::ops::#trait_name_assign },
                quote! { core::ops::#trait_name<Self::Element, Output = Self> },
                quote! { core::ops::#trait_name_assign<Self::Element> },
            ]
            .into_iter(),
        }
    }
}

impl OpSig {
    /// Whether this typed swizzle can be implemented by bitcasting to bytes and forwarding to the
    /// corresponding byte-vector operation.
    pub(crate) fn should_route_swizzle_through_bytes(&self, vec_ty: &VecType) -> bool {
        matches!(
            self,
            Self::SwizzleDynWithinBlocks
                | Self::SwizzleDyn
                | Self::SwizzleDynPrecise
                | Self::ConcatSwizzleDyn
                | Self::ConcatSwizzleDynPrecise
        ) && *vec_ty != vec_ty.bytes_ty()
    }

    /// Determine whether a given operation should defer to its generic implementation, for a given vector type and the
    /// maximum native vector width.
    pub(crate) fn should_use_generic_op(&self, vec_ty: &VecType, native_width: usize) -> bool {
        // These operations need to work on the full vector type.
        if matches!(
            self,
            Self::Split { .. }
                | Self::Combine { .. }
                | Self::LoadInterleaved { .. }
                | Self::StoreInterleaved { .. }
                | Self::MaskFromVector
                | Self::MaskToVector
                | Self::MaskSet
                | Self::UnaryClassify
                | Self::RotateElements { .. }
                | Self::SwizzleDyn
                | Self::SwizzleDynPrecise
                | Self::ConcatSwizzleDyn
                | Self::ConcatSwizzleDynPrecise
                | Self::Compress { .. }
                | Self::Expand { .. }
                | Self::Slide {
                    granularity: SlideGranularity::AcrossBlocks,
                    ..
                }
        ) {
            return false;
        }

        // Keep horizontal backend-specific implementations confined to 128-bit leaves.
        // Wider vectors first combine corresponding lanes of their halves, then recursively
        // reduce the result. This provides a bounded, balanced tree on every backend.
        if matches!(self, Self::Reduce { .. }) && vec_ty.n_bits() > 128 {
            return true;
        }

        // For a block-wise item slide/shift, defer to the non-block-wise version if the operand is 1 block wide anyway
        if let Self::Slide {
            granularity: SlideGranularity::WithinBlocks,
        } = self
            && vec_ty.n_bits() == 128
        {
            return true;
        }

        // Otherwise, defer to split/combine if this is a wider operation than natively supported.
        if vec_ty.n_bits() <= native_width {
            return false;
        }

        true
    }

    fn simd_trait_arg_names(&self) -> &'static [&'static str] {
        match self {
            Self::Splat => &["val"],
            Self::MaskFromBitmask => &["bits"],
            Self::MaskFromVector => &["vector"],
            Self::MaskSet => &["a", "index", "value"],
            Self::Unary
            | Self::Reduce { .. }
            | Self::RotateElements { .. }
            | Self::Split { .. }
            | Self::Cvt { .. }
            | Self::Widen { .. }
            | Self::PairwiseWideningAdd { .. }
            | Self::MaskReduce { .. }
            | Self::MaskToBitmask
            | Self::MaskToVector
            | Self::UnaryClassify => &["a"],
            Self::SwizzleDynWithinBlocks | Self::SwizzleDyn | Self::SwizzleDynPrecise => {
                &["a", "indices"]
            }
            Self::ConcatSwizzleDyn | Self::ConcatSwizzleDynPrecise => &["a", "b", "indices"],
            Self::Compress {
                merge: false,
                bitmask: true,
            }
            | Self::Expand {
                merge: false,
                bitmask: true,
            } => &["values", "bits"],
            Self::Compress {
                merge: true,
                bitmask: true,
            }
            | Self::Expand {
                merge: true,
                bitmask: true,
            } => &["values", "bits", "merge"],
            Self::Compress {
                merge: false,
                bitmask: false,
            }
            | Self::Expand {
                merge: false,
                bitmask: false,
            } => &["values", "mask"],
            Self::Compress {
                merge: true,
                bitmask: false,
            }
            | Self::Expand {
                merge: true,
                bitmask: false,
            } => &["values", "mask", "merge"],
            Self::Binary
            | Self::Compare
            | Self::Combine { .. }
            | Self::Zip { .. }
            | Self::Unzip { .. }
            | Self::Interleave
            | Self::Deinterleave
            | Self::Slide { .. } => &["a", "b"],
            Self::Narrow { .. } | Self::WideningBinary { .. } | Self::PairwiseDotProduct { .. } => {
                &["a", "b"]
            }
            Self::Ternary | Self::Select => &["a", "b", "c"],
            Self::Shift => &["a", "shift"],
            Self::LoadInterleaved { .. } => &["src"],
            Self::StoreInterleaved { .. } => &["vectors", "dest"],
        }
    }

    fn default_vec_trait_arg_names(&self) -> &'static [&'static str] {
        match self {
            Self::Splat => &["simd", "val"],
            Self::LoadInterleaved { .. }
            | Self::StoreInterleaved { .. }
            | Self::MaskFromBitmask
            | Self::MaskToBitmask
            | Self::MaskFromVector
            | Self::MaskToVector
            | Self::MaskSet => &[],
            Self::Compress {
                merge: false,
                bitmask: true,
            }
            | Self::Expand {
                merge: false,
                bitmask: true,
            } => &["self", "bits"],
            Self::Compress {
                merge: true,
                bitmask: true,
            }
            | Self::Expand {
                merge: true,
                bitmask: true,
            } => &["self", "bits", "merge"],
            Self::Compress {
                merge: false,
                bitmask: false,
            }
            | Self::Expand {
                merge: false,
                bitmask: false,
            } => &["self", "mask"],
            Self::Compress {
                merge: true,
                bitmask: false,
            }
            | Self::Expand {
                merge: true,
                bitmask: false,
            } => &["self", "mask", "merge"],
            Self::Unary
            | Self::Reduce { .. }
            | Self::RotateElements { .. }
            | Self::Cvt { .. }
            | Self::MaskReduce { .. }
            | Self::UnaryClassify => &["self"],
            Self::Widen { .. }
            | Self::WideningBinary { .. }
            | Self::PairwiseWideningAdd { .. }
            | Self::PairwiseDotProduct { .. } => &[],
            Self::Narrow { .. } => &[],
            Self::SwizzleDynWithinBlocks | Self::SwizzleDyn | Self::SwizzleDynPrecise => {
                &["self", "indices"]
            }
            Self::ConcatSwizzleDyn | Self::ConcatSwizzleDynPrecise => &["self", "rhs", "indices"],
            Self::Binary
            | Self::Compare
            | Self::Zip { .. }
            | Self::Unzip { .. }
            | Self::Interleave
            | Self::Deinterleave
            | Self::Slide { .. } => &["self", "rhs"],
            Self::Shift => &["self", "shift"],
            Self::Ternary => &["self", "op1", "op2"],
            Self::Select | Self::Split { .. } | Self::Combine { .. } => &[],
        }
    }

    pub(crate) fn forwarding_call_args(
        &self,
        vec_trait_arg_names: &[&'static str],
    ) -> Option<TokenStream> {
        let arg_names = vec_trait_arg_names
            .iter()
            .map(|n| Ident::new(n, Span::call_site()))
            .collect::<Vec<_>>();
        let args = match self {
            Self::Splat => {
                let arg1 = &arg_names[1];
                quote! { #arg1 }
            }
            Self::Unary | Self::Reduce { .. } | Self::MaskReduce { .. } | Self::UnaryClassify => {
                let arg0 = &arg_names[0];
                quote! { #arg0 }
            }
            Self::Binary
            | Self::Compare
            | Self::Combine { .. }
            | Self::Zip { .. }
            | Self::Unzip { .. }
            | Self::Interleave
            | Self::Deinterleave => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                quote! { #arg0, #arg1.simd_into(self.simd) }
            }
            Self::Ternary => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                let arg2 = &arg_names[2];
                quote! { #arg0, #arg1.simd_into(self.simd), #arg2.simd_into(self.simd) }
            }
            Self::ConcatSwizzleDyn | Self::ConcatSwizzleDynPrecise => {
                let arg0 = &arg_names[0];
                let arg1 = &arg_names[1];
                let arg2 = &arg_names[2];
                quote! { #arg0, #arg1.simd_into(self.simd), #arg2.simd_into(self.simd) }
            }
            Self::Select
            | Self::Split { .. }
            | Self::Cvt { .. }
            | Self::Widen { .. }
            | Self::WideningBinary { .. }
            | Self::PairwiseWideningAdd { .. }
            | Self::PairwiseDotProduct { .. }
            | Self::Narrow { .. }
            | Self::Shift
            | Self::RotateElements { .. }
            | Self::MaskFromBitmask
            | Self::MaskToBitmask
            | Self::MaskFromVector
            | Self::MaskToVector
            | Self::MaskSet
            | Self::LoadInterleaved { .. }
            | Self::StoreInterleaved { .. }
            | Self::SwizzleDynWithinBlocks
            | Self::SwizzleDyn
            | Self::SwizzleDynPrecise
            | Self::Slide { .. } => return None,
            Self::Compress {
                merge: false,
                bitmask: true,
            }
            | Self::Expand {
                merge: false,
                bitmask: true,
            } => {
                quote! { self, bits }
            }
            Self::Compress {
                merge: true,
                bitmask: true,
            }
            | Self::Expand {
                merge: true,
                bitmask: true,
            } => {
                quote! { self, bits, merge.simd_into(self.simd) }
            }
            Self::Compress {
                merge: false,
                bitmask: false,
            }
            | Self::Expand {
                merge: false,
                bitmask: false,
            } => {
                quote! { self, mask }
            }
            Self::Compress {
                merge: true,
                bitmask: false,
            }
            | Self::Expand {
                merge: true,
                bitmask: false,
            } => {
                quote! { self, mask, merge.simd_into(self.simd) }
            }
        };
        Some(args)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TyFlavor {
    /// Types for methods in the `Simd` trait; `f32x4<Self>`
    SimdTrait,
    /// Types for methods in the vec trait; `f32x4<S>`
    VecImpl,
}

fn load_interleaved_arg_ty(block_size: u16, block_count: u16, vec_ty: &VecType) -> TokenStream {
    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
    let len = (block_size * block_count) as usize / vec_ty.scalar_bits;
    quote! { &[#scalar; #len] }
}

fn store_interleaved_arg_ty(block_size: u16, block_count: u16, vec_ty: &VecType) -> TokenStream {
    let scalar = vec_ty.scalar.rust(vec_ty.scalar_bits);
    let len = (block_size * block_count) as usize / vec_ty.scalar_bits;
    quote! { &mut [#scalar; #len] }
}
