// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};

use crate::{
    generic::{generic_mask_casts_methods, generic_op},
    ops::{Op, ops_for_type},
    types::{SIMD_TYPES, ScalarType, VecType, type_imports},
};

/// Trait implemented by each SIMD level code generator. The methods on top must be provided by each code generator; the
/// others are provided as default trait methods that call into the non-default ones.
pub(crate) trait Level {
    /// The name of this SIMD level token (e.g. `Neon` or `Sse4_2`).
    fn name(&self) -> &'static str;
    /// The highest vector width, in bits, that SIMD instructions can directly operate on. Operations above this width
    /// will be implemented via split/combine.
    fn native_width(&self) -> usize;
    /// The highest bit width available to *store* vector types in. This is usually the same as [`Level::native_width`],
    /// but may differ if the implementation provides wider vector types than most instructions actually operate on. For
    /// instance, NEON provides tuples of vectors like `int32x4x4_t` up to 512 bits, and the fallback implementation
    /// stores everything as arrays but only operates on 128-bit chunks.
    fn max_block_size(&self) -> usize;
    /// The names of the target features to enable within vectorized code. This goes in the
    /// `#[target_feature(enable = "...")]` attribute.
    ///
    /// If this SIMD level is not runtime-toggleable (for instance, the fallback implementation or WASM SIMD128),
    /// returns `None`.
    fn enabled_target_features(&self) -> Option<&'static str>;
    /// A function that takes a given vector type and returns the corresponding native vector type. For instance,
    /// `f32x8` would map to `__m256` on `Avx2`, and to `[f32; 8]` on `Fallback`. This will never be passed a vector
    /// type *larger* than [`Level::max_block_size`], since [`VecType::aligned_wrapper_ty`] will split those up into
    /// smaller blocks.
    fn arch_ty(&self, vec_ty: &VecType) -> TokenStream;
    /// The associated storage type used by a public SIMD vector for this level.
    ///
    /// Most levels wrap their native storage in an `Aligned*` newtype, but some compact scalar-like
    /// representations, such as AVX-512 masks, can store the native type directly.
    fn arch_storage_ty(&self, vec_ty: &VecType) -> TokenStream {
        vec_ty.aligned_wrapper_ty(|vec_ty| self.arch_ty(vec_ty), self.max_block_size())
    }
    /// The docstring for this SIMD level token.
    fn token_doc(&self) -> &'static str;
    /// Any additional imports or supporting code necessary for the module (for instance, importing
    /// implementation-specific functions from `core::arch`).
    fn make_module_prelude(&self) -> TokenStream;
    /// Inner attributes to place at the top of the generated module.
    fn make_module_attrs(&self) -> TokenStream {
        TokenStream::new()
    }
    /// The body of the SIMD token's inherent `impl` block. By convention, this contains an `assume_supported`
    /// method for constructing a SIMD token whose required target features are checked by the compiler or upheld by an
    /// unsafe caller, or a safe `new` method for constructing a SIMD token that is always supported.
    fn make_impl_body(&self) -> TokenStream;
    /// Generate a single operation's method on the `Simd` implementation.
    fn make_method(&self, op: Op, vec_ty: &VecType) -> TokenStream;

    /// Determine whether an operation should defer to the generic split/combine implementation.
    fn should_use_generic_op(&self, op: &Op, vec_ty: &VecType) -> bool {
        op.sig.should_use_generic_op(vec_ty, self.native_width())
    }

    /// Whether this backend overrides equality-mask inversion with native inequality.
    /// Wider vectors still use the generic split/combine implementation.
    fn has_native_simd_ne(&self, _vec_ty: &VecType) -> bool {
        false
    }

    fn token(&self) -> Ident {
        Ident::new(self.name(), Span::call_site())
    }

    fn kernel_method(
        &self,
        op: Op,
        vec_ty: &VecType,
        body: impl FnOnce(&Ident) -> TokenStream,
    ) -> TokenStream {
        op.simd_trait_kernel_method(self.token(), vec_ty, body)
    }

    /// Override the default lane-array conversion hooks for compact mask storage.
    fn custom_mask_array_conversion(&self, _vec_ty: &VecType) -> Option<TokenStream> {
        None
    }
    /// Override the default mask casts implementation for the given mask types.
    /// This should return only the body of the conversion implementation, not the full method.
    /// The input parameter is called `from`.
    fn custom_mask_cast(&self, from_ty: &VecType, to_ty: &VecType) -> Option<TokenStream> {
        assert_eq!(from_ty.len, to_ty.len);
        None
    }

    fn impl_arch_types(&self) -> TokenStream {
        let level_tok = self.token();
        let mut assoc_types = vec![];
        let mut mask_array_conversions = vec![];
        let mut layout_assertions = vec![];
        for vec_ty in SIMD_TYPES {
            let ty_ident = vec_ty.rust();
            let wrapper_ty = self.arch_storage_ty(vec_ty);
            assoc_types.push(quote! {
                type #ty_ident = #wrapper_ty;
            });
            if let Some(conversion) = self.custom_mask_array_conversion(vec_ty) {
                mask_array_conversions.push(conversion);
            }
            layout_assertions.push(quote! {
                const _: () = crate::support::assert_simd_layout::<
                    #ty_ident<#level_tok>,
                    <#level_tok as ArchTypes>::#ty_ident,
                >(core::mem::offset_of!(#ty_ident<#level_tok>, val));
            });
        }

        quote! {
            impl ArchTypes for #level_tok {
                #( #assoc_types )*
                #( #mask_array_conversions )*
            }
            #( #layout_assertions )*
        }
    }

    /// Any additional supporting code necessary for the module's implementation, but placed *after* the `Simd`
    /// implementation itself.
    fn make_module_footer(&self) -> TokenStream {
        TokenStream::new()
    }

    /// The body of the `Simd::level` function. This can be overridden, e.g. to return `Level::baseline()` if we know a
    /// higher SIMD level is statically enabled.
    fn make_level_body(&self) -> TokenStream {
        let level_tok = self.token();

        quote! {
            Level::#level_tok(self)
        }
    }

    fn should_impl_arch_type_conversion(&self, ty: &VecType) -> bool {
        let n_bits = ty.n_bits();
        n_bits <= self.max_block_size() && n_bits >= self.native_width()
    }

    fn should_use_bitmask_arch_type_conversion(&self, _ty: &VecType) -> bool {
        false
    }

    fn custom_arch_type_conversion(&self, _ty: &VecType) -> Option<TokenStream> {
        None
    }

    fn make_simd_impl(&self) -> TokenStream {
        let level_tok = self.token();
        let native_width = self.native_width();
        let mut methods = vec![];
        for vec_ty in SIMD_TYPES {
            for op in ops_for_type(vec_ty) {
                if op.method == "simd_ne" && self.has_native_simd_ne(vec_ty) {
                    // Recurse through native inequality for wide vectors, rather than
                    // inheriting the default that negates a (possibly wide) equality.
                    let method = if self.should_use_generic_op(&op, vec_ty) {
                        generic_op(&op, vec_ty)
                    } else {
                        self.make_method(op, vec_ty)
                    };
                    if !method.is_empty() {
                        methods.push(method);
                    }
                    continue;
                }
                // Unsigned absolute value uses the identity default at every width.
                if (matches!(op.method, "abs" | "saturating_abs" | "saturating_neg")
                    && vec_ty.scalar == ScalarType::Unsigned)
                    || op.method == "simd_ne"
                    || op.sig.should_route_swizzle_through_bytes(vec_ty)
                    || op.reversed_compare_method().is_some()
                    || self.should_use_generic_op(&op, vec_ty)
                {
                    continue;
                }

                let cfg_attr = op.cfg_attr();
                let method = self.make_method(op, vec_ty);
                if !method.is_empty() {
                    methods.push(quote! {
                        #cfg_attr
                        #method
                    });
                }
            }
        }

        methods.extend(generic_mask_casts_methods(false, |from_ty, to_ty| {
            self.custom_mask_cast(from_ty, to_ty)
        }));

        let vectorize_body = if let Some(target_features) = self.enabled_target_features() {
            let vectorize = format_ident!("vectorize_{}", self.name().to_ascii_lowercase());
            quote! {
                #[inline]
                #[target_feature(enable = #target_features)]
                fn #vectorize<F: FnOnce() -> R, R>(f: F) -> R {
                    f()
                }
                unsafe { #vectorize(f) }
            }
        } else {
            // This SIMD level doesn't require a target-feature transition. Keep the same
            // inline-friendly helper shape as the target-feature-enabled implementations.
            quote! {
                #[inline]
                fn vectorize_inner<F: FnOnce() -> R, R>(f: F) -> R {
                    f()
                }
                vectorize_inner(f)
            }
        };

        let level_body = self.make_level_body();

        let mut assoc_types = vec![];
        for (scalar, scalar_bits) in [
            (ScalarType::Float, 32),
            (ScalarType::Float, 64),
            (ScalarType::Unsigned, 8),
            (ScalarType::Int, 8),
            (ScalarType::Unsigned, 16),
            (ScalarType::Int, 16),
            (ScalarType::Unsigned, 32),
            (ScalarType::Int, 32),
            (ScalarType::Unsigned, 64),
            (ScalarType::Int, 64),
            (ScalarType::Mask, 8),
            (ScalarType::Mask, 16),
            (ScalarType::Mask, 32),
            (ScalarType::Mask, 64),
        ] {
            let native_width_ty = VecType::new(scalar, scalar_bits, native_width / scalar_bits);
            let name = native_width_ty.rust();
            let native_width_name = scalar.native_width_name(scalar_bits);
            assoc_types.push(quote! {
                type #native_width_name = #name<Self>;
            });
        }

        quote! {
            impl Simd for #level_tok {
                #( #assoc_types )*

                #[inline(always)]
                fn level(self) -> Level {
                    #level_body
                }

                // We use #[inline] rather than #[inline(always)] deliberately.
                //
                // Using #[inline(always)] results in both #vectorize_body
                // and the outer function always being inlined,
                // despite #vectorize_body carrying a weaker #[inline],
                // causing extreme code bloat.
                //
                // The exact cause is difficult to determine with certainty,
                // but it looks as if the LLVM inliner walks the call tree
                // from the leaves to the root, so it first inlines
                // #vectorize_body into vectorize() and then feels bound
                // by the outer #[inline(always)].
                #[inline]
                fn vectorize<F: FnOnce() -> R, R>(self, f: F) -> R {
                    #vectorize_body
                }

                #(
                    #[inline(always)]
                    #methods
                )*
            }
        }
    }

    fn make_type_impl(&self) -> TokenStream {
        let mut result = vec![];
        for ty in SIMD_TYPES {
            // If n_bits is below our native width (e.g. 128 bits for AVX2), another module will have already
            // implemented the conversion.
            if !self.should_impl_arch_type_conversion(ty) {
                continue;
            }
            let simd = ty.rust();
            let arch = self.arch_ty(ty);
            let type_impl = if let Some(type_impl) = self.custom_arch_type_conversion(ty) {
                type_impl
            } else if self.should_use_bitmask_arch_type_conversion(ty) {
                assert_eq!(
                    ty.scalar,
                    ScalarType::Mask,
                    "bitmask arch type conversions are only valid for mask types"
                );
                quote! {
                    impl<S: Simd> SimdFrom<#arch, S> for #simd<S> {
                        #[inline(always)]
                        fn simd_from(simd: S, arch: #arch) -> Self {
                            Self::from_bitmask(simd, u64::from(arch))
                        }
                    }
                    impl<S: Simd> From<#simd<S>> for #arch {
                        #[inline(always)]
                        #[allow(trivial_numeric_casts, reason = "generated uniformly for all __mmask widths")]
                        fn from(value: #simd<S>) -> Self {
                            value.to_bitmask() as #arch
                        }
                    }
                }
            } else {
                quote! {
                impl<S: Simd> SimdFrom<#arch, S> for #simd<S> {
                    #[inline(always)]
                    fn simd_from(simd: S, arch: #arch) -> Self {
                        Self {
                            val: crate::transmute::checked_transmute_copy(&arch),
                            simd
                        }
                    }
                }
                impl<S: Simd> From<#simd<S>> for #arch {
                    #[inline(always)]
                    fn from(value: #simd<S>) -> Self {
                        crate::transmute::checked_transmute_copy(&value.val)
                    }
                }
                }
            };
            result.push(type_impl);
        }
        quote! {
            #( #result )*
        }
    }

    fn make_module(&self) -> TokenStream {
        let level_tok = self.token();
        let token_doc = self.token_doc();
        let imports = type_imports();
        let module_attrs = self.make_module_attrs();
        let module_prelude = self.make_module_prelude();
        let impl_body = self.make_impl_body();
        let arch_types_impl = self.impl_arch_types();
        let simd_impl = self.make_simd_impl();
        let ty_impl = self.make_type_impl();
        let footer = self.make_module_footer();

        quote! {
            #module_attrs

            use crate::{prelude::*, seal::Seal, arch_types::ArchTypes, Level};

            #imports

            #module_prelude

            #[doc = #token_doc]
            #[doc = "# Browsing the documentation"]
            #[doc = "The method list on this struct is very verbose."]
            #[doc = "A better way to browse the docs is by looking at vector types such as [`u32x4`], [`f32x4`] or [`mask32x4`]."]
            #[doc = "They include all the operations listed here, and also provide some additional convenience methods."]
            #[derive(Clone, Copy, Debug)]
            pub struct #level_tok {
                _private: (),
            }

            impl #level_tok {
                #impl_body
            }

            impl Seal for #level_tok {}

            impl ExtractToken for #level_tok {
                type S = Self;

                #[inline]
                fn token(&self) -> Self {
                    *self
                }
            }

            #arch_types_impl

            #simd_impl

            #ty_impl

            #footer
        }
    }
}
