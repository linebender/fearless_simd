// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use proc_macro2::{Ident, Literal, Span, TokenStream};
use quote::{format_ident, quote};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ScalarType {
    Float,
    Unsigned,
    Int,
    Mask,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct VecType {
    pub scalar: ScalarType,
    pub scalar_bits: usize,
    pub len: usize,
}

impl ScalarType {
    pub(crate) fn prefix(self) -> &'static str {
        match self {
            Self::Float => "f",
            Self::Unsigned => "u",
            Self::Int | Self::Mask => "i",
        }
    }

    pub(crate) fn rust_name(&self, scalar_bits: usize) -> String {
        format!("{}{}", self.prefix(), scalar_bits)
    }

    pub(crate) fn rust(&self, scalar_bits: usize) -> TokenStream {
        let ident = Ident::new(&self.rust_name(scalar_bits), Span::call_site());
        quote! { #ident }
    }

    pub(crate) fn native_width_name(&self, scalar_bits: usize) -> Ident {
        let prefix = match self {
            Self::Float => "f",
            Self::Unsigned => "u",
            Self::Int => "i",
            Self::Mask => "mask",
        };
        format_ident!("{}{}s", prefix, scalar_bits)
    }
}

impl VecType {
    pub(crate) const fn new(scalar: ScalarType, scalar_bits: usize, len: usize) -> Self {
        Self {
            scalar,
            scalar_bits,
            len,
        }
    }

    pub(crate) fn n_bits(&self) -> usize {
        self.scalar_bits * self.len
    }

    pub(crate) fn align(&self) -> usize {
        self.n_bits() / 8
    }

    /// Name of the type, as in `f32x4`
    pub(crate) fn rust_name(&self) -> String {
        let scalar = match self.scalar {
            ScalarType::Float => "f",
            ScalarType::Unsigned => "u",
            ScalarType::Int => "i",
            ScalarType::Mask => "mask",
        };
        format!("{}{}x{}", scalar, self.scalar_bits, self.len)
    }

    /// Returns type without the `<S>`.
    pub(crate) fn rust(&self) -> TokenStream {
        let ident = Ident::new(&self.rust_name(), Span::call_site());
        quote! { #ident }
    }

    pub(crate) fn array_name(&self) -> String {
        format!("[{}; {}]", self.scalar.rust(self.scalar_bits), self.len)
    }

    pub(crate) fn scalar_rust(&self) -> TokenStream {
        self.scalar.rust(self.scalar_bits)
    }

    /// Returns the name of the `Aligned{128/256/512}` wrapper for this vector type, used to wrap native vector types or
    /// arrays of them.
    pub(crate) fn aligned_wrapper(&self) -> TokenStream {
        let aligned = format_ident!("Aligned{}", self.n_bits());
        quote! { crate::support::#aligned }
    }

    /// Returns the native vector type wrapped by the `Aligned` wrapper. This could be a single native vector type or an
    /// array of them.
    pub(crate) fn wrapped_native_ty(
        &self,
        arch_ty: impl Fn(&Self) -> TokenStream,
        max_block_size: usize,
    ) -> TokenStream {
        let block_size = self.n_bits().min(max_block_size);
        let block_count = self.n_bits() / block_size;
        let native_block_ty =
            Self::new(self.scalar, self.scalar_bits, block_size / self.scalar_bits);
        let native_block_ty_ident = arch_ty(&native_block_ty);
        if self.n_bits() == block_size {
            quote! { #native_block_ty_ident }
        } else {
            quote! { [#native_block_ty_ident; #block_count] }
        }
    }

    /// Returns the full type name for this vector's `Aligned` wrapper, including the type parameter.
    pub(crate) fn aligned_wrapper_ty(
        &self,
        arch_ty: impl Fn(&Self) -> TokenStream,
        max_block_size: usize,
    ) -> TokenStream {
        let newtype = self.aligned_wrapper();
        let native_ty = self.wrapped_native_ty(arch_ty, max_block_size);
        quote! { #newtype<#native_ty> }
    }

    /// Returns a type of the same bit width and element width, but a different element type.
    pub(crate) fn cast(&self, dst_scalar: ScalarType) -> Self {
        Self::new(dst_scalar, self.scalar_bits, self.len)
    }

    /// Returns a type of the same bit width, but a different element type and element width.
    pub(crate) fn reinterpret(&self, dst_scalar: ScalarType, dst_scalar_bits: usize) -> Self {
        Self::new(dst_scalar, dst_scalar_bits, self.n_bits() / dst_scalar_bits)
    }

    /// Returns the same-width vector produced by widening each lane of this vector.
    pub(crate) fn widened(&self) -> Option<Self> {
        let can_widen = match self.scalar {
            ScalarType::Unsigned | ScalarType::Int | ScalarType::Mask => self.scalar_bits < 64,
            ScalarType::Float => self.scalar_bits == 32,
        };
        if !can_widen {
            return None;
        }
        Some(self.reinterpret(self.scalar, self.scalar_bits * 2))
    }

    /// Returns the same-width vector produced by narrowing each lane of two vectors of this type.
    pub(crate) fn narrowed(&self) -> Option<Self> {
        let can_narrow = match self.scalar {
            ScalarType::Unsigned | ScalarType::Int | ScalarType::Mask => self.scalar_bits > 8,
            ScalarType::Float => self.scalar_bits == 64,
        };
        if !can_narrow {
            return None;
        }
        Some(self.reinterpret(self.scalar, self.scalar_bits / 2))
    }

    pub(crate) fn mask_ty(&self) -> Self {
        Self::new(ScalarType::Mask, self.scalar_bits, self.len)
    }

    pub(crate) fn block_ty(&self) -> Self {
        Self::new(self.scalar, self.scalar_bits, 128 / self.scalar_bits)
    }

    pub(crate) fn bytes_ty(&self) -> Self {
        Self::new(ScalarType::Unsigned, 8, self.n_bits() / 8)
    }

    pub(crate) fn split_operand(&self) -> Option<Self> {
        if self.n_bits() <= 128 {
            return None;
        }
        let n2 = self.len / 2;
        Some(Self::new(self.scalar, self.scalar_bits, n2))
    }

    pub(crate) fn combine_operand(&self) -> Option<Self> {
        if self.n_bits() >= 512 {
            return None;
        }
        let n2 = self.len * 2;
        Some(Self::new(self.scalar, self.scalar_bits, n2))
    }

    pub(crate) fn docstring(&self) -> String {
        let len = self.len;
        if self.scalar == ScalarType::Mask {
            let scalar_bits = self.scalar_bits;
            let rust_name = self.rust_name();
            let lane_example = (0..self.len)
                .map(|i| if i == 0 { "-1" } else { "0" })
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "A SIMD mask of {len} logical lanes corresponding to {scalar_bits}-bit vector elements.\n\n\
                The storage representation of this type is intentionally opaque and may vary depending on the SIMD level.\n\n\
                You can construct this mask type using the [`Self::splat`], [`Self::from_bitmask`], [`Self::from_slice`], and [`Self::simd_from`] methods.\n\n\
                ```rust\n\
# use fearless_simd::{{prelude::*, {rust_name}}};
fn construct_mask<S: Simd>(simd: S) {{
    // From a single boolean value:
    let a = {rust_name}::splat(simd, true);
    let b = {rust_name}::simd_from(simd, true);

    // From signed integer mask lanes:
    let c = {rust_name}::from_slice(simd, &[{lane_example}]);
    let d = {rust_name}::simd_from(simd, [{lane_example}]);

    // From a compact bitmask (same mask as above, least significant bit maps to lane 0):
    let e = {rust_name}::from_bitmask(simd, 0b0001);

    // By setting individual lanes:
    let mut f = {rust_name}::splat(simd, false);
    f.set(0, true);
}}
```",
            )
        } else {
            let scalar_name = self.scalar.rust_name(self.scalar_bits);
            let block_ty = self.block_ty();
            let rust_name = self.rust_name();
            let array_name = self.array_name();
            let align = self.align();

            let (splat_example, many_example_literals): (String, Vec<String>) = match self.scalar {
                ScalarType::Float => {
                    let start = 1.0;
                    let values = (0..self.len)
                        .map(|n| Literal::f64_unsuffixed(n as f64 + start).to_string())
                        .collect();
                    (Literal::f64_unsuffixed(start).to_string(), values)
                }
                ScalarType::Unsigned | ScalarType::Int => {
                    let start = 1;
                    let values = (0..self.len)
                        .map(|n| Literal::usize_unsuffixed(n + start).to_string())
                        .collect();
                    (Literal::usize_unsuffixed(start).to_string(), values)
                }
                ScalarType::Mask => unreachable!(),
            };
            let many_example = many_example_literals.join(", ");

            let block_example = if &block_ty != self {
                let block_example = many_example_literals[0..block_ty.len].join(", ");
                let block_name = block_ty.rust_name();
                format!(
                    "
    # use fearless_simd::{block_name};
    // From `Self::Block`:
    let f = {rust_name}::block_splat({block_name}::simd_from(simd, [{block_example}]));"
                )
            } else {
                String::new()
            };

            format!(
                "A SIMD vector of {len} [`{scalar_name}`] elements.\n\n\
                This type's memory layout is identical to that of [`{array_name}`](prim@array), except that it is aligned to {align} bytes.\n\n\
                You may construct this vector type using the [`Self::splat`], [`Self::from_slice`], [`Self::simd_from`], [`Self::from_fn`], and [`Self::block_splat`] methods.\n\n\
                ```rust\n\
# use fearless_simd::{{prelude::*, {rust_name}}};
fn construct_simd<S: Simd>(simd: S) {{
    // From a single scalar value:
    let a = {rust_name}::splat(simd, {splat_example});
    let b = {rust_name}::simd_from(simd, {splat_example});

    // From a slice:
    let c = {rust_name}::from_slice(simd, &[{many_example}]);

    // From an array:
    let d = {rust_name}::simd_from(simd, [{many_example}]);

    // From an element-wise function:
    let e = {rust_name}::from_fn(simd, |i| i as {scalar_name});\
    {block_example}
}}
```")
        }
    }
}

pub(crate) const SIMD_TYPES: &[VecType] = &[
    // 128 bit types
    VecType::new(ScalarType::Float, 32, 4),
    VecType::new(ScalarType::Int, 8, 16),
    VecType::new(ScalarType::Unsigned, 8, 16),
    VecType::new(ScalarType::Mask, 8, 16),
    VecType::new(ScalarType::Int, 16, 8),
    VecType::new(ScalarType::Unsigned, 16, 8),
    VecType::new(ScalarType::Mask, 16, 8),
    VecType::new(ScalarType::Int, 32, 4),
    VecType::new(ScalarType::Unsigned, 32, 4),
    VecType::new(ScalarType::Mask, 32, 4),
    VecType::new(ScalarType::Float, 64, 2),
    VecType::new(ScalarType::Int, 64, 2),
    VecType::new(ScalarType::Unsigned, 64, 2),
    VecType::new(ScalarType::Mask, 64, 2),
    // 256 bit types
    VecType::new(ScalarType::Float, 32, 8),
    VecType::new(ScalarType::Int, 8, 32),
    VecType::new(ScalarType::Unsigned, 8, 32),
    VecType::new(ScalarType::Mask, 8, 32),
    VecType::new(ScalarType::Int, 16, 16),
    VecType::new(ScalarType::Unsigned, 16, 16),
    VecType::new(ScalarType::Mask, 16, 16),
    VecType::new(ScalarType::Int, 32, 8),
    VecType::new(ScalarType::Unsigned, 32, 8),
    VecType::new(ScalarType::Mask, 32, 8),
    VecType::new(ScalarType::Float, 64, 4),
    VecType::new(ScalarType::Int, 64, 4),
    VecType::new(ScalarType::Unsigned, 64, 4),
    VecType::new(ScalarType::Mask, 64, 4),
    // 512 bit types
    VecType::new(ScalarType::Float, 32, 16),
    VecType::new(ScalarType::Int, 8, 64),
    VecType::new(ScalarType::Unsigned, 8, 64),
    VecType::new(ScalarType::Mask, 8, 64),
    VecType::new(ScalarType::Int, 16, 32),
    VecType::new(ScalarType::Unsigned, 16, 32),
    VecType::new(ScalarType::Mask, 16, 32),
    VecType::new(ScalarType::Int, 32, 16),
    VecType::new(ScalarType::Unsigned, 32, 16),
    VecType::new(ScalarType::Mask, 32, 16),
    VecType::new(ScalarType::Float, 64, 8),
    VecType::new(ScalarType::Int, 64, 8),
    VecType::new(ScalarType::Unsigned, 64, 8),
    VecType::new(ScalarType::Mask, 64, 8),
];

pub(crate) fn type_imports() -> TokenStream {
    let mut imports = vec![];
    for ty in SIMD_TYPES {
        let ident = ty.rust();
        imports.push(quote! { #ident });
    }
    quote! {
        use crate::{ #( #imports ),* };
    }
}

pub(crate) fn simd_mask_types() -> impl Iterator<Item = &'static VecType> {
    SIMD_TYPES.iter().filter(|ty| ty.scalar == ScalarType::Mask)
}
