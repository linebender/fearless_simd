// Copyright 2025 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use crate::types::{ScalarType, VecType};
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;

pub(crate) fn translate_op(op: &str, is_float: bool) -> Option<&'static str> {
    Some(match op {
        "abs" => {
            if is_float {
                "abs"
            } else {
                "wrapping_abs"
            }
        }
        "saturating_abs" => "saturating_abs",
        "copysign" => "copysign",
        "neg" => {
            if is_float {
                "neg"
            } else {
                "wrapping_neg"
            }
        }
        "saturating_neg" => "saturating_neg",
        "floor" => "floor",
        "ceil" => "ceil",
        "round_ties_even" => "round_ties_even",
        "round" => "round",
        "fract" => "fract",
        "trunc" => "trunc",
        "sqrt" => "sqrt",
        "to_degrees" => "to_degrees",
        "to_radians" => "to_radians",
        "add" => {
            if is_float {
                "add"
            } else {
                "wrapping_add"
            }
        }
        "saturating_add" => "saturating_add",
        "saturating_sub" => "saturating_sub",
        "sub" => {
            if is_float {
                "sub"
            } else {
                "wrapping_sub"
            }
        }
        "mul" => {
            if is_float {
                "mul"
            } else {
                "wrapping_mul"
            }
        }
        "div" => "div",
        "simd_eq" => "eq",
        "simd_lt" => "lt",
        "simd_le" => "le",
        "simd_ge" => "ge",
        "simd_gt" => "gt",
        "not" => "not",
        "and" => "bitand",
        "or" => "bitor",
        "xor" => "bitxor",
        "shr" | "shrv" => "wrapping_shr",
        "shl" | "shlv" => "wrapping_shl",
        "swap_bytes" => "swap_bytes",
        "reverse_bits" => "reverse_bits",
        "max" => "max",
        "min" => "min",
        "max_precise" => "max",
        "min_precise" => "min",
        "clamp" => "clamp_debug",
        "mul_add_precise" => "mul_add",
        _ => return None,
    })
}

pub(crate) fn simple_intrinsic(name: &str, ty: &VecType) -> TokenStream {
    let ty_prefix = ty.scalar.rust(ty.scalar_bits);
    let ident = Ident::new(name, Span::call_site());

    quote! {#ty_prefix::#ident}
}

pub(crate) fn expr(op: &str, ty: &VecType, args: &[TokenStream]) -> TokenStream {
    let Some(translated) = translate_op(op, ty.scalar == ScalarType::Float) else {
        unimplemented!("missing {op}");
    };

    let intrinsic = simple_intrinsic(translated, ty);
    quote! { #intrinsic ( #( #args ),* ) }
}
