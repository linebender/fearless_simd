//! Tests enforcing that generic code still compiles

// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

#![expect(dead_code, reason = "Compile only tests")]

use fearless_simd::{Level, dispatch, f32x4, f64x2, prelude::*};

// Ensure that we can cast between generic native-width vectors
fn generic_cast<S: Simd>(x: S::f32s) -> S::u32s {
    x.to_int()
}

fn generic_f64_to_u64<S: Simd>(x: S::f64s) -> S::u64s {
    x.to_int()
}

fn generic_f64_to_i64<S: Simd>(x: S::f64s) -> S::i64s {
    x.to_int()
}

fn generic_f64_to_u64_precise<S: Simd>(x: S::f64s) -> S::u64s {
    x.to_int_precise()
}

fn generic_f64_to_i64_precise<S: Simd>(x: S::f64s) -> S::i64s {
    x.to_int_precise()
}

fn generic_u64_to_f64<S: Simd>(x: S::u64s) -> S::f64s {
    x.to_float()
}

fn generic_i64_to_f64<S: Simd>(x: S::i64s) -> S::f64s {
    x.to_float()
}

// Ensure absolute value is available with only a numeric base trait bound.
fn generic_abs<S: Simd, V: SimdBase<S>>(value: V) -> V {
    value.abs()
}

// Inequality is available for generic numeric vectors, masks, and native-width vectors.
fn generic_simd_ne<S: Simd, V: SimdBase<S>>(lhs: V, rhs: V) -> V::Mask {
    lhs.simd_ne(rhs)
}

fn generic_mask_simd_ne<S: Simd, M: SimdMask<S>>(lhs: M, rhs: M) -> M {
    lhs.simd_ne(rhs)
}

fn generic_native_simd_ne<S: Simd>(lhs: S::f32s, rhs: S::f32s) -> S::mask32s {
    lhs.simd_ne(rhs)
}

// Ensure that integer operations exposed through `SimdInt` are available to generic code.
fn generic_saturating_add<S: Simd, V: SimdInt<S>>(lhs: V, rhs: V) -> V {
    lhs.saturating_add(rhs)
}

fn generic_saturating_sub<S: Simd, V: SimdInt<S>>(lhs: V, rhs: V) -> V {
    lhs.saturating_sub(rhs)
}

// Ensure that a generic vector's byte representation is itself a same-token
// byte vector whose byte representation is idempotent.
fn generic_bytes<S: Simd, V: SimdBase<S>>(value: V) -> V {
    let simd = value.token();
    let bytes = value.to_bytes();
    let bytes =
        <V::Bytes as SimdBase<S>>::from_slice(simd, <V::Bytes as SimdBase<S>>::as_slice(&bytes));
    let _: u8 = bytes[0];
    let bytes: V::Bytes = bytes.to_bytes();
    let bytes: V::Bytes = bytes.bitcast();
    V::from_bytes(bytes)
}

fn generic_bytes_idempotent<T: Bytes>(bytes: T::Bytes) -> T::Bytes {
    bytes.to_bytes()
}

fn generic_float_bits<S: Simd, F: SimdFloat<S, Element = f32>>(x: F) -> F {
    F::from_bits(x.to_bits())
}

fn generic_float_bits_operations<S: Simd, F: SimdFloat<S, Element = f32>>(x: F) -> F {
    let bits = x.to_bits();
    const ABS_MASK: u32 = 0x7FFF_FFFF;
    F::from_bits(bits & ABS_MASK)
}

fn generic_int_signed_cast_roundtrip<S: Simd, T: SimdInt<S>>(x: T) -> T::Signed {
    x.cast_unsigned().cast_signed()
}
fn generic_int_signed_cast_idempotent<S: Simd, T: SimdInt<S>>(x: T::Unsigned) -> T::Unsigned {
    x.cast_unsigned()
}
fn generic_int_signed_cast_native_i32_to_u32<S: Simd>(
    x: <i32 as SimdIntElement>::Native<S>,
) -> <u32 as SimdIntElement>::Native<S> {
    x.cast_unsigned()
}

// Ensure that a generic vector's mask can select between vectors of that type
fn generic_select<S: Simd, V: SimdBase<S>>(mask: V::Mask, if_true: V, if_false: V) -> V {
    mask.select(if_true, if_false)
}

// Ensure that elements can be copied out of a generic vector
fn generic_first<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector[0]
}

// Ensure that horizontal min/max works generically
fn generic_reduce_min<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_min()
}

fn generic_reduce_max<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_max()
}

fn generic_reduce_min_precise<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_min_precise()
}

fn generic_reduce_max_precise<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_max_precise()
}

// Ensure that a generic numeric vector can be reduced to its element type.
fn generic_reduce_sum<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_sum()
}

fn generic_reduce_product<S: Simd, V: SimdBase<S>>(vector: V) -> V::Element {
    vector.reduce_product()
}

// Ensure that a generic vector's 128-bit block is its own block
fn generic_block_splat<S: Simd, V: SimdBase<S>>(block: V::Block) -> V::Block {
    V::Block::block_splat(block)
}

// Ensure that a generic four-way interleaved workload can iterate over a scalar slice.
// This color transform swaps the red and blue channels of complete RGBA pixels.
fn generic_four_interleaved_color_transform<S: Simd, V: SimdInterleaved<S>>(
    simd: S,
    pixels: &mut [V::Element],
) {
    let mut chunks = pixels.chunks_exact_mut(V::LEN * 4);
    for chunk in &mut chunks {
        let [red, green, blue, alpha] = V::load_four_interleaved(simd, chunk);
        V::store_four_interleaved([blue, green, red, alpha], chunk);
    }

    for pixel in chunks.into_remainder().as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
}

// Ensure that a mask lane's signed integer encoding type is its own mask lane encoding type
fn generic_mask_lane_encoding_idempotent<E: SimdElement>(
    lane_encoding: E::Mask,
) -> <E::Mask as SimdElement>::Mask {
    lane_encoding
}

// Ensure that combining and then splitting generic vectors returns the original type
fn generic_combine_split<S: Simd, V: SimdCombine<S>>(left: V, right: V) -> (V, V) {
    left.combine(right).split()
}

// Ensure that splitting and then combining a generic vector returns the original type
fn generic_split_combine<S: Simd, V: SimdSplit<S>>(vector: V) -> V {
    let (left, right) = vector.split();
    left.combine(right)
}

// Ensure widening and narrowing can be expressed using only the bespoke generic traits.
fn generic_widen_narrow<S: Simd, V: SimdWiden<S>>(vector: V) -> V {
    let (low, high) = vector.widen();
    low.narrow(high)
}

fn generic_saturating_widen_narrow<S: Simd, V: SimdWiden<S>>(vector: V) -> V {
    let (low, high) = vector.widen();
    low.saturating_narrow(high)
}

fn generic_narrow<S: Simd, V: SimdNarrow<S>>(low: V, high: V) -> V::Narrowed {
    low.narrow(high)
}

fn generic_saturating_narrow<S: Simd, V: SimdNarrow<S>>(low: V, high: V) -> V::Narrowed {
    low.saturating_narrow(high)
}

// Vector conversion bounds also expose mask conversions and their exact result types.
fn generic_widen_mask<S: Simd, V: SimdWiden<S>>(value: V) {
    #![allow(unused_variables, reason = "compile-only test")]

    let mask = V::Mask::splat(value.token(), true);

    let (low, high) = value.widen();
    let (mask_low, mask_high) = mask.widen();
}

// Ensure the native-width associated-type bounds expose every adjacent relationship without
// additional where-clauses.
fn generic_native_width_widen<S: Simd>(value: S::u8s) -> (S::u16s, S::u16s) {
    value.widen()
}

fn generic_native_width_narrow<S: Simd>(low: S::i64s, high: S::i64s) -> S::i32s {
    low.narrow(high)
}

fn generic_native_width_saturating_narrow<S: Simd>(low: S::u32s, high: S::u32s) -> S::u16s {
    low.saturating_narrow(high)
}

fn generic_fixed_width_float_widen<S: Simd>(value: f32x4<S>) -> (f64x2<S>, f64x2<S>) {
    value.widen()
}

fn generic_fixed_width_float_narrow<S: Simd>(low: f64x2<S>, high: f64x2<S>) -> f32x4<S> {
    low.narrow(high)
}

fn generic_native_width_float_widen<S: Simd>(value: S::f32s) -> (S::f64s, S::f64s) {
    value.widen()
}

fn generic_native_width_float_narrow<S: Simd>(low: S::f64s, high: S::f64s) -> S::f32s {
    low.narrow(high)
}

fn generic_native_width_float_saturating_narrow<S: Simd>(low: S::f64s, high: S::f64s) -> S::f32s {
    low.saturating_narrow(high)
}

// Ensure that a generic vector can round-trip through its associated array type
fn generic_array_roundtrip<S: Simd, V: SimdBase<S>>(vector: V) -> V {
    fn require_debug<T: core::fmt::Debug>(_: &T) {}

    let simd = vector.token();
    let mut vector = vector;
    let mut array = vector.to_array();
    let array_copy = array;
    #[expect(clippy::clone_on_copy, reason = "Deliberate test")]
    let array_clone = array.clone();
    require_debug(&array_clone);
    let _: Option<V::Element> = array_clone.into_iter().next();
    let _: &[V::Element] = array.as_ref();
    let _: &mut [V::Element] = array.as_mut();
    let _: &V::Array = vector.as_array();
    let _: &mut V::Array = vector.as_mut_array();
    let _ = V::load_array_ref(simd, &array_copy);
    vector.store_array(&mut array);
    V::load_array(simd, array)
}

// Ensure that `SimdInt` exposes scalar arithmetic on its element type without
// requiring a repeated `T::Element: SimdIntElement` bound.
#[expect(clippy::op_ref, reason = "Deliberately test operations by reference")]
fn generic_int_element_arithmetic<S: Simd, T: SimdInt<S>>(
    value: T::Element,
    shift: usize,
) -> T::Element {
    let one = T::Element::from(true);
    let by_value = ((value + one) << shift) - one;
    let by_reference = ((value + &one) << &shift) - &one;
    (by_value & value) | (by_reference ^ &value)
}

// Each scalar mapping must be exactly the existing native-width associated type.
fn native_f32_mapping<S: Simd>(value: <f32 as SimdFloatElement>::Native<S>) -> S::f32s {
    value
}

fn native_f64_mapping<S: Simd>(value: <f64 as SimdFloatElement>::Native<S>) -> S::f64s {
    value
}

fn native_u8_mapping<S: Simd>(value: <u8 as SimdIntElement>::Native<S>) -> S::u8s {
    value
}

fn native_u16_mapping<S: Simd>(value: <u16 as SimdIntElement>::Native<S>) -> S::u16s {
    value
}

fn native_u32_mapping<S: Simd>(value: <u32 as SimdIntElement>::Native<S>) -> S::u32s {
    value
}

fn native_u64_mapping<S: Simd>(value: <u64 as SimdIntElement>::Native<S>) -> S::u64s {
    value
}

fn native_i8_mapping<S: Simd>(value: <i8 as SimdIntElement>::Native<S>) -> S::i8s {
    value
}

fn native_i16_mapping<S: Simd>(value: <i16 as SimdIntElement>::Native<S>) -> S::i16s {
    value
}

fn native_i32_mapping<S: Simd>(value: <i32 as SimdIntElement>::Native<S>) -> S::i32s {
    value
}

fn native_i64_mapping<S: Simd>(value: <i64 as SimdIntElement>::Native<S>) -> S::i64s {
    value
}

#[test]
fn native_f32_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdFloatElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).sqrt()[0]
    }

    fn run<T: SimdFloatElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0.0_f32), 0.0);
        assert_eq!(run(level, 4.0_f32), 2.0);
        assert_eq!(run(level, 9.0_f32), 3.0);
    }
}

#[test]
fn native_f64_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdFloatElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).sqrt()[0]
    }

    fn run<T: SimdFloatElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0.0_f64), 0.0);
        assert_eq!(run(level, 4.0_f64), 2.0);
        assert_eq!(run(level, 9.0_f64), 3.0);
    }
}

#[test]
fn native_u8_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_u8), 0);
        assert_eq!(run(level, 7_u8), 3);
        assert_eq!(run(level, u8::MAX), 8);
    }
}

#[test]
fn native_u16_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_u16), 0);
        assert_eq!(run(level, 7_u16), 3);
        assert_eq!(run(level, u16::MAX), 16);
    }
}

#[test]
fn native_u32_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_u32), 0);
        assert_eq!(run(level, 7_u32), 3);
        assert_eq!(run(level, u32::MAX), 32);
    }
}

#[test]
fn native_u64_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_u64), 0);
        assert_eq!(run(level, 7_u64), 3);
        assert_eq!(run(level, u64::MAX), 64);
    }
}

#[test]
fn native_i8_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_i8), 0);
        assert_eq!(run(level, 7_i8), 3);
        assert_eq!(run(level, i8::MAX), 7);
        assert_eq!(run(level, -1_i8), 8);
    }
}

#[test]
fn native_i16_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_i16), 0);
        assert_eq!(run(level, 7_i16), 3);
        assert_eq!(run(level, i16::MAX), 15);
        assert_eq!(run(level, -1_i16), 16);
    }
}

#[test]
fn native_i32_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_i32), 0);
        assert_eq!(run(level, 7_i32), 3);
        assert_eq!(run(level, i32::MAX), 31);
        assert_eq!(run(level, -1_i32), 32);
    }
}

#[test]
fn native_i64_dispatch() {
    #[inline(always)]
    fn kernel<S: Simd, T: SimdIntElement>(simd: S, value: T) -> T {
        T::Native::<S>::splat(simd, value).count_ones()[0]
    }

    fn run<T: SimdIntElement>(level: Level, value: T) -> T {
        dispatch!(level, simd => kernel(simd, value))
    }

    for level in [Level::new(), Level::fallback()] {
        assert_eq!(run(level, 0_i64), 0);
        assert_eq!(run(level, 7_i64), 3);
        assert_eq!(run(level, i64::MAX), 63);
        assert_eq!(run(level, -1_i64), 64);
    }
}
