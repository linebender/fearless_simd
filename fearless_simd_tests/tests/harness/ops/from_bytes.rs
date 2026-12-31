// Copyright 2026 the Fearless_SIMD Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

use fearless_simd::*;
use fearless_simd_dev_macros::simd_test;

#[simd_test]
fn from_bytes_i64x2<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = i64x2::from_bytes(bytes);
    let expected: Vec<i64> = byte_values
        .as_chunks::<{ size_of::<i64>() }>()
        .0
        .iter()
        .map(|bytes| i64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i64x4<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = i64x4::from_bytes(bytes);
    let expected: Vec<i64> = byte_values
        .as_chunks::<{ size_of::<i64>() }>()
        .0
        .iter()
        .map(|bytes| i64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i64x8<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = i64x8::from_bytes(bytes);
    let expected: Vec<i64> = byte_values
        .as_chunks::<{ size_of::<i64>() }>()
        .0
        .iter()
        .map(|bytes| i64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u64x2<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = u64x2::from_bytes(bytes);
    let expected: Vec<u64> = byte_values
        .as_chunks::<{ size_of::<u64>() }>()
        .0
        .iter()
        .map(|bytes| u64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u64x4<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = u64x4::from_bytes(bytes);
    let expected: Vec<u64> = byte_values
        .as_chunks::<{ size_of::<u64>() }>()
        .0
        .iter()
        .map(|bytes| u64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u64x8<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = u64x8::from_bytes(bytes);
    let expected: Vec<u64> = byte_values
        .as_chunks::<{ size_of::<u64>() }>()
        .0
        .iter()
        .map(|bytes| u64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

// Generated gap-fill coverage rows.

#[simd_test]
fn from_bytes_i8x16<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = i8x16::from_bytes(bytes);
    let expected: Vec<i8> = byte_values
        .as_chunks::<{ size_of::<i8>() }>()
        .0
        .iter()
        .map(|bytes| i8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u8x16<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = u8x16::from_bytes(bytes);
    let expected: Vec<u8> = byte_values
        .as_chunks::<{ size_of::<u8>() }>()
        .0
        .iter()
        .map(|bytes| u8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i8x32<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = i8x32::from_bytes(bytes);
    let expected: Vec<i8> = byte_values
        .as_chunks::<{ size_of::<i8>() }>()
        .0
        .iter()
        .map(|bytes| i8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u8x32<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = u8x32::from_bytes(bytes);
    let expected: Vec<u8> = byte_values
        .as_chunks::<{ size_of::<u8>() }>()
        .0
        .iter()
        .map(|bytes| u8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i8x64<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = i8x64::from_bytes(bytes);
    let expected: Vec<i8> = byte_values
        .as_chunks::<{ size_of::<i8>() }>()
        .0
        .iter()
        .map(|bytes| i8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u8x64<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = u8x64::from_bytes(bytes);
    let expected: Vec<u8> = byte_values
        .as_chunks::<{ size_of::<u8>() }>()
        .0
        .iter()
        .map(|bytes| u8::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i16x8<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = i16x8::from_bytes(bytes);
    let expected: Vec<i16> = byte_values
        .as_chunks::<{ size_of::<i16>() }>()
        .0
        .iter()
        .map(|bytes| i16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u16x8<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = u16x8::from_bytes(bytes);
    let expected: Vec<u16> = byte_values
        .as_chunks::<{ size_of::<u16>() }>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i16x16<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = i16x16::from_bytes(bytes);
    let expected: Vec<i16> = byte_values
        .as_chunks::<{ size_of::<i16>() }>()
        .0
        .iter()
        .map(|bytes| i16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u16x16<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = u16x16::from_bytes(bytes);
    let expected: Vec<u16> = byte_values
        .as_chunks::<{ size_of::<u16>() }>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i16x32<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = i16x32::from_bytes(bytes);
    let expected: Vec<i16> = byte_values
        .as_chunks::<{ size_of::<i16>() }>()
        .0
        .iter()
        .map(|bytes| i16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u16x32<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = u16x32::from_bytes(bytes);
    let expected: Vec<u16> = byte_values
        .as_chunks::<{ size_of::<u16>() }>()
        .0
        .iter()
        .map(|bytes| u16::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f32x4<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = f32x4::from_bytes(bytes);
    let expected: Vec<f32> = byte_values
        .as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i32x4<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = i32x4::from_bytes(bytes);
    let expected: Vec<i32> = byte_values
        .as_chunks::<{ size_of::<i32>() }>()
        .0
        .iter()
        .map(|bytes| i32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u32x4<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = u32x4::from_bytes(bytes);
    let expected: Vec<u32> = byte_values
        .as_chunks::<{ size_of::<u32>() }>()
        .0
        .iter()
        .map(|bytes| u32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f32x8<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = f32x8::from_bytes(bytes);
    let expected: Vec<f32> = byte_values
        .as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i32x8<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = i32x8::from_bytes(bytes);
    let expected: Vec<i32> = byte_values
        .as_chunks::<{ size_of::<i32>() }>()
        .0
        .iter()
        .map(|bytes| i32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u32x8<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = u32x8::from_bytes(bytes);
    let expected: Vec<u32> = byte_values
        .as_chunks::<{ size_of::<u32>() }>()
        .0
        .iter()
        .map(|bytes| u32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f32x16<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = f32x16::from_bytes(bytes);
    let expected: Vec<f32> = byte_values
        .as_chunks::<{ size_of::<f32>() }>()
        .0
        .iter()
        .map(|bytes| f32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_i32x16<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = i32x16::from_bytes(bytes);
    let expected: Vec<i32> = byte_values
        .as_chunks::<{ size_of::<i32>() }>()
        .0
        .iter()
        .map(|bytes| i32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_u32x16<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = u32x16::from_bytes(bytes);
    let expected: Vec<u32> = byte_values
        .as_chunks::<{ size_of::<u32>() }>()
        .0
        .iter()
        .map(|bytes| u32::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f64x2<S: Simd>(simd: S) {
    let byte_values: [u8; 16] = core::array::from_fn(|i| i as u8);
    let bytes = u8x16::from_slice(simd, &byte_values);
    let result = f64x2::from_bytes(bytes);
    let expected: Vec<f64> = byte_values
        .as_chunks::<{ size_of::<f64>() }>()
        .0
        .iter()
        .map(|bytes| f64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f64x4<S: Simd>(simd: S) {
    let byte_values: [u8; 32] = core::array::from_fn(|i| i as u8);
    let bytes = u8x32::from_slice(simd, &byte_values);
    let result = f64x4::from_bytes(bytes);
    let expected: Vec<f64> = byte_values
        .as_chunks::<{ size_of::<f64>() }>()
        .0
        .iter()
        .map(|bytes| f64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}

#[simd_test]
fn from_bytes_f64x8<S: Simd>(simd: S) {
    let byte_values: [u8; 64] = core::array::from_fn(|i| i as u8);
    let bytes = u8x64::from_slice(simd, &byte_values);
    let result = f64x8::from_bytes(bytes);
    let expected: Vec<f64> = byte_values
        .as_chunks::<{ size_of::<f64>() }>()
        .0
        .iter()
        .map(|bytes| f64::from_ne_bytes(*bytes))
        .collect();
    assert_eq!(result.as_slice(), expected.as_slice());
}
