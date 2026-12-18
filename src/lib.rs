
#![feature(portable_simd)]
#![allow(dead_code, non_camel_case_types)]

use std::mem::size_of;
pub use std::simd::cmp::SimdPartialOrd;
pub use std::simd::num::{SimdFloat, SimdInt, SimdUint};
pub use std::simd::prelude::*;
pub use std::simd::{Mask, Select, Simd, SimdElement};

#[cfg(target_feature = "avx512bw")]
pub const NATIVE_BYTES: usize = 64;

#[cfg(all(not(target_feature = "avx512bw"), target_feature = "avx2"))]
pub const NATIVE_BYTES: usize = 32;

#[cfg(all(
    not(any(target_feature = "avx512bw", target_feature = "avx2")),
    any(target_feature = "sse2", target_feature = "neon")
))]
pub const NATIVE_BYTES: usize = 16;

#[cfg(not(any(
    target_feature = "avx512bw",
    target_feature = "avx2",
    target_feature = "sse2",
    target_feature = "neon"
)))]
pub const NATIVE_BYTES: usize = 16;

pub const OPTIMAL_BYTES: usize = if NATIVE_BYTES * 4 > 64 {
    64
} else {
    NATIVE_BYTES * 4
};

pub trait  BatchOps<T, const N: usize> {
    fn fill(value: T) -> Self;
    fn load(slice: &[T]) -> Self;
    fn save_to(self, slice: &mut [T]);
    fn pick_smaller_than(self, other: Self, else_val: T) -> Self;
    fn pick_larger_than(self, other: Self, else_val: T) -> Self;
    fn pick_equal(self, target: T, if_eq: T, else_val: T) -> Self;
    fn keep_smallest(self, other: Self) -> Self;
    fn smallest_value(self) -> T;
    fn keep_largest(self, other: Self) -> Self;
    fn clamp_range(self, min_val: T, max_val: T) -> Self;
    fn largest_value(self) -> T;
    fn sum_all(self) -> T;
    fn any_smaller_than(self, other: Self) -> bool;
    fn all_smaller_than(self, other: Self) -> bool;
    fn count_smaller_than(self, other: Self) -> usize;
    fn absolute_difference(self, other: Self) -> Self;
    fn if_exist(self, target: T) -> bool;
    fn find_index(self, target: T) -> Option<usize>;
 
}

macro_rules! define_simd_aliases {
    ($(($t:ty, $best:ident, $avx512:ident, $avx2:ident, $sse:ident, $neon:ident)),* $(,)?) => {
        $(
            pub type $best = Simd<$t, { OPTIMAL_BYTES / size_of::<$t>() }>;
            pub type $avx512 = Simd<$t, { 64 / size_of::<$t>() }>;
            pub type $avx2 = Simd<$t, { 32 / size_of::<$t>() }>;
            pub type $sse = Simd<$t, { 16 / size_of::<$t>() }>;
            pub type $neon = Simd<$t, { 16 / size_of::<$t>() }>;
        )*
    };
}

macro_rules! impl_batch_ops {
    ($b1:ident + $b2:ident : $($t:ty),* $(,)?) => {
        $(
            impl<const N: usize> BatchOps<$t, N> for Simd<$t, N>
            where
                Self: SimdPartialOrd<Mask = Mask<<$t as SimdElement>::Mask, N>> + $b1<Scalar = $t> + $b2,
            {
                #[inline(always)]
                fn fill(value: $t) -> Self {
                    Self::splat(value)
                }

                #[inline(always)]
                fn load(slice: &[$t]) -> Self {
                    Self::from_slice(slice)
                }

                #[inline(always)]
                fn pick_smaller_than(self, other: Self, else_val: $t) -> Self {
                    self.simd_lt(other).select(self, Self::splat(else_val))
                }

                #[inline(always)]
                fn keep_smallest(self, other: Self) -> Self {
                    self.simd_min(other)
                }

                #[inline(always)]
                fn smallest_value(self) -> $t {
                    self.reduce_min()
                }
                
                #[inline(always)]
                fn save_to(self, slice: &mut [$t]) {
                    self.copy_to_slice(slice);
                }
                
                #[inline(always)]
                fn pick_larger_than(self, other: Self, else_val: $t) -> Self {
                    self.simd_gt(other).select(self, Self::splat(else_val))
                }

                #[inline(always)]
                fn pick_equal(self, target: $t, if_eq: $t, else_val: $t) -> Self {
                    self.simd_eq(Self::splat(target))
                        .select(Self::splat(if_eq), Self::splat(else_val))
                }
                
                #[inline(always)]
                fn keep_largest(self, other: Self) -> Self {
                    self.simd_max(other)
                }

                #[inline(always)]
                fn clamp_range(self, min_val: $t, max_val: $t) -> Self {
                    self.simd_clamp(Self::splat(min_val), Self::splat(max_val))
                }
                
                #[inline(always)]
                fn largest_value(self) -> $t {
                    self.reduce_max()
                }

                #[inline(always)]
                fn sum_all(self) -> $t {
                    self.reduce_sum()
                }

                #[inline(always)]
                fn any_smaller_than(self, other: Self) -> bool {
                    self.simd_lt(other).any()
                }

                #[inline(always)]
                fn all_smaller_than(self, other: Self) -> bool {
                    self.simd_lt(other).all()
                }

                #[inline(always)]
                fn count_smaller_than(self, other: Self) -> usize {
                    self.simd_lt(other).to_bitmask().count_ones() as usize
                }
                
                #[inline(always)]
                fn absolute_difference(self, other: Self) -> Self {
                    self.simd_max(other) - self.simd_min(other)
                }
                
                #[inline(always)]
                fn if_exist(self, target: $t) -> bool {
                    self.simd_eq(Self::splat(target)).any()
                }
                
                #[inline(always)]
        fn find_index(self, target: $t) -> Option<usize> {
            let mask = self.simd_eq(Self::splat(target)).to_bitmask();
            if mask == 0 {
                None
            } else {
                Some(mask.trailing_zeros() as usize)
            }
        }


            }
        )*
    };
    ($b1:ident : $($t:ty),* $(,)?) => {
        $(
            impl<const N: usize> BatchOps<$t, N> for Simd<$t, N>
            where
                Self: SimdPartialOrd<Mask = Mask<<$t as SimdElement>::Mask, N>> + $b1<Scalar = $t>,
            {
                #[inline(always)]
                fn fill(value: $t) -> Self {
                    Self::splat(value)
                }

                #[inline(always)]
                fn load(slice: &[$t]) -> Self {
                    Self::from_slice(slice)
                }

                #[inline(always)]
                fn pick_smaller_than(self, other: Self, else_val: $t) -> Self {
                    self.simd_lt(other).select(self, Self::splat(else_val))
                }

                #[inline(always)]
                fn keep_smallest(self, other: Self) -> Self {
                    self.simd_min(other)
                }

                #[inline(always)]
                fn smallest_value(self) -> $t {
                    self.reduce_min()
                }
                
                #[inline(always)]
                fn save_to(self, slice: &mut [$t]) {
                    self.copy_to_slice(slice);
                }
                
                #[inline(always)]
                fn pick_larger_than(self, other: Self, else_val: $t) -> Self {
                    self.simd_gt(other).select(self, Self::splat(else_val))
                }

                #[inline(always)]
                fn pick_equal(self, target: $t, if_eq: $t, else_val: $t) -> Self {
                    self.simd_eq(Self::splat(target))
                        .select(Self::splat(if_eq), Self::splat(else_val))
                }
                
                #[inline(always)]
                fn keep_largest(self, other: Self) -> Self {
                    self.simd_max(other)
                }

                #[inline(always)]
                fn clamp_range(self, min_val: $t, max_val: $t) -> Self {
                    self.simd_clamp(Self::splat(min_val), Self::splat(max_val))
                }
                
                #[inline(always)]
                fn largest_value(self) -> $t {
                    self.reduce_max()
                }

                #[inline(always)]
                fn sum_all(self) -> $t {
                    self.reduce_sum()
                }

                #[inline(always)]
                fn any_smaller_than(self, other: Self) -> bool {
                    self.simd_lt(other).any()
                }

                #[inline(always)]
                fn all_smaller_than(self, other: Self) -> bool {
                    self.simd_lt(other).all()
                }

                #[inline(always)]
                fn count_smaller_than(self, other: Self) -> usize {
                    self.simd_lt(other).to_bitmask().count_ones() as usize
                }
                
                #[inline(always)]
                fn absolute_difference(self, other: Self) -> Self {
                    self.simd_max(other) - self.simd_min(other)
                }
                
                #[inline(always)]
                fn if_exist(self, target: $t) -> bool {
                    self.simd_eq(Self::splat(target)).any()
                }
                
                #[inline(always)]
        fn find_index(self, target: $t) -> Option<usize> {
            let mask = self.simd_eq(Self::splat(target)).to_bitmask();
            if mask == 0 {
                None
            } else {
                Some(mask.trailing_zeros() as usize)
            }
        }

            }
        )*
    };
}

define_simd_aliases!(
    (u8,    best_u8,    avx512_u8,    avx2_u8,    sse_u8,    neon_u8),
    (u16,   best_u16,   avx512_u16,   avx2_u16,   sse_u16,   neon_u16),
    (u32,   best_u32,   avx512_u32,   avx2_u32,   sse_u32,   neon_u32),
    (u64,   best_u64,   avx512_u64,   avx2_u64,   sse_u64,   neon_u64),
    (usize, best_usize, avx512_usize, avx2_usize, sse_usize, neon_usize),
    (i8,    best_i8,    avx512_i8,    avx2_i8,    sse_i8,    neon_i8),
    (i16,   best_i16,   avx512_i16,   avx2_i16,   sse_i16,   neon_i16),
    (i32,   best_i32,   avx512_i32,   avx2_i32,   sse_i32,   neon_i32),
    (i64,   best_i64,   avx512_i64,   avx2_i64,   sse_i64,   neon_i64),
    (isize, best_isize, avx512_isize, avx2_isize, sse_isize, neon_isize),
    (f32,   best_f32,   avx512_f32,   avx2_f32,   sse_f32,   neon_f32),
    (f64,   best_f64,   avx512_f64,   avx2_f64,   sse_f64,   neon_f64),
);

impl_batch_ops!(SimdUint + SimdOrd : u8, u16, u32, u64, usize);
impl_batch_ops!(SimdInt + SimdOrd : i8, i16, i32, i64, isize);
impl_batch_ops!(SimdFloat : f32, f64);

pub trait  TextOps {
    fn find_char_offset(&self, ch: char) -> Option<usize>;
    fn find_word_offset(&self, word: &str) -> Option<usize>;
    fn find_char_index(&self, ch: char) -> Option<usize>;
    fn find_word_index(&self, word: &str) -> Option<usize>;
    fn count_char(&self, ch: char) -> usize;
    fn count_word(&self, word: &str) -> usize;
    fn len_chars(&self) -> usize;
    fn to_lowercase_fast(&self) -> String;
}

impl TextOps for str {
    #[inline]
    fn find_char_offset(&self, ch: char) -> Option<usize> {
        if ch.is_ascii() {
            let target = ch as u8;
            let bytes = self.as_bytes();
            let batch_len = best_u8::LEN;
            let mut chunks = bytes.chunks_exact(batch_len);

            for (batch_idx, chunk) in (&mut chunks).enumerate() {
                if let Some(offset) = best_u8::load(chunk).find_index(target) {
                    return Some(batch_idx * batch_len + offset);
                }
            }

            let base = chunks.len() * batch_len;
            chunks
                .remainder()
                .iter()
                .position(|&b| b == target)
                .map(|offset| base + offset)
        } else {
            let mut buf = [0u8; 4];
            let utf8_str = ch.encode_utf8(&mut buf);
            self.find_word_offset(utf8_str)
        }
    }

    #[inline]
    fn find_word_offset(&self, word: &str) -> Option<usize> {
        let hay = self.as_bytes();
        let needle = word.as_bytes();

        if needle.is_empty() {
            return Some(0);
        }
        if needle.len() > hay.len() {
            return None;
        }
        if needle.len() == 1 {
            return self.find_char_offset(needle[0] as char);
        }

        let first = needle[0];
        let last = needle[needle.len() - 1];
        let last_offset = needle.len() - 1;
        let search_limit = hay.len() - needle.len() + 1;
        let batch_len = best_u8::LEN;

        let first_vec = best_u8::fill(first);
        let last_vec = best_u8::fill(last);
        let mut i = 0;

        while i + batch_len <= search_limit {
            let block_first = best_u8::load(&hay[i..i + batch_len]);
            let block_last = best_u8::load(&hay[i + last_offset..i + last_offset + batch_len]);

            let mut mask =
                (block_first.simd_eq(first_vec) & block_last.simd_eq(last_vec)).to_bitmask();

            while mask != 0 {
                let bit_pos = mask.trailing_zeros() as usize;
                let pos = i + bit_pos;

                if &hay[pos..pos + needle.len()] == needle {
                    return Some(pos);
                }

                mask &= mask - 1;
            }

            i += batch_len;
        }

        hay[i..]
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|offset| i + offset)
    }

    #[inline]
    fn find_char_index(&self, ch: char) -> Option<usize> {
        let byte_offset = self.find_char_offset(ch)?;
        Some(self[..byte_offset].len_chars())
    }

    #[inline]
    fn find_word_index(&self, word: &str) -> Option<usize> {
        let byte_offset = self.find_word_offset(word)?;
        Some(self[..byte_offset].len_chars())
    }

    #[inline]
    fn count_char(&self, ch: char) -> usize {
        if ch.is_ascii() {
            let target = ch as u8;
            let target_vec = best_u8::fill(target);
            let bytes = self.as_bytes();
            let mut chunks = bytes.chunks_exact(best_u8::LEN);
            let mut total = 0;

            for chunk in &mut chunks {
                let mask = best_u8::load(chunk).simd_eq(target_vec).to_bitmask();
                total += mask.count_ones() as usize;
            }

            total += chunks.remainder().iter().filter(|&&b| b == target).count();
            total
        } else {
            let mut buf = [0u8; 4];
            let utf8_str = ch.encode_utf8(&mut buf);
            self.count_word(utf8_str)
        }
    }

    #[inline]
    fn count_word(&self, word: &str) -> usize {
        if word.is_empty() {
            return 0;
        }

        let mut count = 0;
        let mut pos = 0;

        while let Some(found_offset) = self[pos..].find_word_offset(word) {
            count += 1;
            pos += found_offset + word.len();
        }

        count
    }

    #[inline]
    fn len_chars(&self) -> usize {
        let bytes = unsafe { std::slice::from_raw_parts(self.as_ptr() as *const i8, self.len()) };
        let threshold = best_i8::fill(-64);
        let mut chunks = bytes.chunks_exact(best_i8::LEN);
        let mut count = 0;

        for chunk in &mut chunks {
            let mask = best_i8::load(chunk).simd_ge(threshold).to_bitmask();
            count += mask.count_ones() as usize;
        }

        count += chunks.remainder().iter().filter(|&&b| b >= -64).count();
        count
    }

    #[inline]
    fn to_lowercase_fast(&self) -> String {
        if !self.is_ascii() {
            return self.to_lowercase();
        }

        let mut out = self.as_bytes().to_vec();
        let batch_len = best_u8::LEN;

        let upper_a = best_u8::fill(b'A');
        let upper_z = best_u8::fill(b'Z');
        let case_bit = best_u8::fill(0x20);

        let mut chunks = out.chunks_exact_mut(batch_len);

        for chunk in &mut chunks {
            let v = best_u8::load(chunk);
            let is_upper = v.simd_ge(upper_a) & v.simd_le(upper_z);
            let lowered = is_upper.select(v + case_bit, v);
            lowered.save_to(chunk);
        }

        for b in chunks.into_remainder() {
            b.make_ascii_lowercase();
        }

        unsafe { String::from_utf8_unchecked(out) }
    }
}

pub trait  SliceOps<T> {
    fn smallest(&self) -> Option<T>;
    fn largest(&self) -> Option<T>;
    fn sum_all(&self) -> T;
    fn find_index(&self, target: T) -> Option<usize>;
    fn count_val(&self, target: T) -> usize;
    fn if_exist(&self, target: T) -> bool;
}

macro_rules! impl_slice_ops {
    ($($t:ty => ($vec:ty, $zero:expr, $max:expr, $min:expr, $min_fn:expr, $max_fn:expr)),* $(,)?) => {
        $(
            impl SliceOps<$t> for [$t] {
                #[inline]
                fn smallest(&self) -> Option<$t> {
                    if self.is_empty() {
                        return None;
                    }
                    let mut chunks = self.chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill($max);
                    for chunk in &mut chunks {
                        acc = acc.keep_smallest(<$vec>::load(chunk));
                    }
                    let mut res = acc.smallest_value();
                    for &x in chunks.remainder() {
                        res = ($min_fn)(res, x);
                    }
                    Some(res)
                }

                #[inline]
                fn largest(&self) -> Option<$t> {
                    if self.is_empty() {
                        return None;
                    }
                    let mut chunks = self.chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill($min);
                    for chunk in &mut chunks {
                        acc = acc.keep_largest(<$vec>::load(chunk));
                    }
                    let mut res = acc.largest_value();
                    for &x in chunks.remainder() {
                        res = ($max_fn)(res, x);
                    }
                    Some(res)
                }

                #[inline]
                fn sum_all(&self) -> $t {
                    let mut chunks = self.chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill($zero);
                    for chunk in &mut chunks {
                        acc = acc + <$vec>::load(chunk);
                    }
                    let mut total = acc.sum_all();
                    for &x in chunks.remainder() {
                        total += x;
                    }
                    total
                }

                #[inline]
                fn find_index(&self, target: $t) -> Option<usize> {
                    let batch_len = <$vec>::LEN;
                    let mut chunks = self.chunks_exact(batch_len);
                    for (batch_idx, chunk) in (&mut chunks).enumerate() {
                        if let Some(offset) = <$vec>::load(chunk).find_index(target) {
                            return Some(batch_idx * batch_len + offset);
                        }
                    }
                    let base = chunks.len() * batch_len;
                    chunks
                        .remainder()
                        .iter()
                        .position(|&x| x == target)
                        .map(|offset| base + offset)
                }

                #[inline]
                fn count_val(&self, target: $t) -> usize {
                    let target_vec = <$vec>::fill(target);
                    let mut chunks = self.chunks_exact(<$vec>::LEN);
                    let mut total = 0;
                    for chunk in &mut chunks {
                        let mask = <$vec>::load(chunk).simd_eq(target_vec).to_bitmask();
                        total += mask.count_ones() as usize;
                    }
                    total += chunks.remainder().iter().filter(|&&x| x == target).count();
                    total
                }

                #[inline]
                fn if_exist(&self, target: $t) -> bool {
                    let mut chunks = self.chunks_exact(<$vec>::LEN);
                    for chunk in &mut chunks {
                        if <$vec>::load(chunk).if_exist(target) {
                            return true;
                        }
                    }
                    chunks.remainder().contains(&target)
                }
            }
        )*
    };
}

impl_slice_ops!(
    u8    => (best_u8,    0,   u8::MAX,    u8::MIN,    u8::min,    u8::max),
    u16   => (best_u16,   0,   u16::MAX,   u16::MIN,   u16::min,   u16::max),
    u32   => (best_u32,   0,   u32::MAX,   u32::MIN,   u32::min,   u32::max),
    u64   => (best_u64,   0,   u64::MAX,   u64::MIN,   u64::min,   u64::max),
    usize => (best_usize, 0,   usize::MAX, usize::MIN, usize::min, usize::max),
    i8    => (best_i8,    0,   i8::MAX,    i8::MIN,    i8::min,    i8::max),
    i16   => (best_i16,   0,   i16::MAX,   i16::MIN,   i16::min,   i16::max),
    i32   => (best_i32,   0,   i32::MAX,   i32::MIN,   i32::min,   i32::max),
    i64   => (best_i64,   0,   i64::MAX,   i64::MIN,   i64::min,   i64::max),
    isize => (best_isize, 0,   isize::MAX, isize::MIN, isize::min, isize::max),
    f32   => (best_f32,   0.0, f32::INFINITY, f32::NEG_INFINITY, f32::min, f32::max),
    f64   => (best_f64,   0.0, f64::INFINITY, f64::NEG_INFINITY, f64::min, f64::max),
);

pub trait  PairSliceOps<T> {
    fn smallest_if_smaller_than(&self, other: &[T], initial: T) -> T;
    fn dot_product(&self, other: &[T]) -> T;
    fn sum_absolute_difference(&self, other: &[T]) -> T;
    fn add_into(&self, other: &[T], out: &mut [T]);
    fn sub_into(&self, other: &[T], out: &mut [T]);
    fn mul_into(&self, other: &[T], out: &mut [T]);
    fn count_smaller_than(&self, other: &[T]) -> usize;
}

macro_rules! impl_pair_slice_ops {
    ($($t:ty => ($vec:ty, $zero:expr, $max:expr, $min_fn:expr)),* $(,)?) => {
        $(
            impl PairSliceOps<$t> for [$t] {
                #[inline]
                fn smallest_if_smaller_than(&self, other: &[$t], mut initial: $t) -> $t {
                    let n = self.len().min(other.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill(initial);

                    for (a, b) in (&mut chunk_a).zip(&mut chunk_b) {
                        let va = <$vec>::load(a);
                        let vb = <$vec>::load(b);
                        let cand = va.pick_smaller_than(vb, $max);
                        acc = acc.keep_smallest(cand);
                    }

                    initial = acc.smallest_value();

                    for (&a, &b) in chunk_a.remainder().iter().zip(chunk_b.remainder()) {
                        if a < b {
                            initial = ($min_fn)(initial, a);
                        }
                    }

                    initial
                }

                #[inline]
                fn dot_product(&self, other: &[$t]) -> $t {
                    let n = self.len().min(other.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill($zero);

                    for (a, b) in (&mut chunk_a).zip(&mut chunk_b) {
                        acc = acc + (<$vec>::load(a) * <$vec>::load(b));
                    }

                    let mut total = acc.sum_all();

                    for (&a, &b) in chunk_a.remainder().iter().zip(chunk_b.remainder()) {
                        total += a * b;
                    }

                    total
                }

                #[inline]
                fn sum_absolute_difference(&self, other: &[$t]) -> $t {
                    let n = self.len().min(other.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut acc = <$vec>::fill($zero);

                    for (a, b) in (&mut chunk_a).zip(&mut chunk_b) {
                        acc = acc + <$vec>::load(a).absolute_difference(<$vec>::load(b));
                    }

                    let mut total = acc.sum_all();

                    for (&a, &b) in chunk_a.remainder().iter().zip(chunk_b.remainder()) {
                        total += if a > b { a - b } else { b - a };
                    }

                    total
                }

                #[inline]
                fn add_into(&self, other: &[$t], out: &mut [$t]) {
                    let n = self.len().min(other.len()).min(out.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_out = out[..n].chunks_exact_mut(<$vec>::LEN);

                    for ((a, b), o) in (&mut chunk_a).zip(&mut chunk_b).zip(&mut chunk_out) {
                        (<$vec>::load(a) + <$vec>::load(b)).save_to(o);
                    }

                    for ((&a, &b), o) in chunk_a
                        .remainder()
                        .iter()
                        .zip(chunk_b.remainder())
                        .zip(chunk_out.into_remainder())
                    {
                        *o = a + b;
                    }
                }

                #[inline]
                fn sub_into(&self, other: &[$t], out: &mut [$t]) {
                    let n = self.len().min(other.len()).min(out.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_out = out[..n].chunks_exact_mut(<$vec>::LEN);

                    for ((a, b), o) in (&mut chunk_a).zip(&mut chunk_b).zip(&mut chunk_out) {
                        (<$vec>::load(a) - <$vec>::load(b)).save_to(o);
                    }

                    for ((&a, &b), o) in chunk_a
                        .remainder()
                        .iter()
                        .zip(chunk_b.remainder())
                        .zip(chunk_out.into_remainder())
                    {
                        *o = a - b;
                    }
                }

                #[inline]
                fn mul_into(&self, other: &[$t], out: &mut [$t]) {
                    let n = self.len().min(other.len()).min(out.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_out = out[..n].chunks_exact_mut(<$vec>::LEN);

                    for ((a, b), o) in (&mut chunk_a).zip(&mut chunk_b).zip(&mut chunk_out) {
                        (<$vec>::load(a) * <$vec>::load(b)).save_to(o);
                    }

                    for ((&a, &b), o) in chunk_a
                        .remainder()
                        .iter()
                        .zip(chunk_b.remainder())
                        .zip(chunk_out.into_remainder())
                    {
                        *o = a * b;
                    }
                }

                #[inline]
                fn count_smaller_than(&self, other: &[$t]) -> usize {
                    let n = self.len().min(other.len());
                    let mut chunk_a = self[..n].chunks_exact(<$vec>::LEN);
                    let mut chunk_b = other[..n].chunks_exact(<$vec>::LEN);
                    let mut total = 0;

                    for (a, b) in (&mut chunk_a).zip(&mut chunk_b) {
                        total += <$vec>::load(a).count_smaller_than(<$vec>::load(b));
                    }

                    total += chunk_a
                        .remainder()
                        .iter()
                        .zip(chunk_b.remainder())
                        .filter(|&(&a, &b)| a < b)
                        .count();

                    total
                }
            }
        )*
    };
}

impl_pair_slice_ops!(
    u8    => (best_u8,    0,   u8::MAX,       u8::min),
    u16   => (best_u16,   0,   u16::MAX,      u16::min),
    u32   => (best_u32,   0,   u32::MAX,      u32::min),
    u64   => (best_u64,   0,   u64::MAX,      u64::min),
    usize => (best_usize, 0,   usize::MAX,    usize::min),
    i8    => (best_i8,    0,   i8::MAX,       i8::min),
    i16   => (best_i16,   0,   i16::MAX,      i16::min),
    i32   => (best_i32,   0,   i32::MAX,      i32::min),
    i64   => (best_i64,   0,   i64::MAX,      i64::min),
    isize => (best_isize, 0,   isize::MAX,    isize::min),
    f32   => (best_f32,   0.0, f32::INFINITY, f32::min),
    f64   => (best_f64,   0.0, f64::INFINITY, f64::min),
);



