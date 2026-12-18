#![feature(portable_simd)]

use fsimd::*;
use std::hint::black_box;
use std::time::Instant;

const ACCUMULATOR: usize = 32;

#[unsafe(no_mangle)]
pub fn abc_vanilla_rust_code(new_vals: &[u8], vals: &[u8], mut improved_val: u8) -> u8 {
    {
    let count = new_vals.len().min(vals.len());
    }
    (new_vals.iter().zip(vals.iter())).for_each(|(__fr_new_vals_item, __fr_vals_item)| {
        {
        {
        let new = *__fr_new_vals_item;
        {
        let less = new < *__fr_vals_item && new < improved_val;
        if less {
            improved_val = new;
        }
        }
}
}
    });
    improved_val
}

#[unsafe(no_mangle)]
pub fn abc_auto_simd(new_vals: &[u8], vals: &[u8], mut improved_val: u8) -> u8 {
    {
    let n = new_vals.len().min(vals.len());
    {
    let mut chunk_new = new_vals[..n].chunks_exact(ACCUMULATOR);
    {
    let mut chunk_val = vals[..n].chunks_exact(ACCUMULATOR);
    {
    let mut accumulators = [improved_val; ACCUMULATOR];

    for (new, val) in (&mut chunk_new).zip(&mut chunk_val) {
        (new.iter().zip(val.iter()).zip(accumulators.iter_mut())).for_each(|((__fr_new_item, __fr_val_item), __fr_accumulators_item)| {
            {
            {
            let candidate = if *__fr_new_item < *__fr_val_item { *__fr_new_item } else { u8::MAX };
            *__fr_accumulators_item = (*__fr_accumulators_item).min(candidate);
            }
}
        });
    }

    improved_val = accumulators
        .into_iter()
        .reduce(u8::min)
        .unwrap_or(improved_val);

    }
    for (&new, &val) in chunk_new.remainder().iter().zip(chunk_val.remainder()) {
        if new < val {
            improved_val = improved_val.min(new);
        }
    }

    }
    }
    }
    improved_val
}

#[unsafe(no_mangle)]
pub fn abc_portable_simd(new_vals: &[u8], vals: &[u8], mut improved_val: u8) -> u8 {
    {
    let n = new_vals.len().min(vals.len());
    {
    let mut chunk_new = new_vals[..n].chunks_exact(64);
    {
    let mut chunk_val = vals[..n].chunks_exact(64);

    {
    let mut accumulators = Simd::<u8, 64>::fill(improved_val);

    for (new, val) in (&mut chunk_new).zip(&mut chunk_val) {
        {
        let batch_new = Simd::<u8, 64>::load(new);
        {
        let batch_val = Simd::<u8, 64>::load(val);

        {
        let valid_new = batch_new.pick_smaller_than(batch_val, u8::MAX);
        accumulators = accumulators.keep_smallest(valid_new);
        }
    }
    }
}

    improved_val = accumulators.smallest_value();

    }
    for (&new, &val) in chunk_new.remainder().iter().zip(chunk_val.remainder()) {
        if new < val {
            improved_val = improved_val.min(new);
        }
    }

    }
    }
    }
    improved_val
}

pub fn main() {
    {
    let size = 16_384;
    {
    let iterations = 500_000;

    {
    let mut new_vals = Vec::with_capacity(size);
    {
    let mut vals = Vec::with_capacity(size);
    (0..size).into_iter().for_each(|i| {
        new_vals.push(((i * 31 + 17) % 256) as u8);
        vals.push(((i * 13 + 7) % 256) as u8);
    });

    (0..50).into_iter().for_each(|_| {
        black_box(abc_vanilla_rust_code(black_box(&new_vals), black_box(&vals), 255));
        black_box(abc_auto_simd(black_box(&new_vals), black_box(&vals), 255));
        black_box(abc_portable_simd(black_box(&new_vals), black_box(&vals), 255));
    });

    {
    let start_vanilla_rust_code = Instant::now();
    {
use rayon::prelude::*;

        (0..iterations).into_par_iter().for_each(|_| {
            black_box(abc_vanilla_rust_code(black_box(&new_vals), black_box(&vals), 255));
        });
    


}
    {
    let duration_vanilla_rust_code = start_vanilla_rust_code.elapsed();

    {
    let start_scalar = Instant::now();
    {
use rayon::prelude::*;

        (0..iterations).into_par_iter().for_each(|_| {
            black_box(abc_auto_simd(black_box(&new_vals), black_box(&vals), 255));
        });
    


}
    {
    let duration_scalar = start_scalar.elapsed();

    {
    let start_auto_simd = Instant::now();
    {
use rayon::prelude::*;

        (0..iterations).into_par_iter().for_each(|_| {
            black_box(abc_portable_simd(black_box(&new_vals), black_box(&vals), 255));
        });
    


}
    {
    let duration_auto_simd = start_auto_simd.elapsed();

    println!(
        "vanilla rust code      : {:?} ({:?} / iter)",
        duration_vanilla_rust_code,
        duration_vanilla_rust_code / iterations
    );
    println!(
        "auto simd : {:?} ({:?} / iter)",
        duration_scalar,
        duration_scalar / iterations
    );
    println!(
        "portable simd   : {:?} ({:?} / iter)",
        duration_auto_simd,
        duration_auto_simd / iterations
    );
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
}
