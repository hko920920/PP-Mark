#![no_std]
#![no_main]

extern crate alloc;

use fixed::types::I32F32;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use risc0_zkvm::guest::env;
use sha2::{Digest as ShaDigest, Sha256};
use zk_genguard_common::{GuestInputs, SampleEntry};

type Fixed = I32F32;

risc0_zkvm::guest::entry!(main);

fn hash_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(left);
    hasher.update(right);
    let digest = hasher.finalize();
    digest
        .as_slice()
        .try_into()
        .expect("sha256 digest should be 32 bytes")
}

fn hash_leaf(index: u32, gaussian: i64, combined: i64, bit: u8) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(index.to_le_bytes());
    hasher.update(gaussian.to_le_bytes());
    hasher.update(combined.to_le_bytes());
    hasher.update([bit]);
    hasher
        .finalize()
        .as_slice()
        .try_into()
        .expect("sha256 digest should be 32 bytes")
}

fn compute_merkle_root(sample: &SampleEntry, position: usize) -> Result<[u8; 32], &'static str> {
    let mut node = hash_leaf(
        sample.index,
        sample.gaussian_fixed,
        sample.combined_fixed,
        sample.bit,
    );
    let mut pos = position;
    for sibling in sample.merkle_path.iter() {
        node = if pos % 2 == 0 {
            hash_pair(&node, sibling)
        } else {
            hash_pair(sibling, &node)
        };
        pos /= 2;
    }
    Ok(node)
}

fn verify_combined_relation(sample: &SampleEntry, alpha: i64) -> Result<(), &'static str> {
    let sign = 2 * (sample.bit as i64) - 1;
    let expected = sample.gaussian_fixed + alpha * sign;
    if expected == sample.combined_fixed {
        Ok(())
    } else {
        Err("combined relation mismatch")
    }
}

fn compute_binding(prompt_hash: &[u8; 32], seed: &[u8; 32], secret: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(prompt_hash);
    hasher.update(seed);
    hasher.update(secret);
    hasher
        .finalize()
        .as_slice()
        .try_into()
        .expect("sha256 digest should be 32 bytes")
}

fn sanity_check_fixed(sample: &SampleEntry) -> Result<(), &'static str> {
    // Convert to fixed to ensure values fit expected range; errors if overflow occurs.
    let _g: Fixed = Fixed::from_num(sample.gaussian_fixed);
    let _c: Fixed = Fixed::from_num(sample.combined_fixed);
    Ok(())
}

fn main() {
    let input: GuestInputs = env::read();
    if input.samples.is_empty() {
        panic!("no samples provided");
    }
    let public = input.public;

    // Validate binding with deterministic hash over prompt/seed/secret.
    let binding = compute_binding(&public.prompt_hash, &input.seed, &input.secret_key);
    if binding != public.binding {
        panic!("binding mismatch");
    }

    for (pos, sample) in input.samples.iter().enumerate() {
        sanity_check_fixed(sample).expect("fixed-point conversion failed");
        verify_combined_relation(sample, public.alpha).expect("combined relation failed");
        if sample.merkle_path.len() as u32 != public.sample_merkle_depth {
            panic!("merkle depth mismatch");
        }
        let root = compute_merkle_root(sample, pos).expect("merkle computation failed");
        if root != public.sample_merkle_root {
            panic!("merkle root mismatch");
        }
    }

    // Optional deterministic RNG exercise (documented in the migration plan).
    let mut rng = ChaCha20Rng::from_seed(input.seed);
    let mut sink = 0u64;
    for _ in 0..4 {
        sink ^= rng.next_u64();
    }
    env::commit(&sink);
}
