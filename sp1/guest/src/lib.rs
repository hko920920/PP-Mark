use std::vec::Vec;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sp1_zkvm::io;

#[derive(Serialize, Deserialize, Debug)]
pub struct RawPublicInputs {
    pub ctx_hash: [u8; 32],
    pub binding: [u8; 32],
    pub sample_merkle_root: [u8; 32],
    pub alpha: i64,
    pub sample_merkle_depth: u32,
    pub model_id: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub sample_count: Option<u32>,
    pub lut_path: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct SampleEntry {
    pub index: u32,
    pub gaussian_fixed: i64,
    pub combined_fixed: i64,
    pub bit: u8,
    pub merkle_path: Vec<[u8; 32]>,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GuestInputs {
    pub public: RawPublicInputs,
    pub seed: [u8; 32],
    pub secret_key: [u8; 32],
    pub codeword: Vec<u8>,
    pub samples: Vec<SampleEntry>,
}

fn hash_leaf(idx: u32, gaussian: i64, combined: i64, bit: u8) -> [u8; 32] {
    let mut buf = [0u8; 4 + 8 + 8 + 1];
    buf[0..4].copy_from_slice(&idx.to_le_bytes());
    buf[4..12].copy_from_slice(&gaussian.to_le_bytes());
    buf[12..20].copy_from_slice(&combined.to_le_bytes());
    buf[20] = bit;
    Sha256::digest(&buf).into()
}

fn fold_merkle(position: u32, leaf: [u8; 32], path: &[[u8; 32]]) -> [u8; 32] {
    let mut cur = leaf;
    // Paths are generated in sample order, so the leaf position (0-based) determines the direction.
    let mut idx = position;
    for sibling in path {
        let mut hasher = Sha256::new();
        if idx & 1 == 0 {
            hasher.update(cur);
            hasher.update(sibling);
        } else {
            hasher.update(sibling);
            hasher.update(cur);
        }
        cur = hasher.finalize().into();
        idx >>= 1;
    }
    cur
}

pub fn guest_main() {
    let input = io::read::<GuestInputs>();

    let expected_depth = input.public.sample_merkle_depth as usize;
    if input.samples.is_empty() {
        panic!("no samples provided");
    }

    // Enforce binding = SHA256("ctx_hash" || ctx_hash || secret_key)
    let mut hasher = Sha256::new();
    hasher.update(b"ctx_hash");
    hasher.update(input.public.ctx_hash);
    hasher.update(input.secret_key);
    let binding_expected: [u8; 32] = hasher.finalize().into();
    if binding_expected != input.public.binding {
        panic!("binding mismatch");
    }

    for (pos, sample) in input.samples.iter().enumerate() {
        if sample.merkle_path.len() != expected_depth {
            panic!("merkle path length mismatch");
        }
        let leaf = hash_leaf(sample.index, sample.gaussian_fixed, sample.combined_fixed, sample.bit);
        let root = fold_merkle(pos as u32, leaf, &sample.merkle_path);
        if root != input.public.sample_merkle_root {
            panic!("merkle root mismatch");
        }
    }

    // If we reach here, all samples are consistent. Commit minimal public outputs.
    io::commit(&input.public.sample_merkle_root);
    io::commit(&input.public.binding);
}
