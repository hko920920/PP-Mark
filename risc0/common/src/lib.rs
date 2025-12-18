#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

pub type Digest = [u8; 32];

/// Public inputs consumed by the RISC Zero guest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PublicInputs {
    pub prompt_hash: Digest,
    pub binding: Digest,
    pub sample_merkle_root: Digest,
    pub alpha: i64,
    pub sample_merkle_depth: u32,
}

/// Per-sample data with Merkle authentication path.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SampleEntry {
    pub index: u32,
    pub gaussian_fixed: i64,
    pub combined_fixed: i64,
    pub bit: u8,
    pub merkle_path: Vec<Digest>,
}

/// Full payload sent into the guest.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuestInputs {
    pub public: PublicInputs,
    pub seed: Digest,
    pub secret_key: Digest,
    pub codeword: Vec<u8>,
    pub samples: Vec<SampleEntry>,
}

