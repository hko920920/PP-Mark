use std::env;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::PathBuf;

use halo2_backend::plonk::verifier::verify_proof_with_strategy;
use halo2_backend::poly::kzg::strategy::SingleStrategy;
use halo2_proofs::SerdeFormat;
use halo2_proofs::halo2curves::bn256::{Bn256, Fr, G1Affine};
use halo2_proofs::halo2curves::ff::PrimeField;
use halo2_proofs::plonk::{VerifyingKey, keygen_vk};
use halo2_proofs::poly::kzg::{
    commitment::{KZGCommitmentScheme, ParamsKZG},
    multiopen::VerifierGWC,
};
use halo2_proofs::transcript::{Blake2bRead, Challenge255, TranscriptReadBuffer};
use num_bigint::{BigInt, BigUint};
use num_traits::{Num, Zero};
use serde::Deserialize;

use halo2_prover::new::watermark::WMCircuit;

type E = Bn256;
type Curve = G1Affine;
type PCS = KZGCommitmentScheme<E>;
type Params = ParamsKZG<E>;
type VK = VerifyingKey<Curve>;
type Verifier = VerifierGWC<E>;
type Strategy = SingleStrategy<E>;

#[derive(Deserialize)]
struct PublicInputsFile {
    prompt_hash: String,
    binding: String,
    sample_merkle_root: String,
    alpha: Option<String>,
    sample_count: Option<usize>,
    sample_merkle_depth: Option<usize>,
}

fn fp_from_str_any(s: &str) -> Fr {
    let trimmed = s.trim();
    let mut negative = false;
    let mut body = trimmed;
    if let Some(rest) = body.strip_prefix("-0x") {
        negative = true;
        body = rest;
    } else if let Some(rest) = body.strip_prefix("0x") {
        body = rest;
    } else if let Some(rest) = body.strip_prefix('-') {
        negative = true;
        body = rest;
    }

    let has_hex_chars = body
        .chars()
        .any(|c| c.is_ascii_hexdigit() && !c.is_ascii_digit());
    let mut is_hex = has_hex_chars || trimmed.starts_with("0x") || trimmed.starts_with("-0x");
    // Heuristic: long numeric strings (e.g., 32-byte hex without 0x) are treated as hex.
    if !is_hex && body.len() >= 16 && body.chars().all(|c| c.is_ascii_hexdigit()) {
        is_hex = true;
    }

    let modulus = {
        let m_str = Fr::MODULUS;
        let trimmed = m_str.trim_start_matches("0x");
        BigUint::from_str_radix(trimmed, 16).expect("parse Fr modulus")
    };
    let magnitude = if is_hex {
        let mut hs = body.to_string();
        if hs.len() % 2 == 1 {
            hs.insert(0, '0');
        }
        let bytes = hex::decode(hs).expect("hex decode failed");
        BigUint::from_bytes_be(&bytes)
    } else {
        BigInt::parse_bytes(body.as_bytes(), 10)
            .unwrap_or_else(|| BigInt::zero())
            .to_biguint()
            .unwrap_or_else(BigUint::zero)
    };

    let mut reduced = magnitude % &modulus;
    if negative && !reduced.is_zero() {
        reduced = (&modulus - reduced) % &modulus;
    }

    let mut bytes = reduced.to_bytes_le();
    if bytes.len() > 32 {
        bytes.truncate(32);
    } else {
        bytes.resize(32, 0);
    }
    let mut repr = <Fr as PrimeField>::Repr::default();
    repr.as_mut().copy_from_slice(&bytes);
    Fr::from_repr(repr).unwrap_or_else(Fr::zero)
}

fn load_public_inputs(path: &str) -> (Fr, Fr, Fr, Fr, usize, Option<usize>) {
    let file: PublicInputsFile =
        serde_json::from_reader(File::open(path).expect("public open")).expect("public parse");
    let binding = fp_from_str_any(&file.binding);
    let prompt_hash = fp_from_str_any(&file.prompt_hash);
    let sample_root = fp_from_str_any(&file.sample_merkle_root);
    let alpha = fp_from_str_any(&file.alpha.unwrap_or_else(|| "0x0".to_string()));
    let sample_count = file.sample_count.unwrap_or(0);
    (
        binding,
        prompt_hash,
        sample_root,
        alpha,
        sample_count,
        file.sample_merkle_depth,
    )
}

fn main() {
    let public_path = env::var("HALO2_PUBLIC").expect("HALO2_PUBLIC missing");
    let proof_path = env::var("HALO2_PROOF").expect("HALO2_PROOF missing");
    let (binding, prompt_hash, sample_root, alpha, sample_count, sample_depth_opt) =
        load_public_inputs(&public_path);
    let instances: Vec<Vec<Vec<Fr>>> = vec![vec![vec![binding, prompt_hash, sample_root, alpha]]];

    let proof_dir = PathBuf::from(&proof_path)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("outputs"));
    let mut params_reader =
        BufReader::new(File::open(proof_dir.join("params.bin")).expect("params open"));
    let params =
        Params::read_custom(&mut params_reader, SerdeFormat::Processed).expect("params read");
    let dummy = vec![halo2_proofs::circuit::Value::unknown(); sample_count];
    let merkle_depth = sample_depth_opt.unwrap_or_else(|| {
        if sample_count <= 1 {
            0
        } else {
            (usize::BITS - (sample_count - 1).leading_zeros()) as usize
        }
    });
    let dummy_path: Vec<halo2_proofs::circuit::Value<Fr>> =
        vec![halo2_proofs::circuit::Value::unknown(); merkle_depth];
    let merkle_paths = vec![dummy_path; sample_count];
    let circuit = WMCircuit {
        secret: halo2_proofs::circuit::Value::unknown(),
        seed: halo2_proofs::circuit::Value::unknown(),
        binding: halo2_proofs::circuit::Value::unknown(),
        prompt_hash: halo2_proofs::circuit::Value::unknown(),
        sample_root: halo2_proofs::circuit::Value::unknown(),
        alpha: halo2_proofs::circuit::Value::unknown(),
        gaussian: dummy.clone(),
        combined: dummy.clone(),
        bits: dummy.clone(),
        indices: dummy,
        merkle_paths,
    };
    let vk: VK = keygen_vk(&params, &circuit).expect("vk");

    let mut proof_bytes = vec![];
    File::open(&proof_path)
        .expect("proof open")
        .read_to_end(&mut proof_bytes)
        .expect("proof read");
    let verifier_params = params.verifier_params();
    let strategy = Strategy::new(&verifier_params);
    let mut transcript = Blake2bRead::<_, Curve, Challenge255<Curve>>::init(&proof_bytes[..]);
    verify_proof_with_strategy::<PCS, Verifier, Challenge255<Curve>, _, _>(
        &verifier_params,
        &vk,
        strategy,
        &instances,
        &mut transcript,
    )
    .expect("verify");
    println!("Verifier accepted proof {}", proof_path);
}
