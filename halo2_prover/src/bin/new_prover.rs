use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use halo2_poseidon::poseidon::primitives::{ConstantLength, Hash as PoseidonHash};
use halo2_proofs::SerdeFormat;
use halo2_proofs::circuit::Value;
use halo2_proofs::halo2curves::bn256::{Bn256, Fr, G1Affine};
use halo2_proofs::halo2curves::ff::PrimeField;
use halo2_proofs::plonk::{ProvingKey, VerifyingKey, create_proof, keygen_pk, keygen_vk};
use halo2_proofs::poly::kzg::{
    commitment::{KZGCommitmentScheme, ParamsKZG},
    multiopen::ProverGWC,
};
use halo2_proofs::transcript::{Blake2bWrite, Challenge255, TranscriptWriterBuffer};
use num_bigint::{BigInt, BigUint};
use num_traits::{Num, Zero};
use rand::rngs::OsRng;
use serde::Deserialize;

use halo2_prover::bn254_poseidon::Bn254Spec;
use halo2_prover::new::watermark::WMCircuit;

type E = Bn256;
type Curve = G1Affine;
type PCS = KZGCommitmentScheme<E>;
type Params = ParamsKZG<E>;
type PK = ProvingKey<Curve>;
type VK = VerifyingKey<Curve>;
type Prover<'a> = ProverGWC<'a, E>;

fn load_or_create_params(path: &std::path::Path, k: u32) -> Params {
    if path.exists() {
        let file = File::open(path).expect("open params");
        let mut reader = BufReader::new(file);
        return Params::read_custom(&mut reader, SerdeFormat::Processed).expect("read params");
    }
    let params = Params::setup(k, OsRng);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir params dir");
    }
    let mut file = BufWriter::new(File::create(path).expect("create params"));
    params
        .write_custom(&mut file, SerdeFormat::Processed)
        .expect("write params");
    params
}

#[derive(Deserialize)]
struct PublicInputsFile {
    prompt_hash: String,
    binding: String,
    sample_merkle_root: String,
    alpha: Option<String>,
    sample_merkle_depth: Option<usize>,
}

#[derive(Deserialize)]
struct SampleObservationFile {
    index: u64,
}

#[derive(Deserialize)]
struct WitnessFile {
    secret_key: String,
    seed: String,
    gaussian_fixed: Vec<String>,
    combined_fixed: Vec<String>,
    bits: Vec<u64>,
    sample_observations: Vec<SampleObservationFile>,
    sample_merkle_paths: Vec<Vec<String>>,
    alpha_fixed: Option<String>,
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

fn load_public_inputs(path: &str) -> (Fr, Fr, Fr, Fr, Option<usize>) {
    let file: PublicInputsFile =
        serde_json::from_reader(File::open(path).expect("public open")).expect("public parse");
    let binding = fp_from_str_any(&file.binding);
    let prompt_hash = fp_from_str_any(&file.prompt_hash);
    let sample_root = fp_from_str_any(&file.sample_merkle_root);
    let alpha = fp_from_str_any(&file.alpha.unwrap_or_else(|| "0x0".to_string()));
    (
        binding,
        prompt_hash,
        sample_root,
        alpha,
        file.sample_merkle_depth,
    )
}

fn load_witness(
    path: &str,
) -> (
    Fr,
    Fr,
    Vec<Value<Fr>>,
    Vec<Value<Fr>>,
    Vec<Value<Fr>>,
    Vec<Value<Fr>>,
    Vec<Vec<Value<Fr>>>,
    Fr,
) {
    let file: WitnessFile =
        serde_json::from_reader(File::open(path).expect("witness open")).expect("witness parse");
    let sample_count = file.sample_observations.len();
    if file.gaussian_fixed.len() != sample_count
        || file.combined_fixed.len() != sample_count
        || file.bits.len() != sample_count
        || file.sample_merkle_paths.len() != sample_count
    {
        panic!("witness vector lengths do not match sample count");
    }
    let secret = fp_from_str_any(&file.secret_key);
    let seed = fp_from_str_any(&file.seed);
    let gaussian = file
        .gaussian_fixed
        .iter()
        .map(|s| Value::known(fp_from_str_any(s)))
        .collect();
    let combined = file
        .combined_fixed
        .iter()
        .map(|s| Value::known(fp_from_str_any(s)))
        .collect();
    let bits = file
        .bits
        .iter()
        .map(|b| Value::known(Fr::from(*b)))
        .collect();
    let indices = file
        .sample_observations
        .iter()
        .map(|o| Value::known(Fr::from(o.index)))
        .collect();
    let paths: Vec<Vec<Value<Fr>>> = file
        .sample_merkle_paths
        .iter()
        .map(|path| {
            path.iter()
                .map(|s| Value::known(fp_from_str_any(s)))
                .collect()
        })
        .collect();
    let alpha = fp_from_str_any(&file.alpha_fixed.unwrap_or_else(|| "0x0".to_string()));
    (
        secret, seed, gaussian, combined, bits, indices, paths, alpha,
    )
}

#[derive(Deserialize)]
struct DaemonRequest {
    public: String,
    witness: String,
    proof: String,
}

fn create_keys_for_circuit(params: &Params, circuit: &WMCircuit) -> (VK, PK) {
    let vk = keygen_vk(params, circuit).expect("vk");
    let pk = keygen_pk(params, vk.clone(), circuit).expect("pk");
    (vk, pk)
}

fn main() {
    let daemon_mode = env::var("HALO2_DAEMON")
        .ok()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if daemon_mode {
        let k: u32 = env::var("HALO2_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10);
        let params_path = env::var("HALO2_PARAMS")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(format!("outputs/params_k{}.bin", k)));
        let params = load_or_create_params(&params_path, k);

        // PK/VK will be initialized on first request (requires circuit shape with sample_count).
        let mut cached_vk: Option<VK> = None;
        let mut cached_pk: Option<PK> = None;

        let stdin = std::io::stdin();
        let mut lines = stdin.lock().lines();
        eprintln!("halo2_prover daemon ready (k={})", k);

        while let Some(Ok(line)) = lines.next() {
            if line.trim().is_empty() {
                continue;
            }
            let req: DaemonRequest =
                serde_json::from_str(&line).expect("daemon request JSON parse failed");

            let (binding, prompt_hash, sample_root, alpha, _sample_depth_opt) =
                load_public_inputs(&req.public);
            let (secret, seed, gaussian, combined, bits, indices, merkle_paths, alpha_fixed) =
                load_witness(&req.witness);

            let circuit = WMCircuit {
                secret: Value::known(secret),
                seed: Value::known(seed),
                binding: Value::known(binding),
                prompt_hash: Value::known(prompt_hash),
                sample_root: Value::known(sample_root),
                alpha: Value::known(alpha_fixed),
                gaussian: gaussian.clone(),
                combined: combined.clone(),
                bits: bits.clone(),
                indices: indices.clone(),
                merkle_paths: merkle_paths.clone(),
            };

            if cached_pk.is_none() || cached_vk.is_none() {
                let (vk, pk) = create_keys_for_circuit(&params, &circuit);
                cached_vk = Some(vk);
                cached_pk = Some(pk);
            }

            let instances: Vec<Vec<Vec<Fr>>> =
                vec![vec![vec![binding, prompt_hash, sample_root, alpha]]];

            let pk = cached_pk.as_ref().expect("pk cached");

            let mut transcript =
                Blake2bWrite::<Vec<u8>, Curve, Challenge255<Curve>>::init(Vec::new());
            create_proof::<PCS, Prover<'_>, Challenge255<Curve>, _, _, _>(
                &params,
                pk,
                &[circuit.clone()],
                &instances,
                OsRng,
                &mut transcript,
            )
            .expect("prove");
            let proof = transcript.finalize();

            let proof_path_buf = PathBuf::from(&req.proof);
            if let Some(parent) = proof_path_buf.parent() {
                std::fs::create_dir_all(parent).expect("mkdir proof dir");
            }
            let mut file = File::create(&proof_path_buf).expect("create proof");
            file.write_all(&proof).expect("write proof");
            eprintln!("halo2_prover daemon: wrote {}", proof_path_buf.display());
        }
        return;
    }

    let public_path = env::var("HALO2_PUBLIC").expect("HALO2_PUBLIC missing");
    let witness_path = env::var("HALO2_WITNESS").expect("HALO2_WITNESS missing");
    let proof_path = env::var("HALO2_PROOF").expect("HALO2_PROOF missing");
    let k: u32 = env::var("HALO2_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    let (binding, prompt_hash, sample_root, alpha, _sample_depth_opt) =
        load_public_inputs(&public_path);
    let (secret, seed, gaussian, combined, bits, indices, merkle_paths, alpha_fixed) =
        load_witness(&witness_path);

    let circuit = WMCircuit {
        secret: Value::known(secret),
        seed: Value::known(seed),
        binding: Value::known(binding),
        prompt_hash: Value::known(prompt_hash),
        sample_root: Value::known(sample_root),
        alpha: Value::known(alpha_fixed),
        gaussian,
        combined,
        bits,
        indices,
        merkle_paths,
    };

    let proof_path_buf = PathBuf::from(&proof_path);
    let proof_dir = proof_path_buf
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("outputs"));
    let params_path = proof_dir.join("params.bin");

    let params = load_or_create_params(&params_path, k);
    let vk = keygen_vk(&params, &circuit).expect("vk");
    let pk = keygen_pk(&params, vk.clone(), &circuit).expect("pk");

    let instances: Vec<Vec<Vec<Fr>>> = vec![vec![vec![binding, prompt_hash, sample_root, alpha]]];

    #[cfg(debug_assertions)]
    {
        let mock = halo2_proofs::dev::MockProver::run(k, &circuit, instances[0].clone())
            .expect("mock run");
        mock.verify().expect("circuit constraints not satisfied");
    }

    let mut transcript = Blake2bWrite::<Vec<u8>, Curve, Challenge255<Curve>>::init(Vec::new());
    create_proof::<PCS, Prover<'_>, Challenge255<Curve>, _, _, _>(
        &params,
        &pk,
        &[circuit.clone()],
        &instances,
        OsRng,
        &mut transcript,
    )
    .expect("prove");
    let proof = transcript.finalize();

    if let Some(parent) = proof_path_buf.parent() {
        std::fs::create_dir_all(parent).expect("mkdir proof dir");
    }

    let mut file = File::create(&proof_path_buf).expect("create proof");
    file.write_all(&proof).expect("write proof");
}
