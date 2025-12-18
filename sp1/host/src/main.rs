use anyhow::{anyhow, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use sp1_sdk::{include_elf, utils, ProverClient, SP1ProofWithPublicValues, SP1Stdin};
use std::fs;
use std::path::PathBuf;
use std::env;

#[derive(Debug, Deserialize)]
struct RawPublicInputs {
    ctx_hash: String,
    binding: String,
    sample_merkle_root: String,
    sample_count: Option<usize>,
    alpha: Option<String>,
    sample_merkle_depth: Option<u32>,
    model_id: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    lut_path: Option<String>,
}

#[derive(Debug)]
struct PublicInputs {
    ctx_hash: [u8; 32],
    binding: [u8; 32],
    sample_merkle_root: [u8; 32],
    alpha: i64,
    sample_merkle_depth: u32,
    sample_count: Option<usize>,
    model_id: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    lut_path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawObservation {
    index: u32,
    uniform: Option<f64>,
    z_expected: Option<f64>,
    z_observed: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RawWitness {
    secret_key: String,
    seed: String,
    codeword: String,
    sample_observations: Vec<RawObservation>,
    gaussian_fixed: Option<Vec<String>>,
    combined_fixed: Option<Vec<String>>,
    bits: Option<Vec<u8>>,
    alpha_fixed: Option<String>,
    sample_merkle_paths: Option<Vec<Vec<String>>>,
}

#[derive(Debug)]
struct WitnessParsed {
    secret_key: [u8; 32],
    seed: [u8; 32],
    codeword: Vec<u8>,
    samples: Vec<SampleEntryHost>,
}

#[derive(Debug)]
struct SampleEntryHost {
    index: u32,
    gaussian_fixed: i64,
    combined_fixed: i64,
    bit: u8,
    merkle_path: Vec<[u8; 32]>,
}

fn parse_hex_32(raw: &str) -> Result<[u8; 32]> {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        s = rest;
    }
    let mut s = s.to_string();
    if s.len() % 2 == 1 {
        s.insert(0, '0');
    }
    let bytes = hex::decode(&s)?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| anyhow!("expected 32-byte hex, got {} digits", s.len()))?;
    Ok(arr)
}

fn load_public_inputs(path: &PathBuf) -> Result<PublicInputs> {
    let data = std::fs::read_to_string(path)?;
    let raw: RawPublicInputs = serde_json::from_str(&data)?;
    let ctx_hash = parse_hex_32(&raw.ctx_hash)?;
    let binding = parse_hex_32(&raw.binding)?;
    let sample_merkle_root = parse_hex_32(&raw.sample_merkle_root)?;
    let alpha = raw
        .alpha
        .as_deref()
        .map(|v| {
            if let Some(hex) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
                i64::from_str_radix(hex, 16)
            } else {
                v.parse::<i64>()
            }
        })
        .transpose()?
        .ok_or_else(|| anyhow!("alpha missing"))?;
    let sample_merkle_depth = raw.sample_merkle_depth.unwrap_or(0);
    Ok(PublicInputs {
        ctx_hash,
        binding,
        sample_merkle_root,
        alpha,
        sample_merkle_depth,
        sample_count: raw.sample_count,
        model_id: raw.model_id,
        width: raw.width,
        height: raw.height,
        lut_path: raw.lut_path,
    })
}

fn parse_i64_list(raw: &[String]) -> Result<Vec<i64>> {
    raw.iter()
        .map(|s| s.parse::<i64>().map_err(|e| e.into()))
        .collect()
}

fn parse_paths(paths: &[Vec<String>]) -> Result<Vec<Vec<[u8; 32]>>> {
    paths
        .iter()
        .map(|path| {
            path.iter()
                .map(|chunk| parse_hex_32(chunk))
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

fn load_witness(path: &PathBuf) -> Result<WitnessParsed> {
    let data = std::fs::read_to_string(path)?;
    let raw: RawWitness = serde_json::from_str(&data)?;
    if raw.sample_observations.is_empty() {
        anyhow::bail!("sample_observations is empty");
    }
    let secret_bytes = hex::decode(raw.secret_key.trim_start_matches("0x"))?;
    let seed_bytes = hex::decode(raw.seed.trim_start_matches("0x"))?;
    if secret_bytes.len() != 32 || seed_bytes.len() != 32 {
        anyhow::bail!("secret_key and seed must be 32 bytes");
    }
    let bits = raw.bits.ok_or_else(|| anyhow!("bits missing"))?;
    let gaussian_fixed =
        parse_i64_list(&raw.gaussian_fixed.ok_or_else(|| anyhow!("gaussian_fixed missing"))?)?;
    let combined_fixed =
        parse_i64_list(&raw.combined_fixed.ok_or_else(|| anyhow!("combined_fixed missing"))?)?;
    let paths = parse_paths(
        &raw.sample_merkle_paths
            .ok_or_else(|| anyhow!("sample_merkle_paths missing"))?,
    )?;

    if gaussian_fixed.len() != combined_fixed.len()
        || gaussian_fixed.len() != bits.len()
        || gaussian_fixed.len() != raw.sample_observations.len()
        || gaussian_fixed.len() != paths.len()
    {
        anyhow::bail!("witness vectors must have matching lengths");
    }

    let mut samples: Vec<SampleEntryHost> = Vec::with_capacity(gaussian_fixed.len());
    for i in 0..gaussian_fixed.len() {
        samples.push(SampleEntryHost {
            index: raw.sample_observations[i].index,
            gaussian_fixed: gaussian_fixed[i],
            combined_fixed: combined_fixed[i],
            bit: bits[i],
            merkle_path: paths[i].clone(),
        });
    }

    let mut seed_arr = [0u8; 32];
    seed_arr.copy_from_slice(&seed_bytes);
    let mut secret_arr = [0u8; 32];
    secret_arr.copy_from_slice(&secret_bytes);

    let codeword = hex::decode(raw.codeword.trim_start_matches("0x"))?;

    Ok(WitnessParsed {
        secret_key: secret_arr,
        seed: seed_arr,
        codeword,
        samples,
    })
}

fn cache_dir() -> PathBuf {
    std::env::var("SP1_PKVK_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("target/sp1/keys"))
}

fn digest_elf(elf: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(elf);
    hex::encode(hasher.finalize())
}

fn load_cached_keys(digest: &str) -> Option<(sp1_sdk::SP1ProvingKey, sp1_sdk::SP1VerifyingKey)> {
    let dir = cache_dir();
    let pk_path = dir.join(format!("{digest}.pk"));
    let vk_path = dir.join(format!("{digest}.vk"));
    let pk_bytes = fs::read(pk_path).ok()?;
    let vk_bytes = fs::read(vk_path).ok()?;
    let pk: sp1_sdk::SP1ProvingKey = bincode::deserialize(&pk_bytes).ok()?;
    let vk: sp1_sdk::SP1VerifyingKey = bincode::deserialize(&vk_bytes).ok()?;
    Some((pk, vk))
}

fn store_keys(
    digest: &str,
    pk: &sp1_sdk::SP1ProvingKey,
    vk: &sp1_sdk::SP1VerifyingKey,
) -> Result<()> {
    let dir = cache_dir();
    fs::create_dir_all(&dir)?;
    let pk_path = dir.join(format!("{digest}.pk"));
    let vk_path = dir.join(format!("{digest}.vk"));
    fs::write(pk_path, bincode::serialize(pk)?)?;
    fs::write(vk_path, bincode::serialize(vk)?)?;
    Ok(())
}

fn load_keys_from_path(pk_path: Option<&str>, vk_path: Option<&str>) -> Option<(sp1_sdk::SP1ProvingKey, sp1_sdk::SP1VerifyingKey)> {
    match (pk_path, vk_path) {
        (Some(pk), Some(vk)) => {
            let pk_bytes = fs::read(pk).ok()?;
            let vk_bytes = fs::read(vk).ok()?;
            let pk: sp1_sdk::SP1ProvingKey = bincode::deserialize(&pk_bytes).ok()?;
            let vk: sp1_sdk::SP1VerifyingKey = bincode::deserialize(&vk_bytes).ok()?;
            Some((pk, vk))
        }
        _ => None,
    }
}

fn main() -> Result<()> {
    // ELF for the SP1 guest (compiled via sp1/guest).
    const GUEST_ELF: &[u8] = include_elf!("sp1-genguard-guest");
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: sp1-genguard-host prove|verify ... (stub)");
        std::process::exit(1);
    }
    match args.get(1).map(String::as_str) {
        Some("prove") => {
            let public_idx = args
                .iter()
                .position(|s| s == "--public")
                .ok_or_else(|| anyhow!("--public path required"))?;
            let witness_idx = args
                .iter()
                .position(|s| s == "--witness")
                .ok_or_else(|| anyhow!("--witness path required"))?;
            let public = PathBuf::from(
                args.get(public_idx + 1)
                    .ok_or_else(|| anyhow!("--public value missing"))?,
            );
            let witness = PathBuf::from(
                args.get(witness_idx + 1)
                    .ok_or_else(|| anyhow!("--witness value missing"))?,
            );
            let receipt = args
                .iter()
                .position(|s| s == "--receipt")
                .and_then(|i| args.get(i + 1))
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("receipt.bin"));
            let public_inputs = load_public_inputs(&public)?;
            let wit = load_witness(&witness)?;
            let guest_inputs = sp1_genguard_guest::GuestInputs {
                public: sp1_genguard_guest::RawPublicInputs {
                    ctx_hash: public_inputs.ctx_hash,
                    binding: public_inputs.binding,
                    sample_merkle_root: public_inputs.sample_merkle_root,
                    alpha: public_inputs.alpha,
                    sample_merkle_depth: public_inputs.sample_merkle_depth,
                    model_id: public_inputs.model_id.clone(),
                    width: public_inputs.width,
                    height: public_inputs.height,
                    sample_count: public_inputs.sample_count.map(|v| v as u32),
                    lut_path: public_inputs.lut_path.clone(),
                },
                seed: wit.seed,
                secret_key: wit.secret_key,
                codeword: wit.codeword,
                samples: wit
                    .samples
                    .into_iter()
                    .map(|s| sp1_genguard_guest::SampleEntry {
                        index: s.index,
                        gaussian_fixed: s.gaussian_fixed,
                        combined_fixed: s.combined_fixed,
                        bit: s.bit,
                        merkle_path: s.merkle_path,
                    })
                    .collect(),
            };

            utils::setup_logger();
            let client = ProverClient::from_env();

            let mut stdin = SP1Stdin::new();
            stdin.write(&guest_inputs);

            let digest = digest_elf(GUEST_ELF);
            let pk_path_env = env::var("SP1_PK_PATH").ok();
            let vk_path_env = env::var("SP1_VK_PATH").ok();
            let (pk, vk) = if let Some((pk, vk)) = load_keys_from_path(pk_path_env.as_deref(), vk_path_env.as_deref()) {
                println!("Using PK/VK from env (SP1_PK_PATH/SP1_VK_PATH)");
                (pk, vk)
            } else if let Some((pk, vk)) = load_cached_keys(&digest) {
                println!("Using cached PK/VK (digest={})", digest);
                (pk, vk)
            } else {
                println!("Running setup (digest={})...", digest);
                let (pk, vk) = client.setup(GUEST_ELF);
                let _ = store_keys(&digest, &pk, &vk);
                (pk, vk)
            };
            // Optional execute to sanity-check (skip when SP1_SKIP_EXECUTE=true)
            let skip_execute = std::env::var("SP1_SKIP_EXECUTE")
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !skip_execute {
                client.execute(GUEST_ELF, &stdin).run()?;
            }

            let proof_mode = std::env::var("SP1_PROOF_MODE").unwrap_or_else(|_| "core".to_string());
            println!("Generating proof (mode={})...", proof_mode);
            let proof: SP1ProofWithPublicValues = match proof_mode.as_str() {
                "compressed" => client.prove(&pk, &stdin).compressed().run()?,
                "plonk" => client.prove(&pk, &stdin).plonk().run()?,
                "groth16" => client.prove(&pk, &stdin).groth16().run()?,
                _ => client.prove(&pk, &stdin).core().run()?,
            };
            // Optional verify after prove (skip when SP1_SKIP_VERIFY=true)
            let skip_verify = std::env::var("SP1_SKIP_VERIFY")
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if !skip_verify {
                client.verify(&proof, &vk)?;
            }

            if let Some(parent) = receipt.parent() {
                fs::create_dir_all(parent)?;
            }
            let encoded = bincode::serialize(&proof)?;
            fs::write(&receipt, encoded)?;
            println!(
                "SP1 proof generated and verified; receipt -> {}",
                receipt.display()
            );
        }
        Some("verify") => {
            let receipt_idx = args
                .iter()
                .position(|s| s == "--receipt")
                .ok_or_else(|| anyhow!("--receipt path required"))?;
            let receipt = PathBuf::from(
                args.get(receipt_idx + 1)
                    .ok_or_else(|| anyhow!("--receipt value missing"))?,
            );
            let data = fs::read(&receipt)?;
            let proof: SP1ProofWithPublicValues = bincode::deserialize(&data)?;

            utils::setup_logger();
            let client = ProverClient::from_env();
            let vk_path_env = env::var("SP1_VK_PATH").ok();
            let vk = if let Some(path) = vk_path_env {
                let bytes = fs::read(path)?;
                bincode::deserialize(&bytes)?
            } else {
                let (_pk, vk) = client.setup(GUEST_ELF);
                vk
            };
            client.verify(&proof, &vk)?;
            println!("SP1 receipt verified: {}", receipt.display());
        }
        _ => {
            eprintln!("Unknown command; use prove|verify");
            std::process::exit(1);
        }
    }
    Ok(())
}
