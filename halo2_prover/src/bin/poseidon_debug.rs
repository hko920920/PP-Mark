use halo2_poseidon::poseidon::primitives::{ConstantLength, Hash};
use halo2_proofs::halo2curves::bn256::Fr;
use halo2_proofs::halo2curves::ff::PrimeField;
use halo2_prover::bn254_poseidon::Bn254Spec;
use num_bigint::BigUint;

fn fp_from_hex(s: &str) -> Fr {
    let body = s.trim_start_matches("0x");
    let magnitude = BigUint::parse_bytes(body.as_bytes(), 16).expect("hex parse");
    let modulus = {
        let m_str = Fr::MODULUS;
        let trimmed = m_str.trim_start_matches("0x");
        BigUint::parse_bytes(trimmed.as_bytes(), 16).expect("mod parse")
    };
    let reduced = magnitude % modulus;
    let mut bytes = reduced.to_bytes_le();
    bytes.resize(32, 0);
    let mut repr = <Fr as PrimeField>::Repr::default();
    repr.as_mut().copy_from_slice(&bytes);
    Fr::from_repr(repr).unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: poseidon_debug <a_hex> <b_hex> <c_hex>");
        std::process::exit(1);
    }
    let a = fp_from_hex(&args[1]);
    let b = fp_from_hex(&args[2]);
    let c = fp_from_hex(&args[3]);
    let hasher = Hash::<_, Bn254Spec, ConstantLength<3>, 3, 2>::init();
    let out = hasher.hash([a, b, c]);
    println!("result=0x{}", hex::encode(out.to_repr()));
}
