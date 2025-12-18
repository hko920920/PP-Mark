use halo2_poseidon::poseidon::primitives::{Mds, Spec, generate_constants};
use halo2_proofs::arithmetic::Field;
use halo2_proofs::halo2curves::bn256::Fr;

/// BN254 Poseidon spec using P128Pow5T3 parameters (width=3, rate=2).
///
/// Constants are sourced from `poseidon-primitives` (Scroll BN256 set).
#[derive(Debug, Clone, Copy)]
pub struct Bn254Spec;

impl Spec<Fr, 3, 2> for Bn254Spec {
    fn full_rounds() -> usize {
        8
    }

    fn partial_rounds() -> usize {
        // Pow5Chip expects an even number of partial rounds.
        56
    }

    fn sbox(val: Fr) -> Fr {
        val.pow_vartime([5])
    }

    fn secure_mds() -> usize {
        0
    }

    fn constants() -> (Vec<[Fr; 3]>, Mds<Fr, 3>, Mds<Fr, 3>) {
        generate_constants::<Fr, Self, 3, 2>()
    }
}
