use crate::bn254_poseidon::Bn254Spec;
use halo2_frontend::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Error as ErrorFront, Expression, Instance,
        Selector,
    },
};
use halo2_poseidon::poseidon::{
    Hash as PoseidonHash, Pow5Chip, Pow5Config, primitives::ConstantLength,
};
use halo2_proofs::halo2curves::bn256::Fr;
use halo2_proofs::poly::Rotation;

/// Circuit configuration for Poseidon binding + sampled observation checks.
#[derive(Clone, Debug)]
pub struct WMConfig {
    pub poseidon: Pow5Config<Fr, 3, 2>,
    pub state: [Column<Advice>; 3],
    pub public_binding: Column<Advice>,
    pub public_prompt: Column<Advice>,
    pub public_sample_root: Column<Advice>,
    pub witness_seed: Column<Advice>,
    pub witness_secret: Column<Advice>,
    pub gaussian: Column<Advice>,
    pub combined: Column<Advice>,
    pub bit: Column<Advice>,
    pub alpha: Column<Advice>,
    pub index: Column<Advice>,
    pub sibling: Column<Advice>,
    pub q_bool: Selector,
    pub q_combined: Selector,
    pub instance: Column<Instance>,
}

#[derive(Clone, Default)]
pub struct WMCircuit {
    pub secret: Value<Fr>,
    pub seed: Value<Fr>,
    pub binding: Value<Fr>,
    pub prompt_hash: Value<Fr>,
    pub sample_root: Value<Fr>,
    pub alpha: Value<Fr>,
    pub gaussian: Vec<Value<Fr>>,
    pub combined: Vec<Value<Fr>>,
    pub bits: Vec<Value<Fr>>,
    pub indices: Vec<Value<Fr>>,
    pub merkle_paths: Vec<Vec<Value<Fr>>>,
}

impl WMCircuit {
    fn poseidon_hash_pair(
        poseidon_cfg: &Pow5Config<Fr, 3, 2>,
        layouter: &mut impl Layouter<Fr>,
        left: AssignedCell<Fr, Fr>,
        right: AssignedCell<Fr, Fr>,
    ) -> Result<AssignedCell<Fr, Fr>, ErrorFront> {
        let hasher = PoseidonHash::<_, _, Bn254Spec, ConstantLength<2>, 3, 2>::init(
            Pow5Chip::construct(poseidon_cfg.clone()),
            layouter.namespace(|| "poseidon init"),
        )?;
        hasher.hash(layouter.namespace(|| "poseidon hash"), [left, right])
    }

    fn poseidon_hash_three(
        poseidon_cfg: &Pow5Config<Fr, 3, 2>,
        layouter: &mut impl Layouter<Fr>,
        inputs: [AssignedCell<Fr, Fr>; 3],
    ) -> Result<AssignedCell<Fr, Fr>, ErrorFront> {
        let hasher = PoseidonHash::<_, _, Bn254Spec, ConstantLength<3>, 3, 2>::init(
            Pow5Chip::construct(poseidon_cfg.clone()),
            layouter.namespace(|| "poseidon init len3"),
        )?;
        hasher.hash(layouter.namespace(|| "poseidon hash len3"), inputs)
    }
}

impl Circuit<Fr> for WMCircuit {
    type Config = WMConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::default()
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        let state: [Column<Advice>; 3] = (0..3)
            .map(|_| meta.advice_column())
            .collect::<Vec<_>>()
            .try_into()
            .expect("state columns");
        let partial_sbox = meta.advice_column();
        let rc_a: [Column<_>; 3] = (0..3)
            .map(|_| meta.fixed_column())
            .collect::<Vec<_>>()
            .try_into()
            .expect("rc_a");
        let rc_b: [Column<_>; 3] = (0..3)
            .map(|_| meta.fixed_column())
            .collect::<Vec<_>>()
            .try_into()
            .expect("rc_b");
        meta.enable_constant(rc_b[0]);

        let poseidon = Pow5Chip::configure::<Bn254Spec>(meta, state, partial_sbox, rc_a, rc_b);

        let public_binding = meta.advice_column();
        let public_prompt = meta.advice_column();
        let public_sample_root = meta.advice_column();
        let witness_seed = meta.advice_column();
        let witness_secret = meta.advice_column();
        let gaussian = meta.advice_column();
        let combined = meta.advice_column();
        let bit = meta.advice_column();
        let alpha = meta.advice_column();
        let index = meta.advice_column();
        let sibling = meta.advice_column();

        let q_bool = meta.selector();
        let q_combined = meta.selector();

        let instance = meta.instance_column();
        meta.enable_equality(instance);
        for col in state.iter().chain(
            [
                public_binding,
                public_prompt,
                public_sample_root,
                witness_seed,
                witness_secret,
                gaussian,
                combined,
                bit,
                alpha,
                index,
                sibling,
            ]
            .iter(),
        ) {
            meta.enable_equality(*col);
        }

        meta.create_gate("bit is boolean", |meta| {
            let q = meta.query_selector(q_bool);
            let b = meta.query_advice(bit, Rotation::cur());
            let one = Expression::Constant(Fr::one());
            vec![q * b.clone() * (one - b)]
        });

        meta.create_gate("combined = gaussian + alpha*(2*bit-1)", |meta| {
            let q = meta.query_selector(q_combined);
            let g = meta.query_advice(gaussian, Rotation::cur());
            let c = meta.query_advice(combined, Rotation::cur());
            let b = meta.query_advice(bit, Rotation::cur());
            let a = meta.query_advice(alpha, Rotation::cur());
            let two = Expression::Constant(Fr::from(2));
            let one = Expression::Constant(Fr::one());
            let sign = b * two - one;
            vec![q * (g + a * sign - c)]
        });

        WMConfig {
            poseidon,
            state,
            public_binding,
            public_prompt,
            public_sample_root,
            witness_seed,
            witness_secret,
            gaussian,
            combined,
            bit,
            alpha,
            index,
            sibling,
            q_bool,
            q_combined,
            instance,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), ErrorFront> {
        // Public inputs: load binding/prompt/sample_root/alpha from instance columns.
        let (public_binding_cell, public_prompt_cell, public_sample_root_cell, _alpha_cell) =
            layouter.assign_region(
                || "load publics",
                |mut region| {
                    let mut row = 0;
                    let b = region.assign_advice_from_instance(
                        || "binding",
                        config.instance,
                        0,
                        config.public_binding,
                        row,
                    )?;
                    row += 1;
                    let p = region.assign_advice_from_instance(
                        || "prompt",
                        config.instance,
                        1,
                        config.public_prompt,
                        row,
                    )?;
                    row += 1;
                    let s_root = region.assign_advice_from_instance(
                        || "sample_root",
                        config.instance,
                        2,
                        config.public_sample_root,
                        row,
                    )?;
                    row += 1;
                    let a = region.assign_advice_from_instance(
                        || "alpha",
                        config.instance,
                        3,
                        config.alpha,
                        row,
                    )?;
                    Ok((b, p, s_root, a))
                },
            )?;

        // Witness inputs for binding hash.
        let (secret_cell, seed_cell) = layouter.assign_region(
            || "load binding inputs",
            |mut region| {
                let secret_cell =
                    region.assign_advice(|| "secret", config.witness_secret, 0, || self.secret)?;
                let seed_cell =
                    region.assign_advice(|| "seed", config.witness_seed, 1, || self.seed)?;
                Ok((secret_cell, seed_cell))
            },
        )?;

        // Poseidon(binding) check: binding = Poseidon(prompt_hash, seed, secret).
        let binding_computed = Self::poseidon_hash_three(
            &config.poseidon,
            &mut layouter,
            [public_prompt_cell.clone(), seed_cell, secret_cell],
        )?;
        layouter.assign_region(
            || "enforce binding equals public",
            |mut region| {
                region.constrain_equal(binding_computed.cell(), public_binding_cell.cell())?;
                Ok(())
            },
        )?;

        // Process samples.
        let sample_count = self.gaussian.len();
        if sample_count != self.combined.len()
            || sample_count != self.bits.len()
            || sample_count != self.indices.len()
            || sample_count != self.merkle_paths.len()
        {
            return Err(ErrorFront::Synthesis);
        }

        for (i, (((g, c), b), idx)) in self
            .gaussian
            .iter()
            .zip(self.combined.iter())
            .zip(self.bits.iter())
            .zip(self.indices.iter())
            .enumerate()
        {
            let (g_cell, c_cell, b_cell, idx_cell) = layouter.assign_region(
                || format!("sample {} advice", i),
                |mut region| {
                    let mut row = 0;
                    let g_cell =
                        region.assign_advice(|| "gaussian", config.gaussian, row, || *g)?;
                    let c_cell =
                        region.assign_advice(|| "combined", config.combined, row, || *c)?;
                    let b_cell = region.assign_advice(|| "bit", config.bit, row, || *b)?;
                    let _alpha_row =
                        region.assign_advice(|| "alpha", config.alpha, row, || self.alpha)?;
                    config.q_bool.enable(&mut region, row)?;
                    config.q_combined.enable(&mut region, row)?;
                    row += 1;

                    let idx_cell = region.assign_advice(|| "index", config.index, row, || *idx)?;
                    // Reuse alpha value across rows.
                    let _ =
                        region.assign_advice(|| "alpha copy", config.alpha, row, || self.alpha)?;
                    Ok((g_cell, c_cell, b_cell, idx_cell))
                },
            )?;

            // Leaf hash = Poseidon(index, gaussian, combined, bit) via chained pairwise hashes.
            let leaf_hash =
                Self::poseidon_hash_pair(&config.poseidon, &mut layouter, idx_cell, g_cell)?;
            let leaf_hash =
                Self::poseidon_hash_pair(&config.poseidon, &mut layouter, leaf_hash, c_cell)?;
            let mut leaf_hash =
                Self::poseidon_hash_pair(&config.poseidon, &mut layouter, leaf_hash, b_cell)?;

            // Fold Merkle path.
            let mut position = i;
            for sibling_val in self.merkle_paths[i].iter() {
                let sib_cell = layouter.assign_region(
                    || format!("sibling sample {}", i),
                    |mut region| {
                        region.assign_advice(|| "sibling", config.sibling, 0, || *sibling_val)
                    },
                )?;
                leaf_hash = if position % 2 == 0 {
                    Self::poseidon_hash_pair(&config.poseidon, &mut layouter, leaf_hash, sib_cell)?
                } else {
                    Self::poseidon_hash_pair(&config.poseidon, &mut layouter, sib_cell, leaf_hash)?
                };
                position /= 2;
            }

            // Constrain Merkle root against the public instance.
            layouter.assign_region(
                || format!("merkle root eq {}", i),
                |mut region| {
                    region.constrain_equal(leaf_hash.cell(), public_sample_root_cell.cell())?;
                    Ok(())
                },
            )?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2_backend::plonk::verifier::verify_proof_with_strategy;
    use halo2_backend::poly::kzg::strategy::SingleStrategy;
    use halo2_poseidon::poseidon::primitives::{ConstantLength, Hash};
    use halo2_proofs::dev::MockProver;
    use halo2_proofs::halo2curves::ff::PrimeField;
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

    #[test]
    fn binding_matches_poseidon_hash() {
        // Values sampled from artifacts/outputs/out_halo2_small_check5.
        let prompt_hash =
            fp_from_hex("0x5afe34119a2b7bab3b7d6faa21c326d5c7e4a9c4237da27620c1680d5cf58c0");
        let seed =
            fp_from_hex("0x0101010101010101010101010101010101010101010101010101010101010101");
        let secret =
            fp_from_hex("0x2767fc33cc697e05f617a7443a8848803db0a4578cbb61571901f8e6bf47c6fd");
        let binding_expected =
            Hash::<_, Bn254Spec, ConstantLength<3>, 3, 2>::init().hash([prompt_hash, seed, secret]);
        let circuit = WMCircuit {
            secret: Value::known(secret),
            seed: Value::known(seed),
            binding: Value::known(binding_expected),
            prompt_hash: Value::known(prompt_hash),
            sample_root: Value::known(Fr::zero()),
            alpha: Value::known(Fr::zero()),
            gaussian: vec![],
            combined: vec![],
            bits: vec![],
            indices: vec![],
            merkle_paths: vec![],
        };
        let k = 9;
        let instances = vec![vec![binding_expected, prompt_hash, Fr::zero(), Fr::zero()]];
        let prover = MockProver::run(k, &circuit, instances).expect("mock prover");
        prover
            .verify()
            .expect("binding should satisfy poseidon constraint");
    }
    #[test]
    #[ignore = "icicle+ec-gpu proving path still fails Synthesis on this host; enable when prover is stable"]
    fn binding_matches_poseidon_hash_real_proof_k20() {
        use halo2_proofs::{
            dev::MockProver,
            plonk::{create_proof, keygen_pk, keygen_vk},
            poly::kzg::{
                commitment::{KZGCommitmentScheme, ParamsKZG},
                multiopen::{ProverGWC, VerifierGWC},
            },
            transcript::{
                Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer,
                TranscriptWriterBuffer,
            },
        };
        use halo2curves::bn256::{Bn256, Fr, G1Affine};
        use rand::rngs::OsRng;

        type E = Bn256;
        type PCS = KZGCommitmentScheme<E>;

        // === 기존 작은 테스트와 동일한 입력 ===
        let prompt_hash =
            fp_from_hex("0x5afe34119a2b7bab3b7d6faa21c326d5c7e4a9c4237da27620c1680d5cf58c0");
        let seed =
            fp_from_hex("0x0101010101010101010101010101010101010101010101010101010101010101");
        let secret =
            fp_from_hex("0x2767fc33cc697e05f617a7443a8848803db0a4578cbb61571901f8e6bf47c6fd");

        // BN254 Poseidon Spec(P128Pow5T3) 해시
        let binding_expected =
            Hash::<_, Bn254Spec, ConstantLength<3>, 3, 2>::init().hash([prompt_hash, seed, secret]);

        let circuit = WMCircuit {
            secret: Value::known(secret),
            seed: Value::known(seed),
            binding: Value::known(binding_expected),
            prompt_hash: Value::known(prompt_hash),

            // 나머지는 기존 테스트처럼 0/빈 벡터
            sample_root: Value::known(Fr::zero()),
            alpha: Value::known(Fr::zero()),
            gaussian: vec![],
            combined: vec![],
            bits: vec![],
            indices: vec![],
            merkle_paths: vec![],
        };

        // ==== 여기서부터 진짜 proving 경로 + 큰 k ====
        let k: u32 = 20;

        // 1) MockProver로 k=20에서도 constraint 만족 확인
        let instances_vec = vec![vec![binding_expected, prompt_hash, Fr::zero(), Fr::zero()]];
        let prover = MockProver::run(k, &circuit, instances_vec.clone()).expect("mock prover");
        prover.assert_satisfied();

        // 2) KZG params / keygen
        let mut rng = OsRng;
        let params: ParamsKZG<E> = ParamsKZG::setup(k, &mut rng);

        let vk = keygen_vk(&params, &circuit).expect("vk should not fail");
        let pk = keygen_pk(&params, vk, &circuit).expect("pk should not fail");

        // 3) Vec<Vec<Fr>> -> &[&[&[Fr]]] 변환
        let instances: Vec<Vec<Vec<Fr>>> = vec![instances_vec.clone()];

        // 4) 실제 proof 생성 (여기서 ICICLE 있으면 GPU 탐)
        let mut transcript =
            Blake2bWrite::<Vec<u8>, G1Affine, Challenge255<G1Affine>>::init(Vec::new());

        if let Err(err) = create_proof::<PCS, ProverGWC<'_, E>, Challenge255<G1Affine>, _, _, _>(
            &params,
            &pk,
            &[circuit],
            &instances,
            &mut rng,
            &mut transcript,
        ) {
            panic!("proof generation failed: {err:?}");
        }

        let proof = transcript.finalize();

        // 5) proof 검증
        let verifier_params = params.verifier_params();
        let strategy = SingleStrategy::new(&verifier_params);
        let mut transcript =
            Blake2bRead::<&[u8], G1Affine, Challenge255<G1Affine>>::init(proof.as_slice());

        verify_proof_with_strategy::<PCS, VerifierGWC<E>, Challenge255<G1Affine>, _, _>(
            &verifier_params,
            pk.get_vk(),
            strategy,
            &instances,
            &mut transcript,
        )
        .expect("verification should not fail");
    }
}
