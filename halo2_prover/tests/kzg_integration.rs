#![cfg(feature = "icicle")]
use halo2_poseidon::poseidon::{
    Hash as PoseidonHash, Pow5Chip, Pow5Config,
    primitives::{ConstantLength, Hash as PoseidonHashNative},
};
use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Error, Instance, create_proof, keygen_pk,
        keygen_vk, verify_proof,
    },
    poly::commitment::{Params as ParamsTrait, ParamsProver},
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::{ProverGWC, VerifierGWC},
        strategy::SingleStrategy,
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer, TranscriptWriterBuffer,
    },
};
use halo2_prover::bn254_poseidon::Bn254Spec;
use rand::rngs::OsRng;

type E = Bn256;
type Curve = G1Affine;
type PCS = KZGCommitmentScheme<E>;
type Prover<'a> = ProverGWC<'a, E>;
type Verifier<'a> = VerifierGWC<'a, E>;

#[derive(Clone, Debug)]
struct PoseidonConfig {
    poseidon: Pow5Config<Fr, 3, 2>,
    state: [Column<Advice>; 3],
    instance: Column<Instance>,
}

#[derive(Clone, Default)]
struct PoseidonCircuit {
    a: Value<Fr>,
    b: Value<Fr>,
}

impl Circuit<Fr> for PoseidonCircuit {
    type Config = PoseidonConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::default()
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        let state: [Column<Advice>; 3] = (0..3)
            .map(|_| meta.advice_column())
            .collect::<Vec<_>>()
            .try_into()
            .expect("state cols");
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

        let instance = meta.instance_column();
        meta.enable_equality(instance);
        for col in state.iter() {
            meta.enable_equality(*col);
        }

        PoseidonConfig {
            poseidon,
            state,
            instance,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), Error> {
        let chip = Pow5Chip::construct(config.poseidon.clone());
        let message = layouter.assign_region(
            || "load inputs",
            |mut region| {
                let a_cell = region.assign_advice(|| "a", config.state[0], 0, || self.a)?;
                let b_cell = region.assign_advice(|| "b", config.state[1], 0, || self.b)?;
                Ok([a_cell, b_cell])
            },
        )?;

        let hasher = PoseidonHash::<_, _, Bn254Spec, ConstantLength<2>, 3, 2>::init(
            chip,
            layouter.namespace(|| "poseidon init"),
        )?;
        let output = hasher.hash(layouter.namespace(|| "poseidon hash"), message)?;
        layouter.constrain_instance(output.cell(), config.instance, 0)?;
        Ok(())
    }
}

#[test]
fn kzg_poseidon_round_trip() {
    // Simple two-input Poseidon hash circuit; large k to exercise KZG path.
    let a = Fr::from(123u64);
    let b = Fr::from(456u64);
    let expected =
        PoseidonHashNative::<Fr, Bn254Spec, ConstantLength<2>, 3, 2>::init().hash([a, b]);

    let circuit = PoseidonCircuit {
        a: Value::known(a),
        b: Value::known(b),
    };

    let k = 18;
    let params: ParamsKZG<E> = ParamsKZG::setup(k, OsRng);
    let vk = keygen_vk(&params, &circuit).expect("vk");
    let pk = keygen_pk(&params, vk.clone(), &circuit).expect("pk");

    let instances = vec![vec![expected]];
    let inst_refs: Vec<&[Fr]> = instances.iter().map(|v| v.as_slice()).collect();
    let halo2_instances: &[&[&[Fr]]] = &[inst_refs.as_slice()];

    // Quick sanity check
    let mock = MockProver::run(k, &circuit, instances.clone()).expect("mock");
    mock.verify().expect("mock verify");

    let mut transcript = Blake2bWrite::<Vec<u8>, Curve, Challenge255<Curve>>::init(Vec::new());
    create_proof::<PCS, Prover<'_>, Challenge255<Curve>, _, _, _>(
        &params,
        &pk,
        &[circuit.clone()],
        halo2_instances,
        OsRng,
        &mut transcript,
    )
    .expect("prove");
    let proof = transcript.finalize();

    let strategy = SingleStrategy::new(&params);
    let mut transcript = Blake2bRead::<&[u8], Curve, Challenge255<Curve>>::init(proof.as_slice());
    verify_proof::<PCS, Verifier<'_>, Challenge255<Curve>, _, _>(
        params.verifier_params(),
        &vk,
        strategy,
        halo2_instances,
        &mut transcript,
        params.n(),
    )
    .expect("verify");
}
