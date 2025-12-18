use std::convert::TryInto;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use ff::PrimeField;
use halo2_backend::plonk::verifier::verify_proof_with_strategy;
use halo2_backend::poly::kzg::strategy::SingleStrategy;
use halo2_frontend::plonk::Error as ErrorFront;
use halo2_poseidon::poseidon::{
    Hash as PoseidonHash, Pow5Chip, Pow5Config,
    primitives::{ConstantLength, Hash as PoseidonHashNative},
};
use halo2_proofs::plonk::Advice;
use halo2_proofs::{
    SerdeFormat,
    circuit::{Layouter, SimpleFloorPlanner, Value},
    dev::MockProver,
    halo2curves::bn256::{Bn256, Fr, G1Affine},
    plonk::{Circuit, Column, ConstraintSystem, Instance, create_proof, keygen_pk, keygen_vk},
    poly::kzg::{
        commitment::{KZGCommitmentScheme, ParamsKZG},
        multiopen::{ProverGWC, VerifierGWC},
    },
    transcript::{
        Blake2bRead, Blake2bWrite, Challenge255, TranscriptReadBuffer, TranscriptWriterBuffer,
    },
};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};

use halo2_prover::bn254_poseidon::Bn254Spec;

type E = Bn256;
type Curve = G1Affine;
type PCS = KZGCommitmentScheme<E>;
type Params = ParamsKZG<E>;
type Prover<'a> = ProverGWC<'a, E>;
type Verifier = VerifierGWC<E>;
type Strategy = SingleStrategy<E>;

#[derive(Clone, Debug)]
struct WatermarkConfig {
    poseidon: Pow5Config<Fr, 3, 2>,
    state_columns: [Column<Advice>; 3],
    public_commitment: Column<Instance>,
}

#[derive(Clone, Default)]
struct WatermarkCircuit {
    secret: Value<Fr>,
    anchor: Value<Fr>,
}

impl Circuit<Fr> for WatermarkCircuit {
    type Config = WatermarkConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            secret: Value::unknown(),
            anchor: Value::unknown(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> Self::Config {
        let state: [Column<Advice>; 3] = (0..3)
            .map(|_| meta.advice_column())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let partial_sbox = meta.advice_column();
        let rc_a: [Column<_>; 3] = (0..3)
            .map(|_| meta.fixed_column())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let rc_b: [Column<_>; 3] = (0..3)
            .map(|_| meta.fixed_column())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        meta.enable_constant(rc_b[0]);

        let poseidon = Pow5Chip::configure::<Bn254Spec>(meta, state, partial_sbox, rc_a, rc_b);

        let instance = meta.instance_column();
        meta.enable_equality(instance);
        for column in state.iter() {
            meta.enable_equality(*column);
        }

        WatermarkConfig {
            poseidon,
            state_columns: state,
            public_commitment: instance,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), ErrorFront> {
        let chip = Pow5Chip::construct(config.poseidon.clone());
        let message = layouter.assign_region(
            || "load inputs",
            |mut region| {
                let secret_cell = region.assign_advice(
                    || "secret",
                    config.state_columns[0],
                    0,
                    || self.secret,
                )?;
                let anchor_cell = region.assign_advice(
                    || "anchor",
                    config.state_columns[1],
                    0,
                    || self.anchor,
                )?;
                Ok([secret_cell, anchor_cell])
            },
        )?;

        let hasher = PoseidonHash::<_, _, Bn254Spec, ConstantLength<2>, 3, 2>::init(
            chip,
            layouter.namespace(|| "init hasher"),
        )?;
        let output = hasher.hash(layouter.namespace(|| "hash message"), message)?;

        layouter.constrain_instance(output.cell(), config.public_commitment, 0)?;
        Ok(())
    }
}

#[derive(Clone)]
struct CliOptions {
    secret: u64,
    anchor: u64,
    prove: bool,
    k: u32,
    verify_dir: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct PublicInputsFile {
    inputs: Vec<String>,
}

fn fp_to_hex(value: Fr) -> String {
    format!("0x{}", hex::encode(value.to_repr().as_ref()))
}

fn fp_from_hex(s: &str) -> Result<Fr, Box<dyn std::error::Error>> {
    let trimmed = s.trim();
    let hex_str = trimmed.strip_prefix("0x").unwrap_or(trimmed);
    let bytes = hex::decode(hex_str)?;
    let mut repr = <Fr as PrimeField>::Repr::default();
    let repr_bytes = repr.as_mut();
    if bytes.len() != repr_bytes.len() {
        return Err(format!("invalid field element length: {}", bytes.len()).into());
    }
    repr_bytes.copy_from_slice(&bytes);
    Fr::from_repr(repr)
        .into_option()
        .ok_or_else(|| "invalid field element representation".into())
}

fn parse_cli() -> CliOptions {
    let mut opts = CliOptions {
        secret: 12345,
        anchor: 6789,
        prove: false,
        k: 9,
        verify_dir: None,
    };
    let mut args = env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--secret" => {
                opts.secret = args
                    .next()
                    .expect("--secret requires a value")
                    .parse()
                    .expect("invalid secret");
            }
            "--anchor" => {
                opts.anchor = args
                    .next()
                    .expect("--anchor requires a value")
                    .parse()
                    .expect("invalid anchor");
            }
            "--prove" => opts.prove = true,
            "--k" => {
                opts.k = args
                    .next()
                    .expect("--k requires a value")
                    .parse()
                    .expect("invalid k");
            }
            "--verify" => {
                let dir = args.next().expect("--verify requires a directory path");
                opts.verify_dir = Some(PathBuf::from(dir));
            }
            _ => {}
        }
    }
    opts
}

fn prove_and_persist(
    circuit: WatermarkCircuit,
    public: Fr,
    opts: CliOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let params: Params = Params::setup(opts.k, OsRng);
    let vk = keygen_vk(&params, &circuit)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;
    let pk = keygen_pk(&params, vk.clone(), &circuit)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;

    let instances: Vec<Vec<Vec<Fr>>> = vec![vec![vec![public]]];

    let mut transcript = Blake2bWrite::<Vec<u8>, Curve, Challenge255<Curve>>::init(Vec::new());
    create_proof::<PCS, Prover<'_>, Challenge255<Curve>, _, _, _>(
        &params,
        &pk,
        &[circuit.clone()],
        &instances,
        OsRng,
        &mut transcript,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;
    let proof = transcript.finalize();

    let verifier_params = params.verifier_params();
    let strategy = Strategy::new(&verifier_params);
    let mut transcript = Blake2bRead::<_, Curve, Challenge255<Curve>>::init(&proof[..]);
    verify_proof_with_strategy::<PCS, Verifier, Challenge255<Curve>, _, _>(
        &verifier_params,
        pk.get_vk(),
        strategy,
        &instances,
        &mut transcript,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;

    let out_dir = PathBuf::from("outputs");
    fs::create_dir_all(&out_dir)?;

    let mut params_writer = BufWriter::new(File::create(out_dir.join("params.bin"))?);
    params.write_custom(&mut params_writer, SerdeFormat::Processed)?;

    let mut proof_file = File::create(out_dir.join("proof.bin"))?;
    proof_file.write_all(&proof)?;

    let public_json = PublicInputsFile {
        inputs: vec![fp_to_hex(public)],
    };
    serde_json::to_writer_pretty(
        File::create(out_dir.join("public_inputs.json"))?,
        &public_json,
    )?;

    println!(
        "Proof artifacts written to {} (params.bin, proof.bin, public_inputs.json)",
        out_dir.display()
    );
    Ok(())
}

fn verify_from_dir(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut params_reader = BufReader::new(File::open(dir.join("params.bin"))?);
    let params: Params = Params::read_custom(&mut params_reader, SerdeFormat::Processed)?;

    let vk = keygen_vk(&params, &WatermarkCircuit::default())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;

    let mut proof_bytes = vec![];
    File::open(dir.join("proof.bin"))?.read_to_end(&mut proof_bytes)?;

    let public_file: PublicInputsFile =
        serde_json::from_reader(File::open(dir.join("public_inputs.json"))?)?;
    let public_inputs: Vec<Fr> = public_file
        .inputs
        .iter()
        .map(|hex| fp_from_hex(hex))
        .collect::<Result<_, _>>()?;

    let instances: Vec<Vec<Vec<Fr>>> = vec![vec![public_inputs]];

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
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("{e}")))?;
    println!("Verification succeeded for {}", dir.display());
    Ok(())
}

fn main() {
    let opts = parse_cli();

    if let Some(dir) = opts.verify_dir.as_ref() {
        verify_from_dir(dir).expect("verification from files failed");
        return;
    }

    let secret = Fr::from(opts.secret);
    let anchor = Fr::from(opts.anchor);

    let public =
        PoseidonHashNative::<Fr, Bn254Spec, ConstantLength<2>, 3, 2>::init().hash([secret, anchor]);

    let circuit = WatermarkCircuit {
        secret: Value::known(secret),
        anchor: Value::known(anchor),
    };

    let public_inputs = vec![public];
    let mock_prover = MockProver::run(opts.k, &circuit, vec![public_inputs]).expect("prover run");
    assert_eq!(mock_prover.verify(), Ok(()));
    println!("Poseidon(secret || anchor) = {:?}", public);

    if opts.prove {
        prove_and_persist(circuit, public, opts).expect("proof generation failed");
    }
}
