#![cfg(feature = "ecgpu")]

use std::sync::Arc;

use ec_gpu_gen::{
    multiexp_cpu::{multiexp_cpu, FullDensity},
    rust_gpu_tools::Device,
    threadpool::Worker,
};
use ff::{Field, PrimeField};
use group::{Curve, Group};
use halo2_prover::ecgpu_runtime::ecgpu_runtime::with_kernels;
use halo2curves::bn256::{Fr, G1, G1Affine};

fn nth_root(log_n: u32) -> Fr {
    assert!(log_n <= Fr::S);
    let shift = Fr::S - log_n;
    Fr::ROOT_OF_UNITY.pow_vartime([1u64 << shift])
}

fn cpu_dft(values: &[Fr], omega: Fr) -> Vec<Fr> {
    let n = values.len();
    let mut out = vec![Fr::ZERO; n];
    for k in 0..n {
        let mut acc = Fr::ZERO;
        for (j, v) in values.iter().enumerate() {
            let exp = (k * j) as u64;
            let factor = if exp == 0 {
                Fr::ONE
            } else {
                omega.pow_vartime([exp])
            };
            acc += *v * factor;
        }
        out[k] = acc;
    }
    out
}

#[test]
fn ecgpu_fft_and_msm_smoke() {
    if Device::all().is_empty() {
        eprintln!("No GPU devices detected; skipping ecgpu smoke test.");
        return;
    }

    let log_n: u32 = 3; // 8-point FFT to keep the smoke test light.
    let n = 1usize << log_n;
    let omega = nth_root(log_n);
    let mut input: Vec<Fr> = (0..n).map(|i| Fr::from((i + 1) as u64)).collect();
    let expected_fft = cpu_dft(&input, omega);

    with_kernels(|kernels| {
        kernels
            .fft
            .radix_fft(&mut input, &omega, log_n)
            .expect("GPU FFT should succeed");
        assert_eq!(input, expected_fft, "GPU FFT output should match CPU DFT");

        let base = G1Affine::generator();
        let bases: Vec<G1Affine> = std::iter::repeat(base).take(n).collect();
        let scalars: Vec<Fr> = (0..n).map(|i| Fr::from((i + 1) as u64)).collect();
        let scalars_repr: Vec<_> = scalars.iter().map(|s| s.to_repr()).collect();

        let mut expected = G1::identity();
        for (scalar, base) in scalars.iter().zip(bases.iter()) {
            expected += *base * scalar;
        }

        let worker = Worker::new();
        const FULL: FullDensity = FullDensity;
        let cpu_msm = multiexp_cpu(
            &worker,
            (Arc::new(bases.clone()), 0),
            &FULL,
            Arc::new(scalars_repr.clone()),
        )
        .wait()
        .expect("CPU ecgpu multiexp should succeed");
        assert_eq!(
            cpu_msm.to_affine(),
            expected.to_affine(),
            "CPU ecgpu multiexp should match naive MSM (affine)"
        );

        let result_gpu = kernels
            .msm
            .multiexp(
                &worker,
                Arc::new(bases.clone()),
                Arc::new(scalars_repr.clone()),
                0,
            )
            .expect("GPU MSM should succeed");

        // Optionally enforce GPU parity without CPU fallback when requested.
        if std::env::var("ECGPU_ENFORCE_GPU_MSM").is_ok() {
            let prev = std::env::var("ECGPU_TRUST_GPU_MSM").ok();
            // Env mutation APIs are unsafe on recent Rust; wrap explicitly.
            unsafe { std::env::set_var("ECGPU_TRUST_GPU_MSM", "1") };
            let gpu_raw = kernels
                .msm
                .multiexp(
                    &worker,
                    Arc::new(bases.clone()),
                    Arc::new(scalars_repr.clone()),
                    0,
                )
                .expect("GPU MSM should succeed in strict mode");
            if let Some(old) = prev {
                unsafe { std::env::set_var("ECGPU_TRUST_GPU_MSM", old) };
            } else {
                unsafe { std::env::remove_var("ECGPU_TRUST_GPU_MSM") };
            }
            assert_eq!(
                gpu_raw.to_affine(),
                expected.to_affine(),
                "GPU MSM should match CPU MSM (strict mode, affine)"
            );
        }

        assert_eq!(
            result_gpu.to_affine(),
            expected.to_affine(),
            "GPU MSM should match CPU MSM (affine)"
        );
        Ok(())
    })
    .expect("ecgpu kernels should initialize");
}
