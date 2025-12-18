#![cfg(feature = "ecgpu")]

use std::sync::Arc;

use ff::{Field, PrimeField};
use ec_gpu_gen::{rust_gpu_tools::Device, threadpool::Worker};
use group::Curve;
use halo2_prover::ecgpu_runtime::ecgpu_runtime::with_kernels;
use halo2curves::bn256::{Fr, G1Affine};
use halo2curves::CurveAffine;

// Debug helper: print GPU vs CPU MSM for tiny inputs to spot encoding issues.
#[test]
fn gpu_msm_probe_minimal() {
    if Device::all().is_empty() {
        eprintln!("No GPU devices detected; skipping gpu_msm_probe_minimal.");
        return;
    }

    let base = G1Affine::generator();
    let modes = ["raw", "byte_swap", "bitreverse"];

    for mode in modes {
        // Env mutation is marked unsafe on some toolchains; wrap explicitly.
        unsafe { std::env::set_var("ECGPU_MSM_SCALAR_MODE", mode) };
        let worker = Worker::new();

        // CPU references.
        let cpu_p = base;
        let cpu_2p = (base * Fr::from(2u64)).to_affine();

        // Case A: [P] * [2]
        let scalars_a = Arc::new(vec![Fr::from(2u64).to_repr()]);
        let bases_a = Arc::new(vec![base]);
        let gpu_a = with_kernels(|k| k.msm.multiexp(&worker, bases_a.clone(), scalars_a.clone(), 0))
            .expect("GPU MSM A should run")
            .to_affine();

        // Case B: [P, P] * [1, 1]
        let scalars_b = Arc::new(vec![Fr::ONE.to_repr(), Fr::ONE.to_repr()]);
        let bases_b = Arc::new(vec![base, base]);
        let gpu_b = with_kernels(|k| k.msm.multiexp(&worker, bases_b.clone(), scalars_b.clone(), 0))
            .expect("GPU MSM B should run")
            .to_affine();

        // Helper checks.
        let on_curve_a = bool::from(gpu_a.is_on_curve());
        let on_curve_b = bool::from(gpu_b.is_on_curve());
        let eq_cpu_p_a = gpu_a == cpu_p;
        let eq_cpu_p_b = gpu_b == cpu_p;
        let eq_cpu_2p_a = gpu_a == cpu_2p;
        let eq_cpu_2p_b = gpu_b == cpu_2p;
        let eq_a_b = gpu_a == gpu_b;

        eprintln!("mode={mode}");
        eprintln!("  CPU P   : {:?}", cpu_p);
        eprintln!("  CPU 2P  : {:?}", cpu_2p);
        eprintln!(
            "  A: [P]*[2] => {:?} | on_curve={} | eq_cpu_P={} | eq_cpu_2P={}",
            gpu_a, on_curve_a, eq_cpu_p_a, eq_cpu_2p_a
        );
        eprintln!(
            "  B: [P,P]*[1,1] => {:?} | on_curve={} | eq_cpu_P={} | eq_cpu_2P={} | eq_A={}",
            gpu_b, on_curve_b, eq_cpu_p_b, eq_cpu_2p_b, eq_a_b
        );
    }
}
