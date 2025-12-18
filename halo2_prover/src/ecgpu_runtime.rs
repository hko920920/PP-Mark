#[cfg(feature = "ecgpu")]
pub mod ecgpu_runtime {
    use std::cell::RefCell;

    use ec_gpu_gen::{
        fft::FftKernel,
        multiexp::MultiexpKernel,
        multiexp_cpu::{multiexp_cpu, FullDensity},
        rust_gpu_tools::Device,
        EcError,
    };
    use ff::PrimeField;
    type EcResult<T> = Result<T, EcError>;
    use halo2curves::bn256::{Fr, G1Affine};
    use halo2curves::serde::SerdeObject;

    pub struct Kernels {
        pub fft: FftKernel<'static, Fr>,
        pub msm: MsmDriver,
    }

    pub struct MsmDriver {
        gpu: MultiexpKernel<'static, G1Affine>,
    }

    impl MsmDriver {
        fn new(gpu: MultiexpKernel<'static, G1Affine>) -> Self {
            Self { gpu }
        }

        // Reverse bit order (LSB <-> MSB) to match GPU big-endian bit extraction.
        fn bitreverse_scalar_repr(repr: &<Fr as ff::PrimeField>::Repr) -> <Fr as ff::PrimeField>::Repr {
            let bytes = repr.as_ref();
            let mut out_bytes = [0u8; 32];
            for i in 0..256 {
                let bit = (bytes[i / 8] >> (i % 8)) & 1;
                let ri = 255 - i;
                out_bytes[ri / 8] |= bit << (ri % 8);
            }
            let mut out = *repr;
            out.as_mut().copy_from_slice(&out_bytes);
            out
        }

        fn byteswap_scalar_repr(repr: &<Fr as ff::PrimeField>::Repr) -> <Fr as ff::PrimeField>::Repr {
            let mut out = *repr;
            let bytes = repr.as_ref();
            let mut out_bytes = [0u8; 32];
            for i in 0..32 {
                out_bytes[i] = bytes[31 - i];
            }
            out.as_mut().copy_from_slice(&out_bytes);
            out
        }

        // Use the internal (Montgomery) representation of the scalar as the bit source.
        fn mont_scalar_repr(repr: &<Fr as ff::PrimeField>::Repr) -> <Fr as ff::PrimeField>::Repr {
            let scalar = Fr::from_repr(*repr).expect("scalar repr should be canonical");
            let bytes = scalar.to_raw_bytes();
            let mut out = *repr;
            out.as_mut().copy_from_slice(&bytes);
            out
        }

        fn cpu_multiexp(
            worker: &ec_gpu_gen::threadpool::Worker,
            bases: std::sync::Arc<Vec<G1Affine>>,
            scalars: std::sync::Arc<Vec<<Fr as ff::PrimeField>::Repr>>,
            start: usize,
        ) -> EcResult<<G1Affine as group::prime::PrimeCurveAffine>::Curve> {
            multiexp_cpu(worker, (bases, start), &FullDensity, scalars)
                .wait()
                .map_err(|e| e)
        }

        pub fn multiexp(
            &mut self,
            worker: &ec_gpu_gen::threadpool::Worker,
            bases: std::sync::Arc<Vec<G1Affine>>,
            scalars: std::sync::Arc<Vec<<Fr as ff::PrimeField>::Repr>>,
            start: usize,
        ) -> EcResult<<G1Affine as group::prime::PrimeCurveAffine>::Curve> {
            let trust_gpu = std::env::var("ECGPU_TRUST_GPU_MSM").is_ok();
            let scalar_mode = std::env::var("ECGPU_MSM_SCALAR_MODE").unwrap_or_else(|_| "raw".to_string());
            let scalars_prepared: Vec<_> = match scalar_mode.as_str() {
                "mont" => scalars.iter().map(Self::mont_scalar_repr).collect(),
                "raw" => scalars.iter().copied().collect(),
                "byte_swap" => scalars.iter().map(Self::byteswap_scalar_repr).collect(),
                // Default: bitreverse for big-endian GPU bit extraction.
                _ => scalars.iter().map(Self::bitreverse_scalar_repr).collect(),
            };
            let scalars_prepared = std::sync::Arc::new(scalars_prepared);
            let gpu_res = match self
                .gpu
                // ec-gpu kernels read bits MSB-first; adjust scalar representation if needed.
                .multiexp(worker, bases.clone(), scalars_prepared.clone(), start)
            {
                Ok(res) => res,
                Err(err) => {
                    if trust_gpu {
                        return Err(err);
                    }
                    eprintln!("ecgpu msm gpu error ({err}); falling back to CPU");
                    return Self::cpu_multiexp(worker, bases, scalars, start);
                }
            };
            if trust_gpu {
                return Ok(gpu_res);
            }
            let cpu_res = Self::cpu_multiexp(worker, bases, scalars, start)?;
            if gpu_res != cpu_res {
                eprintln!("ecgpu msm mismatch; returning CPU result");
                return Ok(cpu_res);
            }
            Ok(gpu_res)
        }
    }

    thread_local! {
        static KERNELS: RefCell<Option<Kernels>> = RefCell::new(None);
    }

    fn init_kernels() -> EcResult<Kernels> {
        let mut devices = Device::all();
        if devices.is_empty() {
            return Err(EcError::Simple("No GPU devices found!"));
        }
        // Restrict to a single device for determinism; multi-GPU splits are flaky on some hosts.
        devices.truncate(1);

        let programs_fft = devices
            .iter()
            .map(|device| ec_gpu_gen::program!(device))
            .collect::<EcResult<Vec<_>>>()?;
        let programs_msm = devices
            .iter()
            .map(|device| ec_gpu_gen::program!(device))
            .collect::<EcResult<Vec<_>>>()?;
        // `Device::all()` yields references already; clone to avoid &&Device.
        let device_refs: Vec<&Device> = devices.clone();

        let fft = FftKernel::<Fr>::create(programs_fft)?;
        let msm = MsmDriver::new(MultiexpKernel::<G1Affine>::create(
            programs_msm,
            &device_refs,
        )?);

        Ok(Kernels { fft, msm })
    }

    pub fn with_kernels<R>(f: impl FnOnce(&mut Kernels) -> EcResult<R>) -> EcResult<R> {
        KERNELS.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_none() {
                *slot = Some(init_kernels()?);
            }
            // Safe: slot is populated above.
            f(slot.as_mut().expect("kernel cache initialized"))
        })
    }
}
