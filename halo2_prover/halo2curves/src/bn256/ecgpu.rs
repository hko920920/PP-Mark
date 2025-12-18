#![cfg(feature = "ecgpu")]

use super::{Fq, Fr, G1Affine};
use ec_gpu::{GpuField, GpuName};

impl GpuName for Fr {
    fn name() -> String {
        ec_gpu::name!()
    }
}

impl GpuField for Fr {
    fn one() -> Vec<u32> {
        // Montgomery representation of 1 (R mod r) in little-endian u32 limbs.
        vec![
            1_342_177_275,
            2_895_524_892,
            2_673_921_321,
            922_515_093,
            2_021_213_742,
            1_718_526_831,
            2_584_207_151,
            235_567_041,
        ]
    }

    fn modulus() -> Vec<u32> {
        // r (BN254 scalar field) in 32-bit limbs, little-endian, non-Montgomery
        vec![
            4026531841, 1138881939, 2042196113, 674490440, 2172737629, 3092268470, 3778125865,
            811880050,
        ]
    }

    fn r2() -> Vec<u32> {
        // R^2 mod r, where R = 2^256, returned as 32-bit limbs (LE, non-Montgomery)
        vec![
            2921426343, 465102405, 3814480355, 1409170097, 1404797061, 2353627965, 2135835813,
            35049649,
        ]
    }
}

impl GpuName for Fq {
    fn name() -> String {
        ec_gpu::name!()
    }
}

impl GpuField for Fq {
    fn one() -> Vec<u32> {
        // Montgomery representation of 1 (R mod p) in little-endian u32 limbs.
        vec![
            3_314_486_685,
            3_546_104_717,
            4_123_462_461,
            175_696_680,
            2_021_213_740,
            1_718_526_831,
            2_584_207_151,
            235_567_041,
        ]
    }

    fn modulus() -> Vec<u32> {
        // p (BN254 base field) in 32-bit limbs, little-endian, non-Montgomery
        vec![
            3632069959, 1008765974, 1752287885, 2541841041, 2172737629, 3092268470, 3778125865,
            811880050,
        ]
    }

    fn r2() -> Vec<u32> {
        // R^2 mod p, where R = 2^256, returned as 32-bit limbs (LE, non-Montgomery)
        vec![
            1401617033, 4079811675, 3561292283, 3051821329, 172064758, 1202396927, 3401069855,
            114859889,
        ]
    }
}

impl GpuName for G1Affine {
    fn name() -> String {
        ec_gpu::name!()
    }
}
