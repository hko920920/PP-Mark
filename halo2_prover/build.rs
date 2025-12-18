fn main() {
    if std::env::var_os("CARGO_FEATURE_ECGPU").is_none() {
        return;
    }

    use ec_gpu_gen::SourceBuilder;
    use halo2curves::bn256::{Fq, Fr, G1Affine};

    let sources = SourceBuilder::new()
        .add_fft::<Fr>()
        .add_multiexp::<G1Affine, Fq>();
    ec_gpu_gen::generate(&sources);
}
