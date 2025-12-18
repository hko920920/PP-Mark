# SP1 Watermark Embed / Prove / Extract / Verify (Design Snapshot)

## 1) Fixed setup
- Grid/domain: SDXL latent grid, e.g., 1080×1080 (must match `config.image.resolution`).
- Sampling: `sample_rate` ≈ 0.5–2% (default 1% or fixed count `m`).
- Alpha: watermark strength (start at 2.0, tune via experiment).
- RS code: RS(64,32) → codeword 64B → 512 bits.
- Inverse CDF: `tables/invcdf_gaussian.bin` (pin version/hash).
- Binding context: `ctx_hash = hash(model_prompt_hash, model_id, seed, grid_w, grid_h, usecase_tag, user_tag)` (canonical order/encoding).
- SP1 backend: `zk.backend="sp1"`, prover/verifier binary paths configured.

## 2) Proof generation (Prover flow)
1. Inputs: prompt, model_id, seed(32B), grid_w/h, usecase_tag, user_tag, secret(32B), config.
2. Build `ctx_hash`: canonical hash of the fields above.
3. Binding (SP1): `binding = SHA256(ctx_hash || secret)` (domain tag recommended).
4. Payload/codeword: `message = binding[0:32]`; `codeword = RS(64,32)(message)`; `bits = MSB-first(codeword)` (512 bits).
5. Sample indices: `deterministic_sample(key=codeword, count=round(N*sample_rate) or fixed m)`.
6. Noise/embed (spread-spectrum): for every pixel `i`, uniform→LUT→gaussian; `combined = gaussian + alpha*(2*bit-1)` added to latent grid; record sample trace.
7. Merkle: build `sample_root` from fixed-point sample leaves.
8. Proof (SP1): public includes `ctx_hash, model_id, grid_w/h, alpha, sample_rate(or count), lut_id, sample_root`; guest enforces binding/combined relation + Merkle → `receipt.bin`.
9. Artifacts: watermarked render, `public.json`, `receipt.bin` (optionally `codeword`), metadata (e.g., CID pointers).

## 3) Extraction / verification (image + proof assumed)
1. Load proof: read `ctx_hash, model_id, grid_w/h, alpha, count, sample_root, lut_id` from `public.json`; pick VK via model_id/version.
2. Image → latent: align/resize (later add rotation/crop search), DDIM inversion (currently placeholder; target UNet-based).
3. Global demod: reproduce Poseidon(binding,i)→uniform→gaussian; compute `(latent - gaussian)/alpha`, average to 512 bits; RS decode → codeword/message.
4. Sample-root check (recommended): regenerate samples from codeword, extract sample values from the aligned image, rebuild Merkle root, check `root' == sample_root` to tie image content to the provided proof.
5. ZK verify: run `Verify(VK, public.json, receipt.bin)`. PASS if global recovery, sample-root match, and receipt verify.

## 4) Outstanding work
- Integrate real UNet-based DDIM inversion.
- Add sample-root recompute/compare in the extraction path and expose via CLI flags.
- Add geometric/compression robustness harness (rotation/crop/resize/compression/noise, etc.).
- Freeze binding/ctx_hash encoding spec to match the SP1 guest.
