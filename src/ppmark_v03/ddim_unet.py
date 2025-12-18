"""
Optional UNet-based DDIM inversion scaffolding.

This module provides a thin wrapper around `diffusers` pipelines to allow
UNet-based inversion when weights are available. If diffusers/torch are not
installed, callers should fall back to the placeholder inversion in sync.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(slots=True)
class DiffusersDDIMConfig:
    model_id: str
    device: str = "cuda"
    torch_dtype: str = "float32"
    num_steps: int = 50
    guidance_scale: float = 0.0
    negative_prompt: str = ""
    scheduler_kwargs: Optional[dict] = None
    prompt: str = ""


class DiffusersDDIMInverter:
    def __init__(self, cfg: DiffusersDDIMConfig):
        try:
            import torch  # type: ignore
            from diffusers import StableDiffusionXLPipeline, DDIMScheduler  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("diffusers and torch are required for DDIM inversion") from exc

        dtype = getattr(torch, cfg.torch_dtype, torch.float16)
        pipe = StableDiffusionXLPipeline.from_pretrained(cfg.model_id, torch_dtype=dtype, variant="fp16")
        scheduler_kwargs = cfg.scheduler_kwargs or {}
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, **scheduler_kwargs)
        pipe.to(cfg.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.cfg = cfg
        self.prompt = cfg.prompt
        self.negative_prompt = cfg.negative_prompt

    def invert(self, image: np.ndarray) -> np.ndarray:
        """
        UNet-guided DDIM forward (encode image → latents → noisy latent at last timestep).
        """
        import torch  # type: ignore

        pipe = self.pipe
        cfg = self.cfg
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        import torch  # type: ignore
        with torch.inference_mode():
            pil = pipe.image_processor.numpy_to_pil(image.astype(np.float32))
            vae_inputs = pipe.image_processor.preprocess(pil).to(device=pipe.device, dtype=pipe.dtype)
            latent_dist = pipe.vae.encode(vae_inputs).latent_dist
            latents = latent_dist.mode()
            latents = latents * pipe.vae.config.scaling_factor

            do_cfg = float(cfg.guidance_scale) > 0.0
            enc_res = pipe.encode_prompt(
                self.prompt or "",
                device=pipe.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=do_cfg,
                negative_prompt=self.negative_prompt if do_cfg else None,
            )
            prompt_embeds = None
            pooled_embeds = None
            negative_prompt_embeds = None
            negative_pooled_embeds = None
            if isinstance(enc_res, tuple):
                if do_cfg and len(enc_res) >= 4:
                    prompt_embeds = enc_res[0]
                    negative_prompt_embeds = enc_res[1]
                    pooled_embeds = enc_res[2]
                    negative_pooled_embeds = enc_res[3]
                    prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
                    pooled_embeds = (
                        torch.cat([negative_pooled_embeds, pooled_embeds], dim=0)
                        if negative_pooled_embeds is not None
                        else pooled_embeds
                    )
                elif len(enc_res) >= 3:
                    prompt_embeds = enc_res[0]
                    pooled_embeds = enc_res[2]
                else:
                    prompt_embeds, pooled_embeds = enc_res
            else:
                prompt_embeds, pooled_embeds = enc_res, None
            b, c, h, w = latents.shape
            proj_dim = getattr(pipe.text_encoder_2.config, "projection_dim", prompt_embeds.shape[-1])
            add_time_ids = pipe._get_add_time_ids(
                (w * 8, h * 8),  # original size
                (0, 0),  # crop coords
                (w * 8, h * 8),  # target size
                dtype=prompt_embeds.dtype,
                text_encoder_projection_dim=proj_dim,
            ).to(pipe.device)
            add_time_ids = add_time_ids.repeat(prompt_embeds.shape[0], 1)

            pipe.scheduler.set_timesteps(cfg.num_steps, device=pipe.device)
            x_t = latents
            pooled_local = pooled_embeds
            for idx, t in enumerate(pipe.scheduler.timesteps):
                proj_dim = getattr(pipe.text_encoder_2.config, "projection_dim", prompt_embeds.shape[-1])
                if pooled_local is None:
                    pooled_local = torch.zeros((prompt_embeds.shape[0], proj_dim), device=pipe.device, dtype=prompt_embeds.dtype)
                cond_kwargs = {"text_embeds": pooled_local, "time_ids": add_time_ids}
                latent_input = torch.cat([x_t] * 2) if do_cfg else x_t
                noise_pred = pipe.unet(
                    latent_input,
                    t,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs=cond_kwargs,
                    return_dict=False,
                )[0]
                if do_cfg:
                    noise_uncond, noise_text = noise_pred.chunk(2)
                    noise_pred = noise_uncond + cfg.guidance_scale * (noise_text - noise_uncond)
                a_bar = float(pipe.scheduler.alphas_cumprod[t])
                sqrt_a = torch.sqrt(torch.tensor(a_bar, device=pipe.device, dtype=pipe.dtype))
                sqrt_one = torch.sqrt(torch.tensor(max(1.0 - a_bar, 0.0), device=pipe.device, dtype=pipe.dtype))
                x_t = sqrt_a * latents + sqrt_one * noise_pred

            x_t = torch.nan_to_num(x_t, nan=0.0, posinf=0.0, neginf=0.0)

        # Return channel 0 to preserve watermark amplitude (avoid averaging across channels).
        return x_t[0, 0].detach().cpu().numpy().astype(np.float32)
