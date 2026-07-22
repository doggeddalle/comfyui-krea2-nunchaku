# ComfyUI node

This checkout also contains a native ComfyUI `MODEL` loader for the SVDQuant INT4 checkpoint.

Use **Krea 2 Nunchaku DiT Loader** in place of **Load Diffusion Model**, then connect it to the
normal native Krea 2 conditioning, sampler, and VAE workflow. Use the native Krea 2 text encoder
type and CFG 1.0; Krea 2 Turbo is CFG-distilled.

The runtime currently supports image generation only. Reference latents are rejected.
It does not download models: the loader only lists files already in `models/diffusion_models`.

## LoRA and LoKr

Connect **Krea 2 Nunchaku LoRA Loader** between the DiT loader and sampler. It supports regular
Krea 2 LoRA (`lora_A`/`lora_B`) and linear LoKr weights (`lokr_w1`/`lokr_w2` or their matrix
factors). Chain the node to apply multiple adapters. External adapters run as low-rank bypasses,
so the checkpoint's rank-32 SVDQuant correction remains intact.
