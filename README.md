# ComfyUI Krea 2 Nunchaku

A native ComfyUI integration for running **Krea 2 Turbo** with Nunchaku's SVDQuant INT4 runtime.
It loads a Krea 2 Nunchaku checkpoint as ComfyUI's standard `MODEL` type, so it can be used with
the native Krea 2 text encoder, conditioning, sampler, latent, and VAE nodes.

The extension also provides runtime LoRA and LoKr support designed specifically for the fused,
quantized Krea 2 transformer. External adapters are evaluated as low-rank bypasses, preserving the
checkpoint's built-in rank-32 quantization correction.

## Nodes

### Krea 2 Nunchaku DiT Loader

Loads a Nunchaku-format Krea 2 transformer from ComfyUI's `models/diffusion_models` directory and
returns a standard `MODEL` output.

Inputs:

- `model_name`: Nunchaku Krea 2 `.safetensors` checkpoint.
- `dtype`: `bfloat16` or `float16`; `bfloat16` is recommended for an RTX 3090.

### Krea 2 Nunchaku LoRA Loader

Applies a Krea 2 LoRA or LoKr to a model produced by the DiT loader. Multiple loader nodes can be
chained to combine adapters, and strengths may be positive, zero, or negative.

Supported formats include:

- Diffusers/AI Toolkit: `lora_A.weight` and `lora_B.weight`.
- OneTrainer/Diffusers: `lora_down.weight` and `lora_up.weight`.
- Kohya-style `lora_unet_*` names.
- Linear LoKr with direct `lokr_w1`/`lokr_w2` tensors.
- Linear LoKr with factorized W1/W2 tensors.
- Per-layer `alpha` scaling.

The adapter mapping covers all 28 image-transformer blocks, four text-fusion blocks, and the eight
lightweight input, timestep, text-projector, and output projections used by full Krea 2 LoRAs.

## Basic workflow

```text
Krea 2 Nunchaku DiT Loader
            |
            v
Krea 2 Nunchaku LoRA Loader  (optional; chain for multiple adapters)
            |
            v
         KSampler
```

Use the rest of ComfyUI's native Krea 2 workflow:

1. Load the text encoder with the native `krea2` type.
2. Encode the prompt normally.
3. Use CFG `1.0`; Krea 2 Turbo is CFG-distilled.
4. Start with approximately eight sampling steps.
5. Decode with the appropriate Krea 2/Qwen Image VAE.

## Installation

Copy this directory into:

```text
ComfyUI/custom_nodes/ComfyUI-Krea2-Nunchaku
```

The node requires:

- An NVIDIA Turing-generation GPU or newer.
- A Nunchaku wheel matching the environment's Python, PyTorch, and CUDA versions.
- The Krea 2 runtime modules from
  [`sztlink/krea2-nunchaku`](https://github.com/sztlink/krea2-nunchaku) installed into the Nunchaku
  Python package until that runtime is available upstream.
- A compatible Nunchaku Krea 2 checkpoint in `ComfyUI/models/diffusion_models`.

Restart ComfyUI after installing or updating the extension.

## Tested configuration

- Windows 11
- NVIDIA RTX 3090, compute capability 8.6
- Python 3.12
- PyTorch 2.10 with CUDA 13.0
- Nunchaku 1.2.1
- `svdq-int4_r32-krea-2-turbo.safetensors`

Adapter parsing and dense-reference math have been validated with regular LoRA, OneTrainer LoRA,
Kohya-style LoRA, and LoKr checkpoints.

## Limitations

- Reference-image latents are not supported by the current Krea 2 Nunchaku runtime.
- Tucker-decomposed LoKr (`lokr_t2`) is not supported.
- Adapter tensors are kept on the transformer's device. Large or high-rank adapters can add
  substantial VRAM use; a 1.5-2 GB adapter file can require a comparable amount of GPU memory.
- The loader does not download checkpoints or adapters.

## Acknowledgements

- [Krea](https://www.krea.ai/) for Krea 2.
- [Nunchaku](https://github.com/nunchaku-ai/nunchaku) for the SVDQuant runtime.
- [`sztlink/krea2-nunchaku`](https://github.com/sztlink/krea2-nunchaku) for the Krea 2 runtime port.
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) for the node and model APIs.

Krea 2 model weights remain subject to their applicable model license. This extension does not
redistribute model weights.
