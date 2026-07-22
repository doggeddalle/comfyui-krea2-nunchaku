import gc
import logging
import re
from contextvars import ContextVar
from pathlib import Path

import comfy.ldm.common_dit
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import folder_paths
import torch
import torch.nn.functional as F
from comfy.supported_models import Krea2
from einops import rearrange
from safetensors import safe_open
from torch import nn

try:
    from nunchaku.models.transformers.transformer_krea2 import NunchakuKrea2Transformer2DModel
except ImportError as error:
    NunchakuKrea2Transformer2DModel = None
    NUNCHAKU_IMPORT_ERROR = error
else:
    NUNCHAKU_IMPORT_ERROR = None


_ACTIVE_ADAPTER_SETS = ContextVar("krea2_nunchaku_adapter_sets", default=())


class _LoRA:
    def __init__(self, down, up, alpha, strength, device, dtype):
        self.down = down.to(device=device, dtype=dtype)
        self.up = up.to(device=device, dtype=dtype)
        self.scale = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0)

    def apply(self, x):
        return F.linear(F.linear(x, self.down), self.up) * self.scale


class _LoKr:
    def __init__(self, tensors, alpha, strength, device, dtype):
        self.w1 = self._move(tensors.get("lokr_w1"), device, dtype)
        self.w2 = self._move(tensors.get("lokr_w2"), device, dtype)
        self.w1_a = self._move(tensors.get("lokr_w1_a"), device, dtype)
        self.w1_b = self._move(tensors.get("lokr_w1_b"), device, dtype)
        self.w2_a = self._move(tensors.get("lokr_w2_a"), device, dtype)
        self.w2_b = self._move(tensors.get("lokr_w2_b"), device, dtype)
        if tensors.get("lokr_t2") is not None:
            raise ValueError("Tucker-decomposed LoKr is not supported for Krea 2 linear layers.")

        if self.w1 is None and (self.w1_a is None or self.w1_b is None):
            raise ValueError("LoKr is missing w1 or its factors.")
        if self.w2 is None and (self.w2_a is None or self.w2_b is None):
            raise ValueError("LoKr is missing w2 or its factors.")

        if self.w1 is None:
            rank = self.w1_b.shape[0]
        elif self.w2 is None:
            rank = self.w2_b.shape[0]
        else:
            rank = alpha
        self.scale = strength * (float(alpha) / rank if alpha is not None and rank is not None else 1.0)

    @staticmethod
    def _move(tensor, device, dtype):
        return None if tensor is None else tensor.to(device=device, dtype=dtype)

    def apply(self, x):
        w1 = self.w1 if self.w1 is not None else self.w1_a @ self.w1_b
        groups = w1.shape[1]
        hidden = x.reshape(*x.shape[:-1], groups, -1)
        if self.w2 is not None:
            hidden = F.linear(hidden, self.w2)
        else:
            hidden = F.linear(F.linear(hidden, self.w2_b), self.w2_a)
        hidden = F.linear(hidden.transpose(-1, -2), w1)
        return hidden.transpose(-1, -2).reshape(*hidden.shape[:-2], -1) * self.scale


class _AdapterLinear(nn.Module):
    def __init__(self, base, targets):
        super().__init__()
        self.base = base
        self.targets = targets

    def forward(self, x, *args, **kwargs):
        output = self.base(x, *args, **kwargs)
        adapter_sets = _ACTIVE_ADAPTER_SETS.get()
        if not adapter_sets:
            return output

        patched = None
        for target, output_slice in self.targets.items():
            for adapter_set in adapter_sets:
                for adapter in adapter_set.get(target, ()):
                    if patched is None:
                        patched = output.clone()
                    delta = adapter.apply(x).to(output.dtype)
                    if output_slice is None:
                        patched.add_(delta)
                    else:
                        patched[..., output_slice].add_(delta)
        return output if patched is None else patched


def _install_adapter_layers(transformer):
    targets = set()

    def wrap(parent, name, target_map):
        module = parent[name] if isinstance(parent, (nn.ModuleList, nn.Sequential)) else getattr(parent, name)
        wrapped = _AdapterLinear(module, target_map)
        if isinstance(parent, (nn.ModuleList, nn.Sequential)):
            parent[name] = wrapped
        else:
            setattr(parent, name, wrapped)
        targets.update(target_map)

    for index, block in enumerate(transformer.transformer_blocks):
        prefix = f"blocks.{index}"
        dimensions = [6144, 1536, 1536, 6144]
        names = ["wq", "wk", "wv", "gate"]
        start = 0
        fused = {}
        for name, size in zip(names, dimensions):
            fused[f"{prefix}.attn.{name}"] = slice(start, start + size)
            start += size
        wrap(block.attn, "to_qkv_gate", fused)
        wrap(block.attn.to_out, 0, {f"{prefix}.attn.wo": None})
        wrap(block.ff, "gate", {f"{prefix}.mlp.gate": None})
        wrap(block.ff, "up", {f"{prefix}.mlp.up": None})
        wrap(block.ff, "down", {f"{prefix}.mlp.down": None})

    text_groups = (
        ("layerwise_blocks", transformer.text_fusion.layerwise_blocks),
        ("refiner_blocks", transformer.text_fusion.refiner_blocks),
    )
    for group_name, blocks in text_groups:
        for index, block in enumerate(blocks):
            prefix = f"txtfusion.{group_name}.{index}"
            for source, target in (("to_q", "wq"), ("to_k", "wk"), ("to_v", "wv"), ("to_gate", "gate")):
                wrap(block.attn, source, {f"{prefix}.attn.{target}": None})
            wrap(block.attn.to_out, 0, {f"{prefix}.attn.wo": None})
            wrap(block.ff, "gate", {f"{prefix}.mlp.gate": None})
            wrap(block.ff, "up", {f"{prefix}.mlp.up": None})
            wrap(block.ff, "down", {f"{prefix}.mlp.down": None})

    wrap(transformer, "img_in", {"first": None})
    wrap(transformer.time_embed, "linear_1", {"tmlp.0": None})
    wrap(transformer.time_embed, "linear_2", {"tmlp.2": None})
    wrap(transformer, "time_mod_proj", {"tproj.1": None})
    wrap(transformer.txt_in, "linear_1", {"txtmlp.1": None})
    wrap(transformer.txt_in, "linear_2", {"txtmlp.3": None})
    wrap(transformer.text_fusion, "projector", {"txtfusion.projector": None})
    wrap(transformer.final_layer, "linear", {"last.linear": None})

    transformer._krea2_nunchaku_adapter_targets = targets


def _normalize_target(target):
    if target.startswith("lora_unet_"):
        kohya = target[len("lora_unet_"):]
        basic = {
            "first": "first",
            "tmlp_0": "tmlp.0",
            "tmlp_2": "tmlp.2",
            "tproj_1": "tproj.1",
            "txtmlp_1": "txtmlp.1",
            "txtmlp_3": "txtmlp.3",
            "txtfusion_projector": "txtfusion.projector",
            "last_linear": "last.linear",
        }
        if kohya in basic:
            return basic[kohya]
        match = re.fullmatch(r"blocks_(\d+)_(attn|mlp)_(wq|wk|wv|wo|gate|up|down)", kohya)
        if match:
            return f"blocks.{match.group(1)}.{match.group(2)}.{match.group(3)}"
        match = re.fullmatch(
            r"txtfusion_(layerwise_blocks|refiner_blocks)_(\d+)_(attn|mlp)_(wq|wk|wv|wo|gate|up|down)",
            kohya,
        )
        if match:
            return f"txtfusion.{match.group(1)}.{match.group(2)}.{match.group(3)}.{match.group(4)}"
    for prefix in ("diffusion_model.", "transformer."):
        if target.startswith(prefix):
            target = target[len(prefix):]
    target = target.replace("text_fusion.", "txtfusion.").replace("transformer_blocks.", "blocks.")
    target = re.sub(r"\.attn\.to_out(?:\.0)?$", ".attn.wo", target)
    target = target.replace(".attn.to_q", ".attn.wq").replace(".attn.to_k", ".attn.wk")
    target = target.replace(".attn.to_v", ".attn.wv").replace(".attn.to_gate", ".attn.gate")
    target = target.replace(".ff.", ".mlp.")
    return target


def _load_adapter_set(path, strength, device, dtype, supported_targets, only_targets=None):
    adapters = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        prefixes = set()
        suffixes = (
            ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight",
            ".lokr_w1", ".lokr_w2", ".lokr_w1_a",
            ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b", ".lokr_t2", ".alpha",
        )
        for key in keys:
            for suffix in suffixes:
                if key.endswith(suffix):
                    prefixes.add(key[:-len(suffix)])
                    break

        unsupported = []
        for prefix in sorted(prefixes):
            target = _normalize_target(prefix)
            if target not in supported_targets:
                unsupported.append(prefix)
                continue
            if only_targets is not None and target not in only_targets:
                continue

            alpha_key = f"{prefix}.alpha"
            alpha = handle.get_tensor(alpha_key).item() if alpha_key in keys else None
            a_key = f"{prefix}.lora_A.weight"
            b_key = f"{prefix}.lora_B.weight"
            if a_key in keys and b_key in keys:
                adapter = _LoRA(handle.get_tensor(a_key), handle.get_tensor(b_key), alpha, strength, device, dtype)
            elif f"{prefix}.lora_down.weight" in keys and f"{prefix}.lora_up.weight" in keys:
                adapter = _LoRA(
                    handle.get_tensor(f"{prefix}.lora_down.weight"),
                    handle.get_tensor(f"{prefix}.lora_up.weight"),
                    alpha,
                    strength,
                    device,
                    dtype,
                )
            else:
                lokr_names = ("lokr_w1", "lokr_w2", "lokr_w1_a", "lokr_w1_b", "lokr_w2_a", "lokr_w2_b", "lokr_t2")
                tensors = {
                    name: handle.get_tensor(f"{prefix}.{name}") if f"{prefix}.{name}" in keys else None
                    for name in lokr_names
                }
                if not any(tensor is not None for tensor in tensors.values()):
                    continue
                adapter = _LoKr(tensors, alpha, strength, device, dtype)
            adapters.setdefault(target, []).append(adapter)

    if unsupported:
        logging.warning("Krea 2 Nunchaku LoRA skipped %d unsupported targets", len(unsupported))
    if not adapters:
        raise ValueError(f"No supported Krea 2 LoRA/LoKr weights found in {path.name}.")
    return adapters


class ComfyKrea2NunchakuWrapper(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.model = transformer
        self.dtype = next(transformer.parameters()).dtype
        self.patch_size = 2
        self.channels = 16
        self.txt_layers = 12
        self.txt_dim = 2560

    def forward(self, x, timestep, context, attention_mask=None, ref_latents=None, transformer_options=None, **kwargs):
        if ref_latents:
            raise ValueError("Reference latents are not supported by the Krea 2 Nunchaku runtime.")

        temporal = x.ndim == 5
        if temporal:
            video_batch, channels, frames, video_height, video_width = x.shape
            x = x.reshape(video_batch * frames, channels, video_height, video_width)
            context = comfy.utils.repeat_to_batch_size(context, video_batch * frames)
            if attention_mask is not None:
                attention_mask = comfy.utils.repeat_to_batch_size(attention_mask, video_batch * frames)
        elif x.ndim != 4:
            raise ValueError(f"Krea 2 Nunchaku expects a 4D or 5D latent tensor, got {x.ndim} dimensions.")

        batch, _, height, width = x.shape
        padded = comfy.ldm.common_dit.pad_to_patch_size(x, (self.patch_size, self.patch_size))
        patch_height = padded.shape[-2] // self.patch_size
        patch_width = padded.shape[-1] // self.patch_size
        hidden_states = rearrange(
            padded,
            "b c (h ph) (w pw) -> b (h w) (c ph pw)",
            ph=self.patch_size,
            pw=self.patch_size,
        )

        expected = self.txt_layers * self.txt_dim
        if context.shape[-1] != expected:
            raise ValueError(
                f"Krea 2 Nunchaku expects {expected} conditioning features, got {context.shape[-1]}. "
                "Load the text encoder with CLIPLoader type 'krea2'."
            )
        encoder_hidden_states = context.reshape(batch, context.shape[1], self.txt_layers, self.txt_dim)

        text_positions = torch.zeros((context.shape[1], 3), device=x.device, dtype=torch.float32)
        image_positions = torch.zeros((patch_height, patch_width, 3), device=x.device, dtype=torch.float32)
        image_positions[..., 1] = torch.arange(patch_height, device=x.device, dtype=torch.float32)[:, None]
        image_positions[..., 2] = torch.arange(patch_width, device=x.device, dtype=torch.float32)[None, :]
        position_ids = torch.cat((text_positions, image_positions.reshape(-1, 3)), dim=0)

        mask = attention_mask
        if mask is not None:
            mask = mask.to(device=x.device, dtype=torch.bool)

        adapter_sets = () if transformer_options is None else transformer_options.get("krea2_nunchaku_loras", ())
        token = _ACTIVE_ADAPTER_SETS.set(tuple(adapter_sets))
        try:
            output = self.model(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep.reshape(-1),
                position_ids=position_ids,
                encoder_attention_mask=mask,
            ).sample
        finally:
            _ACTIVE_ADAPTER_SETS.reset(token)
        output = rearrange(
            output,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=patch_height,
            w=patch_width,
            ph=self.patch_size,
            pw=self.patch_size,
            c=self.channels,
        )
        output = output[:, :, :height, :width]
        if temporal:
            output = output.reshape(video_batch, frames, self.channels, height, width).movedim(1, 2)
        return output


class Krea2NunchakuDiTLoader:
    def __init__(self):
        self.model_path = None
        self.transformer = None
        self.patcher = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (folder_paths.get_filename_list("diffusion_models"),),
                "dtype": (["bfloat16", "float16"], {"default": "bfloat16"}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "loaders/nunchaku"
    TITLE = "Krea 2 Nunchaku DiT Loader"

    def load_model(self, model_name, dtype):
        if NunchakuKrea2Transformer2DModel is None:
            raise RuntimeError(
                "Krea 2 Nunchaku runtime is unavailable. Install the matching nunchaku 1.2.1 wheel "
                "and copy the upstream Krea 2 runtime patch into the nunchaku package."
            ) from NUNCHAKU_IMPORT_ERROR
        if not torch.cuda.is_available():
            raise RuntimeError("Krea 2 Nunchaku requires an NVIDIA CUDA GPU.")
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (7, 5):
            raise RuntimeError(f"Krea 2 Nunchaku INT4 requires Turing or newer; found compute capability {major}.{minor}.")

        model_path = Path(folder_paths.get_full_path_or_raise("diffusion_models", model_name))
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        cache_key = (model_path, torch_dtype)
        if self.model_path != cache_key:
            self._unload()
            device = comfy.model_management.get_torch_device()
            self.transformer = NunchakuKrea2Transformer2DModel.from_pretrained(
                model_path,
                device=device,
                torch_dtype=torch_dtype,
            )
            _install_adapter_layers(self.transformer)
            self.model_path = cache_key

            model_config = Krea2({"image_model": "krea2"})
            model_config.set_inference_dtype(torch_dtype, None)
            model_config.custom_operations = None
            model = model_config.get_model({}, device=torch.device("meta"))
            model.diffusion_model = ComfyKrea2NunchakuWrapper(self.transformer)
            self.patcher = comfy.model_patcher.ModelPatcher(model, device, device)
        return (self.patcher,)

    def _unload(self):
        if self.transformer is None:
            return
        transformer = self.transformer
        self.transformer = None
        self.patcher = None
        self.model_path = None
        transformer.to("cpu")
        del transformer
        gc.collect()
        comfy.model_management.cleanup_models_gc()
        comfy.model_management.soft_empty_cache()


class Krea2NunchakuLoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load_lora"
    CATEGORY = "loaders/nunchaku"
    TITLE = "Krea 2 Nunchaku LoRA Loader"

    def load_lora(self, model, lora_name, strength):
        if strength == 0:
            return (model,)
        diffusion_model = model.model.diffusion_model
        if not isinstance(diffusion_model, ComfyKrea2NunchakuWrapper):
            raise TypeError("Krea 2 Nunchaku LoRA Loader requires a model from Krea 2 Nunchaku DiT Loader.")

        targets = getattr(diffusion_model.model, "_krea2_nunchaku_adapter_targets", None)
        if not targets:
            raise RuntimeError("The Krea 2 Nunchaku model was loaded without adapter-capable layers.")
        lora_path = Path(folder_paths.get_full_path_or_raise("loras", lora_name))
        device = next(diffusion_model.model.parameters()).device
        adapters = _load_adapter_set(lora_path, strength, device, diffusion_model.dtype, targets)

        patched = model.clone()
        transformer_options = patched.model_options.setdefault("transformer_options", {})
        adapter_sets = transformer_options.setdefault("krea2_nunchaku_loras", [])
        adapter_sets.append(adapters)
        logging.info("Krea 2 Nunchaku loaded %s on %d targets at strength %.3f", lora_name, len(adapters), strength)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "Krea2NunchakuDiTLoader": Krea2NunchakuDiTLoader,
    "Krea2NunchakuLoraLoader": Krea2NunchakuLoraLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2NunchakuDiTLoader": "Krea 2 Nunchaku DiT Loader",
    "Krea2NunchakuLoraLoader": "Krea 2 Nunchaku LoRA Loader",
}
