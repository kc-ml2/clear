"""Loading of the Stage-2 (cross-latent decoder) checkpoints.

The fixed Haar wavelet filters used by the DWT / IDWT inside the HFAM are
registered as *constant* buffers and are therefore not part of a trained
``state_dict``. Loading therefore has to tolerate exactly those keys and fail
loudly on anything else.
"""
import os

import torch

# Fixed (non-learned) wavelet filters of the HFAM.
_CONSTANT_KEY_PATTERNS = (
    ".color_attention.dwt.h0_col",
    ".color_attention.dwt.h0_row",
    ".color_attention.dwt.h1_col",
    ".color_attention.dwt.h1_row",
    ".color_attention.idwt.g0_col",
    ".color_attention.idwt.g0_row",
    ".color_attention.idwt.g1_col",
    ".color_attention.idwt.g1_row",
)


def _is_constant_key(key: str) -> bool:
    return any(key.endswith(pattern) for pattern in _CONSTANT_KEY_PATTERNS)


def read_checkpoint(checkpoint_path, map_location="cpu"):
    """Return ``(state_dict, metadata)`` of a Stage-2 checkpoint."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Stage-2 checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    metadata = {k: v for k, v in checkpoint.items() if k not in ("state_dict", "optimizer")}
    metadata.setdefault("refiner_type", "hfam")
    return state_dict, metadata


def load_state_dict(model, state_dict, source="checkpoint"):
    """Load a Stage-2 ``state_dict`` into ``model`` (tolerating the fixed filters)."""
    result = model.load_state_dict(state_dict, strict=False)

    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    missing_learned = [k for k in missing if not _is_constant_key(k)]

    if unexpected:
        raise RuntimeError(
            f"Unexpected keys in {source}: {unexpected[:8]}"
            f"{' ...' if len(unexpected) > 8 else ''}"
        )
    if missing_learned:
        raise RuntimeError(
            f"Missing learned parameters in {source}: {missing_learned[:8]}"
            f"{' ...' if len(missing_learned) > 8 else ''}"
        )
    return model


def load_stage2_checkpoint(model, checkpoint_path, map_location="cpu"):
    """Convenience wrapper: read a checkpoint and load it into ``model``."""
    state_dict, metadata = read_checkpoint(checkpoint_path, map_location=map_location)
    load_state_dict(model, state_dict, source=checkpoint_path)
    return metadata
