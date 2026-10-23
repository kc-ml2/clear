"""CLEAR — Color-Texture LatEnt Alignment for Single Image Reflection Removal.

Reference implementation for the WACV 2027 paper
"CLEAR: Color-Texture Latent Alignment for Single Image Reflection Removal".

The package is organised in two stages:

* **Stage 1** (:mod:`clear.trainers.stage1`, :mod:`clear.models`) — a
  physics-guided dual-branch latent separator that predicts transmission,
  reflection and residue latents in a single deterministic forward pass.
* **Stage 2** (:mod:`clear.stage2`) — a cross-latent decoder augmented at every
  scale by the Hybrid Feature Alignment Module (HFAM).
"""

from clear.diffusers_utils import load_stage1  # noqa: F401
from clear.pipeline import ClearPipeline, SlurppPipeline  # noqa: F401

__all__ = ["load_stage1", "ClearPipeline", "SlurppPipeline"]

__version__ = "1.0.0"
