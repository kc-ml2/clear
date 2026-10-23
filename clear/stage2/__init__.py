"""CLEAR Stage 2: cross-latent decoder refined by the HFAM."""

from clear.stage2.network.clunet import CrossLatentUNet  # noqa: F401

__all__ = ["CrossLatentUNet"]
