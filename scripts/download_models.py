#!/usr/bin/env python3
"""Download the pretrained backbones and (optionally) the CLEAR checkpoints.

Backbones
----------
``stable-diffusion-2``   the VAE / text encoder / scheduler and the initialisation
                          of both Stage-1 U-Net branches.
``marigold-depth-v1-0``  the initialisation of the second Stage-1 branch
                          (``pretrained_path2`` in the config).

CLEAR checkpoints
-----------------
The trained Stage-1 and Stage-2 weights are released on the Hugging Face Hub
(``<HF_REPO_ID>``). Once that repository is public this script pulls them into
``./models/clear``; the exact layout is documented in ``models/README.md``.
"""
import argparse
import os

from huggingface_hub import snapshot_download

BACKBONES = [
    # (repo_id, local folder, extra kwargs)
    ("stabilityai/stable-diffusion-2", "stable-diffusion-2", {"allow_patterns": None}),
    ("prs-eth/marigold-depth-v1-0", "marigold-depth-v1-0", {"max_workers": 1, "allow_patterns": None}),
]

HF_REPO_ID = os.environ.get("CLEAR_HF_REPO_ID", "")


def main():
    parser = argparse.ArgumentParser(description="Download CLEAR backbones and weights.")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./models",
        help="Local directory the backbones are downloaded to.",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Also download the trained CLEAR Stage-1 / Stage-2 checkpoints from the Hugging Face Hub.",
    )
    parser.add_argument(
        "--skip_backbones",
        action="store_true",
        help="Only download the trained CLEAR checkpoints.",
    )
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    if not args.skip_backbones:
        for repo_id, folder, kwargs in BACKBONES:
            save_path = os.path.join(args.save_dir, folder)
            os.makedirs(save_path, exist_ok=True)
            print(f"Downloading {repo_id} -> {save_path}")
            snapshot_download(repo_id=repo_id, local_dir=save_path, **kwargs)

    if args.weights:
        if not HF_REPO_ID:
            raise SystemExit(
                "No Hugging Face repository configured for the CLEAR checkpoints. "
                "Set CLEAR_HF_REPO_ID=<org>/<repo> or edit HF_REPO_ID in "
                "scripts/download_models.py."
            )
        save_path = os.path.join(args.save_dir, "clear")
        os.makedirs(save_path, exist_ok=True)
        print(f"Downloading CLEAR weights {HF_REPO_ID} -> {save_path}")
        snapshot_download(repo_id=HF_REPO_ID, local_dir=save_path, max_workers=4)


if __name__ == "__main__":
    main()
