#!/usr/bin/env python3
"""Evaluate CLEAR predictions against the ground truth.

Computes the three metrics reported in the paper — PSNR, SSIM and LPIPS — for
every image of a prediction folder, and prints their average.

    python evaluate.py --pred_dir outputs/inference/Nature --gt_dir data/Nature/transmission_layer

The protocol matches the paper: PSNR on [0, 1] images, SSIM with an 11x11
Gaussian window (sigma = 1.5) and LPIPS with the VGG backbone.
"""
import argparse
import json
import os
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size: int = 11, sigma: float = 1.5, size_average: bool = True):
    """Structural similarity with a Gaussian window (Wang et al., 2004)."""
    channels = img1.size(-3)
    window = _gaussian_window(window_size, sigma, channels, img1.device, img1.dtype)

    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=channels)
    mu2 = F.conv2d(img2, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=channels) - mu1_mu2

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean() if size_average else ssim_map.mean(1).mean(1).mean(1)


def psnr(img1, img2):
    mse = ((img1 - img2) ** 2).flatten(1).mean(1)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _load(path, device):
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def list_images(folder):
    out = []
    for ext in IMG_EXT:
        out.extend(glob(os.path.join(folder, f"*{ext}")))
    return sorted(out)


def index_by_suffix(paths, suffixes):
    out = {}
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        for suffix in suffixes:
            if stem.endswith(suffix):
                out[stem[: -len(suffix)]] = path
                break
    return out


def collect_pairs(pred_dir, gt_dir):
    """Pair prediction and ground-truth files by their base name.

    Files are matched on the part of the file name before the field suffix
    (``*_clear.png`` <-> ``*_target_img.png``). When the ground truth does not
    follow that convention, the plain file names are matched instead.
    """
    pred_suffixes = ("_clear", "_pred", "_output", "_result")
    gt_suffixes = ("_target_img", "_target", "_gt")

    pred_paths = list_images(pred_dir)
    gt_paths = list_images(gt_dir)

    preds = index_by_suffix(pred_paths, pred_suffixes)
    if not preds:  # predictions without a field suffix
        preds = {os.path.splitext(os.path.basename(p))[0]: p for p in pred_paths}

    gts = index_by_suffix(gt_paths, gt_suffixes)
    if not gts:  # ground truth without a field suffix
        gts = {os.path.splitext(os.path.basename(p))[0]: p for p in gt_paths}

    # never use a prediction file as its own ground truth
    pred_files = {os.path.abspath(p) for p in preds.values()}
    gts = {k: v for k, v in gts.items() if os.path.abspath(v) not in pred_files}

    keys = sorted(set(preds) & set(gts))
    return [(preds[k], gts[k]) for k in keys]


def main():
    parser = argparse.ArgumentParser(description="Evaluate CLEAR predictions (PSNR / SSIM / LPIPS).")
    parser.add_argument("--pred_dir", required=True, help="Folder with the predicted images.")
    parser.add_argument("--gt_dir", required=True, help="Folder with the ground-truth images.")
    parser.add_argument("--output", default=None, help="Optional path for a JSON report.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_lpips", action="store_true", help="Skip the LPIPS metric.")
    parser.add_argument("--lpips_net", default="vgg", choices=("vgg", "alex"), help="LPIPS backbone.")
    args = parser.parse_args()

    device = torch.device(args.device)
    pairs = collect_pairs(args.pred_dir, args.gt_dir)
    if not pairs:
        raise SystemExit(f"no matching image pairs found between {args.pred_dir} and {args.gt_dir}")
    print(f"found {len(pairs)} image pairs")

    lpips_fn = None
    if not args.no_lpips:
        import lpips as lpips_lib

        lpips_fn = lpips_lib.LPIPS(net=args.lpips_net, verbose=False).to(device)

    psnrs, ssims, lpipss = [], [], []
    for pred_path, gt_path in pairs:
        pred = _load(pred_path, device)
        gt = _load(gt_path, device)
        if pred.shape != gt.shape:
            gt = F.interpolate(gt, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        pred = pred.clamp(0, 1)
        gt = gt.clamp(0, 1)

        psnrs.append(psnr(pred, gt).mean().item())
        ssims.append(ssim(pred, gt).item())
        if lpips_fn is not None:
            # the LPIPS implementation expects images in [0, 1]
            lpipss.append(lpips_fn(pred, gt).item())

    report = {
        "num_images": len(pairs),
        "PSNR": float(np.mean(psnrs)),
        "SSIM": float(np.mean(ssims)),
    }
    if lpipss:
        report["LPIPS"] = float(np.mean(lpipss))

    print(json.dumps(report, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"report written to {args.output}")


if __name__ == "__main__":
    main()
