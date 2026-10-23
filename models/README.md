# Model weights

The weights in this folder are **not** tracked by git (see `.gitignore`); only this
README is. Everything the scripts expect can be downloaded with

```bash
python scripts/download_models.py --save_dir ./models --weights
```

## Layout

```
models/
├── stable-diffusion-2/        # backbone: VAE, text encoder, tokenizer, scheduler
├── marigold-depth-v1-0/       # backbone: initialisation of the second Stage-1 branch
└── clear/                     # trained CLEAR checkpoints
    ├── config.yaml            # Stage-1 config used for the release
    └── checkpoint/
        ├── diffusion/
        │   ├── unet1/          # transmission branch  (diffusion_pytorch_model.bin, config.json)
        │   └── unet2/          # reflection branch    (diffusion_pytorch_model.bin, config.json)
        └── cld/
            └── cld_clear.pth   # Stage-2 HFAM cross-latent decoder
```

## Notes

* `unet1` has 4 latent output channels (the transmission `clear`) and `unet2` has 8
  (the reflection `r` and the residue `g1`).
* `cld_clear.pth` stores a `state_dict` plus the metadata keys `refiner_type`
  (`"hfam"` or `"generic"`), `num_epochs`, `seed` and `split_seed`. The inference
  script reads `refiner_type` unless `--stage2_refiner_type` is given explicitly.
* The Stage-1 checkpoint folder is passed directly to `--checkpoint` in
  `inference.py` / `make_stage2_pairs.py`.
