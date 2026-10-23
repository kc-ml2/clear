# this code is modified from Marigold: https://github.com/prs-eth/Marigold

import argparse
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from skimage.metrics import structural_similarity as ssim
from concurrent.futures import ThreadPoolExecutor

from clear import load_stage1
from clear.utils.seeding import seed_all

from clear.utils.config_util import (
    recursive_load_config,
)

from clear.io import save_image, normalize_imgs

from torch.utils.data import DataLoader


from torchvision import transforms
# from datasets.UR_revised_dataloader import UnderwaterDataset
from clear.datasets.srr_dataloader import SRRDataset, SRRConcatDataset, SRRDatasetDRR


if "__main__" == __name__:
    logging.basicConfig(level=logging.INFO)

    # -------------------- Arguments --------------------
    parser = argparse.ArgumentParser(
        description="Generate the Stage-2 training pairs (Stage-1 outputs + ground truth) for CLEAR."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to config file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the Stage-1 checkpoint (the folder holding unet1/ and unet2/).",
    )
    parser.add_argument(
        "--base_ckpt_dir",
        type=str,
        default="./models",
        help="Directory that contains the pretrained backbones (e.g. ./models/stable-diffusion-2).",
    )
    parser.add_argument(
        "--train_data_root",
        type=str,
        required=True,
        help=(
            "Root of the training data. It must contain the four subsets "
            "'real', 'nature', 'DRR' and 'Syn'."
        ),
    )

    parser.add_argument(
        "--stage2_checkpoint",
        type=str,
        default=None,
    )


    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory."
    )

    # inference setting
    parser.add_argument(
        "--denoise_steps",
        type=int,
        default=50,  # quantitative evaluation uses 50 steps
        help="Diffusion denoising steps, more steps results in higher accuracy but slower inference speed.",
    )

    parser.add_argument("--seed", type=int, default=None, help="Random seed.")

    args = parser.parse_args()

    cfg = args.config
    cfg = recursive_load_config(args.config)
    checkpoint_path = args.checkpoint

    output_dir = args.output_dir

    denoise_steps = args.denoise_steps

    seed = args.seed


    # -------------------- Preparation --------------------
    # Random seed
    if seed is None:
        import time

        seed = int(time.time())
    seed_all(seed)

    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"output dir = {output_dir}")

    # -------------------- Device --------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        logging.warning("CUDA is not available. Running on CPU will be slow.")
    logging.info(f"device = {device}")

    # -------------------- Data --------------------
    image_size = getattr(cfg.dataloader, 'image_size', 256)
    image_size = 768
    torch.manual_seed(812)
    np.random.seed(1231)
    
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])

    train_root = args.train_data_root
    train_ds_real = SRRDatasetDRR(root_folders=os.path.join(train_root, "real"), image_size=image_size)
    train_ds_nature = SRRDatasetDRR(root_folders=os.path.join(train_root, "nature"), image_size=image_size)
    train_ds_drr = SRRDatasetDRR(root_folders=os.path.join(train_root, "DRR"), image_size=image_size)
    train_ds_drr_sync = SRRDatasetDRR(root_folders=os.path.join(train_root, "Syn"), image_size=image_size, bgr=True)
    val_ds = SRRConcatDataset([train_ds_real, train_ds_nature, train_ds_drr, train_ds_drr_sync])
    dataloader = DataLoader(val_ds, 
                                num_workers=16, 
                                batch_size=16, 
                                shuffle=False)


    # -------------------- Model --------------------
    dtype = torch.float16

    base_ckpt_dir = args.base_ckpt_dir
    model_path = os.path.join(base_ckpt_dir, cfg.model.pretrained_path)

    print(f"LOADING STAGE 1")

    pipe, inputs_fields, outputs_fields, dual = load_stage1(model_path, checkpoint_path, cfg)
    
    print(f"inputs_fields {inputs_fields}")
    print(f"outputs_fields {outputs_fields}")

    try:
        pipe.enable_xformers_memory_efficient_attention()
    except (ImportError, NotImplementedError):
        logging.debug("run without xformers")

    pipe = pipe.to(device, dtype=dtype)
    # -------------------- Inference and saving --------------------
    offset =0

    num_inference_steps = 1
    pipe.scheduler.config.timestep_spacing = 'trailing'
    print(f"using one step inference")

    batch_size = dataloader.batch_size
    executor = ThreadPoolExecutor(max_workers=8)

    def save_sample(save_to_dir, outputs_fields, output_pred_s, gt_imgs_s, composite_s):
        os.makedirs(save_to_dir, exist_ok=True)
        for i, field in enumerate(outputs_fields):
            os.makedirs(f"{save_to_dir}/{field}", exist_ok=True)
            save_image(f"{save_to_dir}/{field}/output_pred_gc.png", output_pred_s[i])
            save_image(f"{save_to_dir}/{field}/output_gc.png", gt_imgs_s[i])
        save_image(f"{save_to_dir}/composite_img.png", composite_s)

    for epoch in range(1):
        with torch.no_grad():
            for batch_id, batch in enumerate(tqdm(dataloader, disable=None)):
                cur_batch_size = batch["imgs"][inputs_fields[0]].shape[0]
                base_count = batch_id * batch_size + epoch * len(dataloader) * batch_size + offset

                # Skip entire batch only if all samples already exist
                all_exist = all(
                    os.path.exists(f"{output_dir}/train/{base_count + s}/{outputs_fields[0]}/output_gc.png")
                    for s in range(cur_batch_size)
                )
                if all_exist:
                    continue

                inputs = []
                for field in inputs_fields:
                    inputs.append(batch["imgs"][field])

                for i in range(len(inputs)):
                    inputs[i] = normalize_imgs(inputs[i]).to(dtype=dtype)

                output_pred = pipe(
                    inputs,
                    denoising_steps=num_inference_steps,
                    show_progress_bar=False,
                    return_latent=True,
                    is_dual=dual,
                )

                output_pred = output_pred[0].to(device)  # [B * num_outputs, C, H, W]
                num_outputs = len(outputs_fields)

                for s in range(cur_batch_size):
                    count = base_count + s
                    save_to_dir = f"{output_dir}/train/{count}"
                    if os.path.exists(f"{save_to_dir}/{outputs_fields[0]}/output_gc.png"):
                        continue

                    # Gather tensors for this sample (move to CPU to free GPU memory)
                    output_pred_s = [
                        output_pred[s * num_outputs + i: s * num_outputs + i + 1].clone().cpu()
                        for i in range(num_outputs)
                    ]
                    gt_imgs_s = [
                        torch.clamp(batch['imgs'][outputs_fields[i]][s:s+1], 0, 1).cpu()
                        for i in range(num_outputs)
                    ]
                    composite_s = torch.clamp(batch["imgs"][inputs_fields[0]][s:s+1], 0, 1).cpu()

                    executor.submit(save_sample, save_to_dir, outputs_fields, output_pred_s, gt_imgs_s, composite_s)
                