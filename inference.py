# this code is modified from Marigold: https://github.com/prs-eth/Marigold

import argparse
import logging
import os

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from clear import load_stage1
from clear.utils.seeding import seed_all

from clear.utils.config_util import (
    recursive_load_config,
)

from clear.io import save_image, normalize_imgs

from torch.utils.data import DataLoader

from clear.datasets.srr_dataloader import SRRDatasetTest
from diffusers.pipelines.marigold.marigold_image_processing import MarigoldImageProcessor

def encode_rgb(rgb, autoencoder):
    rgb = (rgb * 2.0 - 1.0)
    rgb = autoencoder.encode(rgb).latent_dist.sample()
    rgb *= 0.18215
    return rgb
    
image_processor = MarigoldImageProcessor(vae_scale_factor=8, do_normalize=False)

def resize_img(image, processing_resolution=768, resample_method_input="bilinear", device="cpu", dtype=torch.float32):
    # print("image shape before resize:", image.shape)
    image, padding, original_resolution = image_processor.preprocess(
        image, processing_resolution, resample_method_input, device, dtype
    )  # [N,3,PPH,PPW]
    # print("image shape after resize:", image.shape)
    return image, padding, original_resolution

if "__main__" == __name__:
    logging.basicConfig(level=logging.INFO)

    # -------------------- Arguments --------------------
    parser = argparse.ArgumentParser(
        description="Run CLEAR (Color-Texture Latent Alignment for Single Image Reflection Removal)."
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
        "--data_dir",
        type=str,
        required=True,
        help=(
            "Directory with the images to process. It must contain a 'blended' folder "
            "(and, for the evaluation protocol, a 'transmission_layer' folder)."
        ),
    )
    parser.add_argument(
        "--stage2_checkpoint",
        type=str,
        default=None,
        help="Path to the Stage-2 cross-latent decoder checkpoint (cld_clear.pth).",
    )
    parser.add_argument(
        "--stage2_refiner_type",
        choices=("auto", "hfam", "generic"),
        default="auto",
        help="Stage-2 skip refiner; auto reads checkpoint metadata and falls back to hfam.",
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

    
    parser.add_argument(
        "--inference_resolution",
        type=int,
        default=768,  # quantitative evaluation uses 50 steps
        help="Resolution for inference, default is 768.",
    )

    parser.add_argument("--seed", type=int, default=2024, help="Random seed.")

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
    # image_size = getattr(cfg.dataloader, 'image_size', 256)
    # image_size= 512
    image_size = args.inference_resolution

    data_dir = args.data_dir
    
    # val_ds = UnderwaterRealDataset(root_dir = data_dir, image_size= image_size)
    val_ds = SRRDatasetTest(root_folders = data_dir, image_size= None)
    dataloader = DataLoader(val_ds, 
                                num_workers=1, 
                                batch_size=1, 
                                shuffle=False)


    # -------------------- Model --------------------
    dtype = torch.float32

    base_ckpt_dir = args.base_ckpt_dir
    model_path = os.path.join(base_ckpt_dir, cfg.model.pretrained_path)

    print("LOADING STAGE 1")

    pipe, inputs_fields, outputs_fields, dual = load_stage1(model_path, checkpoint_path, cfg)

    # Stage 2 is fused into Stage 1: the cross-latent decoder replaces the VAE
    # decoder, so the whole pipeline stays a single forward pass.
    if args.stage2_checkpoint is not None:
        from clear.stage2 import CrossLatentUNet
        from clear.stage2.checkpoint import load_state_dict, read_checkpoint

        checkpoint_path = args.stage2_checkpoint
        state_dict, metadata = read_checkpoint(checkpoint_path)
        refiner_type = args.stage2_refiner_type
        if refiner_type == "auto":
            refiner_type = metadata.get("refiner_type", "hfam")

        model = CrossLatentUNet(
            config_path=os.path.join(model_path, "vae", "config.json"),
            refiner_type=refiner_type,
        )
        load_state_dict(model, state_dict, source=checkpoint_path)
        model = model.to(device)
        print(f"          ===> Stage 2 checkpoint loaded from: {checkpoint_path} (refiner: {refiner_type}) ...")
        pipe.skip_connection = True
        pipe.vae_cld = model
    else:
        print("          ===> No stage 2 checkpoint provided (Stage 1 only) ...")


    print(f"inputs_fields {inputs_fields}")
    print(f"outputs_fields {outputs_fields}")

    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        logging.debug("run without xformers")

    pipe = pipe.to(device)
    

    # -------------------- Inference and saving --------------------
    
    one_step = getattr(cfg, 'one_step', False)
    if one_step:
        print(f"using one step inference")
        denoise_steps = 1
    if denoise_steps == 1:
        pipe.scheduler.config.timestep_spacing = 'trailing'
    

    for epoch in range(1):
        with torch.no_grad():
            for batch_id, batch in enumerate(tqdm(dataloader, disable=None)):

                count = batch_id
                save_to_dir = f"{output_dir}/"

                os.makedirs(save_to_dir, exist_ok=True)
                
                inputs  = []
                for field in inputs_fields:
                    inputs.append(batch["imgs"][field])
                save_name = batch["name"][0]

                for i in range(len(inputs)):
                    # if max(inputs[i].shape[2:]) < image_size:
                    #     resolution = None
                    # else:
                    #     resolution = image_size
                    inputs[i], padding, original_resolution = resize_img(inputs[i], device=device, processing_resolution=image_size, dtype=dtype)
                    inputs[i] = normalize_imgs(inputs[i])
                
                output_pred = pipe(
                    inputs,
                    denoising_steps=denoise_steps,
                    show_progress_bar=False,
                    return_latent = True,
                    is_dual = dual,
                )

                
                output_pred_stage_1 = output_pred[0]
                output_pred = output_pred_stage_1
                
                #save images
                for i in range(len(outputs_fields)):
                    # print("min max of output pred before saving:", output_pred[i].min(), output_pred[i].max())
                    output_pred_gc = output_pred[i:i+1].clone()
                    output_pred_gc = image_processor.unpad_image(output_pred_gc, padding)  # [N*E,3,PH,PW]

                    output_pred_gc = image_processor.resize_antialias(
                        output_pred_gc, original_resolution, mode='bilinear', is_aa=False
                    )
                    save_image(f"{save_to_dir}/{save_name}_{outputs_fields[i]}.png", output_pred_gc)

                composite_img = batch["imgs"][inputs_fields[0]]
                composite_img = resize_img(composite_img, device=device, processing_resolution=image_size, dtype=dtype)[0]
                composite_img = image_processor.unpad_image(composite_img, padding)  # [N*E,3,PH,PW]
                composite_img = image_processor.resize_antialias(
                    composite_img, original_resolution, mode='bilinear', is_aa=False
                )
                composite_img = torch.clamp(composite_img, 0, 1).to(device)

                save_image(f"{save_to_dir}/{save_name}_composite_img.png", composite_img)

                target_img = batch["imgs"][outputs_fields[0]]
                target_img = resize_img(target_img, device=device, processing_resolution=image_size, dtype=dtype)[0]
                target_img = image_processor.unpad_image(target_img, padding)  # [N*E,3,PH,PW]
                target_img = image_processor.resize_antialias(
                    target_img, original_resolution, mode='bilinear', is_aa=False
                )
                target_img = torch.clamp(target_img, 0, 1).to(device)

                save_image(f"{save_to_dir}/{save_name}_target_img.png", target_img)
                
