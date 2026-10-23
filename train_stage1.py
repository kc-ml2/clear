# this code is modified from Marigold: https://github.com/prs-eth/Marigold

import argparse
import logging
import os
from datetime import datetime, timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from clear.pipeline import SlurppPipeline

from clear.trainers import get_trainer_cls
from clear.utils.config_util import (
    recursive_load_config,
)

from clear.utils.logging_util import (
    config_logging,
    init_wandb,
    load_wandb_job_id,
    log_slurm_job_id,
    save_wandb_job_id,
    tb_logger,
)

import numpy as np
from clear.utils.myutils import *
from clear.models.dual_unet_condition import DualUNetCondition
from clear.datasets.srr_dataloader import SRRDataset, SRRDatasetTest, SRRConcatDataset, SRRDatasetDRR, SRRDatasetTestDRR

if "__main__" == __name__:
    t_start = datetime.now()

    # -------------------- Distributed setup --------------------
    # torchrun sets LOCAL_RANK automatically; fall back to -1 for single-GPU.
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_distributed = local_rank >= 0

    if is_distributed:
        dist.init_process_group(backend="nccl")
        rank       = dist.get_rank()
        world_size = dist.get_world_size()
        device     = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank       = 0
        world_size = 1
        cuda_avail = torch.cuda.is_available()
        device     = torch.device("cuda" if cuda_avail else "cpu")

    is_main = (rank == 0)   # only rank-0 does I/O, logging, checkpointing

    if is_main:
        print(f"start at {t_start}")
        print(f"world_size={world_size}, rank={rank}, device={device}")

    # -------------------- Arguments --------------------
    parser = argparse.ArgumentParser(description="Train your cute model!")
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Path to config file.",
    )
    parser.add_argument(
        "--resume_run",
        action="store",
        default=None,
        help="Path of checkpoint to be resumed. If given, will ignore --config, and checkpoint in the config",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="directory to save checkpoints"
    )
    parser.add_argument("--no_cuda", action="store_true", help="Do not use cuda.")
    parser.add_argument(
        "--exit_after",
        type=int,
        default=-1,
        help="Save checkpoint and exit after X minutes.",
    )
    parser.add_argument("--no_wandb", action="store_true", help="run without wandb")
    parser.add_argument(
        "--do_not_copy_data",
        action="store_true",
        help="On Slurm cluster, do not copy data to local scratch",
    )
    parser.add_argument(
        "--base_data_dir", type=str, default=None, help="directory of training data"
    )
    parser.add_argument(
        "--base_ckpt_dir",
        type=str,
        default=None,
        help="directory of pretrained checkpoint",
    )
    parser.add_argument(
        "--add_datetime_prefix",
        action="store_true",
        help="Add datetime to the output folder name",
    )

    parser.add_argument("--job_name_prefix", default="", help="prefix for the run directory name")

    # ---- data roots -------------------------------------------------------
    parser.add_argument(
        "--train_data_root",
        type=str,
        required=True,
        help=(
            "Root of the training data. It must contain the four Stage-1 training "
            "subsets: 'real', 'nature', 'DRR' and 'Syn' (each with 'blended' and "
            "'transmission_layer' folders)."
        ),
    )
    parser.add_argument(
        "--val_data_root",
        type=str,
        default=None,
        help=(
            "Root of the validation data. Defaults to <train_data_root>/../val. "
            "It must contain 'real20_420' and, optionally, 'SIR2/PostcardDataset'."
        ),
    )
    parser.add_argument(
        "--test_data_root",
        type=str,
        default=None,
        help=(
            "Root of the test data used for qualitative visualisation. "
            "Defaults to <train_data_root>/../test. It must contain 'SIR2/PostcardDataset'."
        ),
    )

    args = parser.parse_args()
    resume_run = args.resume_run
    output_dir = args.output_dir

    base_ckpt_dir = (
        args.base_ckpt_dir
        if args.base_ckpt_dir is not None
        else os.environ.get("BASE_CKPT_DIR", "./models")
    )

    # -------------------- Initialization --------------------


    # Resume previous run
    if resume_run is not None:
        print(f"Resume run: {resume_run}")
        out_dir_run = os.path.dirname(os.path.dirname(resume_run))
        job_name = os.path.basename(out_dir_run)
        # Resume config file
        cfg = OmegaConf.load(os.path.join(out_dir_run, "config.yaml"))
    else:
        # Run from start
        print(f"loading config from {args.config}")
        cfg = recursive_load_config(args.config)
        # Full job name
        pure_job_name = getattr(cfg, 'job_name', os.path.basename(args.config).split(".")[0]) 
        # Add time prefix
        if args.add_datetime_prefix:
            job_name = f"{pure_job_name}_EBS{cfg.dataloader.effective_batch_size}_{t_start.strftime('%m%d_%H_%M_%S')}"
        else:
            job_name = pure_job_name

        job_name = f"{args.job_name_prefix}{job_name}"

        # Output dir
        if output_dir is not None:
            out_dir_run = os.path.join(output_dir, job_name)
        else:
            out_dir_run = os.path.join("./output", job_name)

        # Only rank-0 creates the output directory; others wait.
        if is_main:
            os.makedirs(out_dir_run, exist_ok=False)
        if is_distributed:
            dist.barrier()

    # cfg_data = cfg.dataset
    if cfg.dataloader.effective_batch_size < cfg.dataloader.max_train_batch_size:
        cfg.dataloader.effective_batch_size = cfg.dataloader.max_train_batch_size


    # Other directories
    out_dir_ckpt = os.path.join(out_dir_run, "checkpoint")
    out_dir_tb   = os.path.join(out_dir_run, "tensorboard")
    out_dir_eval = os.path.join(out_dir_run, "evaluation")
    out_dir_vis  = os.path.join(out_dir_run, "visualization")
    if is_main:
        os.makedirs(out_dir_ckpt, exist_ok=True)
        os.makedirs(out_dir_tb,   exist_ok=True)
        os.makedirs(out_dir_eval, exist_ok=True)
        os.makedirs(out_dir_vis,  exist_ok=True)
    if is_distributed:
        dist.barrier()   # wait until rank-0 has created all dirs

    # -------------------- Logging settings --------------------
    if is_main:
        config_logging(cfg.logging, out_dir=out_dir_run)
    logging.debug(f"config: {cfg}")

    # Initialize wandb (rank-0 only)
    if is_main:
        if not args.no_wandb:
            if resume_run is not None:
                wandb_id = load_wandb_job_id(out_dir_run)
                wandb_cfg_dic = {"id": wandb_id, "resume": "must", **cfg.wandb}
            else:
                wandb_cfg_dic = {"config": dict(cfg), "name": job_name, "mode": "online", **cfg.wandb}
            wandb_cfg_dic.update({"dir": out_dir_run})
            wandb_run = init_wandb(enable=True, **wandb_cfg_dic)
            save_wandb_job_id(wandb_run, out_dir_run)
        else:
            init_wandb(enable=False)

        tb_logger.set_dir(out_dir_tb)
        log_slurm_job_id(step=0)

    # -------------------- Snapshot of code and config (rank-0 only) ----------
    if is_main and resume_run is None:
        _output_path = os.path.join(out_dir_run, "config.yaml")
        with open(_output_path, "w+") as f:
            OmegaConf.save(config=cfg, f=f)
        logging.info(f"Config saved to {_output_path}")
        # Copy and tar code on the first run
        _temp_code_dir = os.path.join(out_dir_run, "code_tar")
        _code_snapshot_path = os.path.join(out_dir_run, "code_snapshot.tar")
        os.system(
            f"rsync --relative -arhvz --quiet --filter=':- .gitignore' --exclude '.git' . '{_temp_code_dir}'"
        )
        os.system(f"tar -cf {_code_snapshot_path} {_temp_code_dir}")
        os.system(f"rm -rf {_temp_code_dir}")
        logging.info(f"Code snapshot saved to: {_code_snapshot_path}")



    # -------------------- Gradient accumulation steps --------------------
    per_gpu_bs         = cfg.dataloader.max_train_batch_size
    eff_bs             = cfg.dataloader.effective_batch_size * world_size
    accumulation_steps = eff_bs / (cfg.dataloader.max_train_batch_size * world_size)
    assert int(accumulation_steps) == accumulation_steps
    accumulation_steps = int(accumulation_steps)
    if is_main:
        logging.info(f"Per-GPU batch: {per_gpu_bs}, world_size: {world_size}, "
                     f"effective_batch: {eff_bs}, accum_steps: {accumulation_steps}")

    # -------------------- Data --------------------

    image_size = getattr(cfg.dataloader, 'image_size', 256)
    if is_main:
        print(f"image_size: {image_size}")

    torch.manual_seed(42)
    np.random.seed(42)

    val_size = cfg.dataloader.val_size
    train_vis_size = cfg.dataloader.train_vis_size
    


    # ---- Stage-1 training data: real, nature, DRR and physics-synthesised subsets.
    train_root = args.train_data_root
    val_root = args.val_data_root or os.path.join(os.path.dirname(train_root.rstrip("/")), "val")
    test_root = args.test_data_root or os.path.join(os.path.dirname(train_root.rstrip("/")), "test")

    train_ds_real = SRRDatasetDRR(root_folders=os.path.join(train_root, "real"), image_size=image_size)
    train_ds_nature = SRRDatasetDRR(root_folders=os.path.join(train_root, "nature"), image_size=image_size)
    train_ds_drr = SRRDatasetDRR(root_folders=os.path.join(train_root, "DRR"), image_size=image_size)
    train_ds_drr_sync = SRRDatasetDRR(root_folders=os.path.join(train_root, "Syn"), image_size=image_size, bgr=True)
    train_ds = SRRConcatDataset([train_ds_real, train_ds_nature, train_ds_drr, train_ds_drr_sync])
    if is_main:
        print(f"train_ds: {len(train_ds)}")
    train_inds = np.arange(len(train_ds))
    np.random.shuffle(train_inds)
    train_vis_inds = train_inds[:train_vis_size]
    train_vis_ds = torch.utils.data.Subset(train_ds, train_vis_inds)

    real_vis_ds_nature = SRRDatasetTestDRR(root_folders=os.path.join(test_root, "Nature"), image_size=image_size)
    real_vis_ds_real = SRRDatasetTestDRR(root_folders=os.path.join(val_root, "real20_420"), image_size=image_size)
    real_vis_ds_postcard = SRRDatasetTestDRR(
        root_folders=os.path.join(test_root, "SIR2", "PostcardDataset"), image_size=image_size
    )
    real_vis_inds = np.arange(len(real_vis_ds_postcard))
    real_vis_inds = real_vis_inds[1::8]
    real_vis_ds_postcard = torch.utils.data.Subset(real_vis_ds_postcard, real_vis_inds)
    real_vis_ds = SRRConcatDataset([real_vis_ds_real, real_vis_ds_nature, real_vis_ds_postcard])
    print(f"real_vis_ds: {len(real_vis_ds)}")
    # real_vis_inds = np.arange(len(real_vis_ds))
    # np.random.shuffle(real_vis_inds)
    # real_vis_inds = real_vis_inds[:train_vis_size]
    # real_vis_ds = torch.utils.data.Subset(real_vis_ds, real_vis_inds)
    

    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_distributed else None
    train_dataloader = DataLoader(train_ds,
                                  batch_size=per_gpu_bs,
                                  sampler=train_sampler,
                                  shuffle=(train_sampler is None),
                                  num_workers=cfg.dataloader.num_workers,
                                  pin_memory=True,
                                  persistent_workers=(cfg.dataloader.num_workers > 0))
    val_dataloader = DataLoader(real_vis_ds, 
                                num_workers=cfg.dataloader.num_workers, 
                                batch_size=1, 
                                shuffle=False)
    
    train_vis_dataloader = DataLoader(train_vis_ds,
                                        num_workers=cfg.dataloader.num_workers,
                                        batch_size=1,
                                        shuffle=False)

    real_vis_dataloader = DataLoader(real_vis_ds,
                                        num_workers=cfg.dataloader.num_workers,
                                        batch_size=1,
                                        shuffle=False)

    # -------------------- Model ---------
    # -----------
    model_path = os.path.join(base_ckpt_dir, cfg.model.pretrained_path)
    if is_main:
        print(f"loading model from {model_path}")
    model = SlurppPipeline.from_pretrained(
        model_path
    )

    dual = getattr(cfg, "dual", False)

    if dual:
        if is_main:
            print("Initialize dual model")
        model_path2= os.path.join(base_ckpt_dir, cfg.model.pretrained_path2)
        model.unet = DualUNetCondition(unet_path1 = model_path, unet_path2 = model_path2)
        if is_main:
            print(f"loading dual model from {model_path2}")

    # Ablation: reinitialize UNet from scratch (random weights), keeping frozen VAE & text_encoder
    if getattr(cfg.model, 'scratch', False):
        if is_main:
            print("=" * 60)
            print("  ABLATION: Reinitializing UNet from scratch (random weights)")
            print("=" * 60)
        def _reset_parameters(m):
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()
        if dual:
            model.unet.unet1.apply(_reset_parameters)
            model.unet.unet2.apply(_reset_parameters)
            print("  unet1 and unet2 reinitialized.")
        else:
            model.unet.apply(_reset_parameters)
            print("  unet reinitialized.")

        
        # -------------------- Trainer --------------------
    # Exit time
    if args.exit_after > 0:
        t_end = t_start + timedelta(minutes=args.exit_after)
        logging.info(f"Will exit at {t_end}")
    else:
        t_end = None

    trainer_cls = get_trainer_cls(cfg.trainer.name)
    logging.debug(f"Trainer: {trainer_cls}")
    trainer = trainer_cls(
        cfg=cfg,
        model=model,
        train_dataloader=train_dataloader,
        device=device,
        base_ckpt_dir=base_ckpt_dir,
        out_dir_ckpt=out_dir_ckpt,
        out_dir_eval=out_dir_eval,
        out_dir_vis=out_dir_vis,
        accumulation_steps=accumulation_steps,
        val_dataloaders=[val_dataloader],
        vis_dataloaders=[train_vis_dataloader],
        real_vis_dataloaders=[real_vis_dataloader],
        rank=rank,
        world_size=world_size,
        local_rank=local_rank if is_distributed else 0,
        train_sampler=train_sampler,
    )

    # -------------------- Checkpoint --------------------

    fine_tune  = getattr(cfg, 'fine_tune', None)
    if fine_tune:
        if is_main:
            print(f"Fine tune from {fine_tune}")
        trainer.load_checkpoint(fine_tune, load_trainer_state=False, resume_lr_scheduler=False)
    if resume_run is not None:
        trainer.load_checkpoint(
            resume_run, load_trainer_state=True, resume_lr_scheduler=True
        )

    # -------------------- Training & Evaluation Loop --------------------
    try:
        trainer.train(t_end=t_end)
    except Exception as e:
        logging.exception(e)
    finally:
        if is_distributed:
            dist.destroy_process_group()
