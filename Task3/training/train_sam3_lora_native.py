
#!/usr/bin/env python3
"""
SAM3 LoRA Training Script

Validation Strategy (Following SAM3):
  - During training: Only compute validation LOSS (fast, no metrics)
  - After training: Run validate_sam3_lora.py for full metrics (mAP, cgF1) with NMS

This approach significantly speeds up training by avoiding expensive metric computation
during each epoch, while still monitoring overfitting via validation loss.

Multi-GPU Training:
  Single GPU:
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml

  Multi-GPU (DDP):
    torchrun --nproc_per_node=2 train_sam3_lora_native.py --config configs/full_lora_config.yaml --multi-gpu

  Multi-GPU with specific GPUs:
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train_sam3_lora_native.py --config configs/full_lora_config.yaml --multi-gpu
"""

import os
import argparse
import yaml
import json
import math
import random
import sys
from datetime import datetime

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from pathlib import Path
import numpy as np
from PIL import Image as PILImage
from PIL import ImageEnhance, ImageOps
import contextlib

# Distributed training imports
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# SAM3 Imports
from sam3.model_builder import build_sam3_image_model
from sam3.model.model_misc import SAM3Output
from sam3.train.loss.loss_fns import (
    IABCEMdetr,
    Boxes,
    Masks,
    CORE_LOSS_KEY,
    sigmoid_focal_loss,
)
from sam3.train.loss.sam3_loss import Sam3LossWrapper
from sam3.train.matcher import BinaryHungarianMatcherV2, BinaryOneToManyMatcher
from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import Datapoint, Image, Object, FindQueryLoaded, InferenceMetadata
from sam3.model.box_ops import box_xywh_to_xyxy
from lora_layers import (
    LoRAConfig,
    apply_lora_to_model,
    load_lora_weights,
    save_lora_weights,
    count_parameters,
)

from torchvision.transforms import v2
import pycocotools.mask as mask_utils  # Required for RLE mask decoding in COCO dataset
from sam3.train.masks_ops import rle_encode  # For encoding masks to RLE format
import infer_valid_dice as ivd
from sam3_image_preprocess import (
    PREPROCESS_MODES,
    build_spatial_transform,
    preprocess_binary_mask,
    preprocess_pil_image,
    valid_content_mask,
    validate_preprocess_mode,
)

# Note: Full metric modules (mAP, cgF1, NMS) are in validate_sam3_lora.py.


class LogMirrorStream:
    """Write a Python stream to both the original stream and a log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        self.flush()
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")


def setup_output_logging(config):
    """Mirror stdout/stderr to a log file under the configured output directory."""
    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    rank = int(os.environ.get("RANK", 0))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = output_dir / f"train_{timestamp}_rank{rank}.log"
    log_file = open(log_path, "a", buffering=1)

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = LogMirrorStream(sys.stdout, log_file)
    sys.stderr = LogMirrorStream(sys.stderr, log_file)
    print(f"Logging stdout/stderr to: {log_path}")
    return log_file, original_stdout, original_stderr


def close_output_logging(log_handle):
    log_file, original_stdout, original_stderr = log_handle
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    log_file.close()


def masked_sigmoid_focal_loss(
    inputs,
    targets,
    valid_regions,
    num_boxes,
    loss_weights=None,
    alpha: float = 0.25,
    gamma: float = 2.0,
):
    """Sigmoid focal loss that ignores pixels where valid_regions is false."""
    valid_regions = valid_regions.to(dtype=inputs.dtype)
    loss = sigmoid_focal_loss(
        inputs,
        targets,
        num_boxes,
        alpha=alpha,
        gamma=gamma,
        reduce=False,
        triton=False,
    )
    valid_count = valid_regions.sum(dim=1).clamp(min=1.0)
    loss_per_mask = (loss * valid_regions).sum(dim=1) / valid_count
    if loss_weights is not None:
        loss_per_mask = loss_per_mask * loss_weights.to(dtype=loss_per_mask.dtype)
    return loss_per_mask.sum() / num_boxes


def masked_dice_loss(inputs, targets, valid_regions, num_boxes, loss_weights=None):
    """Dice loss that ignores pixels where valid_regions is false."""
    valid_regions = valid_regions.to(dtype=inputs.dtype)
    probs = inputs.sigmoid() * valid_regions
    targets = targets * valid_regions
    numerator = 2 * (probs * targets).sum(dim=1)
    denominator = probs.sum(dim=1) + targets.sum(dim=1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    if loss_weights is not None:
        loss = loss * loss_weights.to(dtype=loss.dtype)
    return loss.sum() / num_boxes


class MasksWithValidRegions(Masks):
    """SAM3 mask loss with optional per-pixel ignore regions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_keys.append("mask_valid_regions")

    def get_loss(self, outputs, targets, indices, num_boxes):
        assert "pred_masks" in outputs
        assert "is_valid_mask" in targets
        src_masks = outputs["pred_masks"]

        if targets["masks"] is None:
            return {
                "loss_mask": torch.tensor(0.0, device=src_masks.device),
                "loss_dice": torch.tensor(0.0, device=src_masks.device),
            }

        target_masks = (
            targets["masks"] if indices[2] is None else targets["masks"][indices[2]]
        )
        target_masks = target_masks.to(src_masks)

        valid_regions = targets.get("mask_valid_regions", None)
        if valid_regions is not None:
            valid_regions = valid_regions if indices[2] is None else valid_regions[indices[2]]
            valid_regions = valid_regions.to(device=src_masks.device, dtype=torch.bool)
        object_loss_weights = targets.get("object_loss_weights", None)
        if object_loss_weights is not None:
            object_loss_weights = (
                object_loss_weights
                if indices[2] is None
                else object_loss_weights[indices[2]]
            )
            object_loss_weights = object_loss_weights.to(
                device=src_masks.device,
                dtype=src_masks.dtype,
            )

        keep = (
            targets["is_valid_mask"]
            if indices[2] is None
            else targets["is_valid_mask"][indices[2]]
        )

        src_masks = src_masks[(indices[0], indices[1])]
        src_masks = src_masks[keep]
        target_masks = target_masks[keep]
        if valid_regions is not None:
            valid_regions = valid_regions[keep]
        if object_loss_weights is not None:
            object_loss_weights = object_loss_weights[keep]
        if valid_regions is None:
            valid_regions = torch.ones_like(target_masks, dtype=torch.bool)

        if self.num_sample_points is not None:
            raise NotImplementedError(
                "MasksWithValidRegions does not support point-sampled mask loss"
            )

        if target_masks.shape[0] == 0 and src_masks.shape[0] == 0:
            src_masks = src_masks.flatten(1)
            target_masks = target_masks.reshape(src_masks.shape)
            valid_regions = valid_regions.reshape(src_masks.shape)
        else:
            if len(src_masks.shape) == 3:
                src_masks = src_masks[:, None]
            if src_masks.dtype == torch.bfloat16:
                src_masks = src_masks.to(dtype=torch.float32)
            src_masks = F.interpolate(
                src_masks,
                size=target_masks.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            src_masks = src_masks[:, 0].flatten(1)
            target_masks = target_masks.flatten(1)
            valid_regions = valid_regions.flatten(1)

        return {
            "loss_mask": masked_sigmoid_focal_loss(
                src_masks,
                target_masks,
                valid_regions,
                num_boxes,
                loss_weights=object_loss_weights,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
            ),
            "loss_dice": masked_dice_loss(
                src_masks,
                target_masks,
                valid_regions,
                num_boxes,
                loss_weights=object_loss_weights,
            ),
        }


def load_training_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_nested_config(config, key_path, value, overrides):
    current = config
    for key in key_path[:-1]:
        current = current.setdefault(key, {})
    current[key_path[-1]] = value
    overrides.append((".".join(key_path), value))


def apply_cli_overrides(config, args):
    overrides = []

    if args.lr is not None:
        set_nested_config(config, ("training", "learning_rate"), args.lr, overrides)
    if args.rank is not None:
        set_nested_config(config, ("lora", "rank"), args.rank, overrides)
    if args.lora_alpha is not None:
        set_nested_config(config, ("lora", "alpha"), args.lora_alpha, overrides)
    if args.lora_dropout is not None:
        set_nested_config(config, ("lora", "dropout"), args.lora_dropout, overrides)
    if args.batch_size is not None:
        set_nested_config(config, ("training", "batch_size"), args.batch_size, overrides)
    if args.num_workers is not None:
        set_nested_config(config, ("training", "num_workers"), args.num_workers, overrides)
    if args.data_dir is not None:
        set_nested_config(config, ("training", "data_dir"), args.data_dir, overrides)
    if args.image_preprocess is not None:
        set_nested_config(
            config,
            ("training", "image_preprocess"),
            args.image_preprocess,
            overrides,
        )
    if args.epochs is not None:
        set_nested_config(config, ("training", "num_epochs"), args.epochs, overrides)
    if args.warmup_steps is not None:
        set_nested_config(config, ("training", "warmup_steps"), args.warmup_steps, overrides)
    if args.lr_scheduler is not None:
        set_nested_config(config, ("training", "lr_scheduler"), args.lr_scheduler, overrides)
    if args.seed is not None:
        set_nested_config(config, ("training", "seed"), args.seed, overrides)
    if args.output_dir is not None:
        set_nested_config(config, ("output", "output_dir"), args.output_dir, overrides)
    if args.init_lora_weights is not None:
        set_nested_config(config, ("model", "init_lora_weights"), args.init_lora_weights, overrides)
    if args.ema_alpha is not None:
        set_nested_config(config, ("training", "ema", "alpha"), args.ema_alpha, overrides)
    if args.no_ema:
        set_nested_config(config, ("training", "ema", "enabled"), False, overrides)
    if args.no_aug:
        set_nested_config(config, ("training", "augmentation", "enabled"), False, overrides)
    if args.pseudo_loss_weight is not None:
        set_nested_config(
            config,
            ("training", "pseudo_loss_weight"),
            args.pseudo_loss_weight,
            overrides,
        )
    if args.max_grad_norm is not None:
        set_nested_config(
            config,
            ("training", "max_grad_norm"),
            args.max_grad_norm,
            overrides,
        )
    if args.segmentation_head_lr is not None:
        set_nested_config(
            config,
            ("training", "segmentation_head_learning_rate"),
            args.segmentation_head_lr,
            overrides,
        )
    if args.train_segmentation_head:
        set_nested_config(
            config,
            ("lora", "train_segmentation_head"),
            True,
            overrides,
        )
    if args.no_train_segmentation_head:
        set_nested_config(
            config,
            ("lora", "train_segmentation_head"),
            False,
            overrides,
        )
    if args.log_gradient_norms:
        set_nested_config(config, ("training", "log_gradient_norms"), True, overrides)
    if args.log_loss_component_gradients:
        set_nested_config(
            config,
            ("training", "log_loss_component_gradients"),
            True,
            overrides,
        )
    if args.loss_component_grad_interval is not None:
        set_nested_config(
            config,
            ("training", "loss_component_grad_interval"),
            args.loss_component_grad_interval,
            overrides,
        )
    if args.no_hard_dice:
        set_nested_config(config, ("evaluation", "hard_dice", "enabled"), False, overrides)
    if args.hard_dice_interval is not None:
        set_nested_config(
            config,
            ("evaluation", "hard_dice", "interval"),
            args.hard_dice_interval,
            overrides,
        )
    if args.source_balanced_batch:
        set_nested_config(config, ("training", "source_balanced_batch", "enabled"), True, overrides)
    if args.no_source_balanced_batch:
        set_nested_config(config, ("training", "source_balanced_batch", "enabled"), False, overrides)
    if args.labeled_per_batch is not None:
        set_nested_config(
            config,
            ("training", "source_balanced_batch", "labeled_per_batch"),
            args.labeled_per_batch,
            overrides,
        )
    if args.pseudo_per_batch is not None:
        set_nested_config(
            config,
            ("training", "source_balanced_batch", "pseudo_per_batch"),
            args.pseudo_per_batch,
            overrides,
        )
    if args.source_balanced_epoch_mode is not None:
        set_nested_config(
            config,
            ("training", "source_balanced_batch", "epoch_mode"),
            args.source_balanced_epoch_mode,
            overrides,
        )
    if args.source_balanced_epoch_batches is not None:
        set_nested_config(
            config,
            ("training", "source_balanced_batch", "epoch_batches"),
            args.source_balanced_epoch_batches,
            overrides,
        )

    return overrides


def save_run_config(config, overrides):
    output_dir = Path(config["output"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = output_dir / "run_config.yaml"
    with open(run_config_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    print_rank0(f"Run config saved to: {run_config_path}")
    if overrides:
        print_rank0("CLI overrides:")
        for key, value in overrides:
            print_rank0(f"  {key}: {value}")
    else:
        print_rank0("CLI overrides: none")


def cli_override_args(args):
    arg_specs = [
        ("--lr", args.lr),
        ("--rank", args.rank),
        ("--lora-alpha", args.lora_alpha),
        ("--lora-dropout", args.lora_dropout),
        ("--batch-size", args.batch_size),
        ("--num-workers", args.num_workers),
        ("--data-dir", args.data_dir),
        ("--image-preprocess", args.image_preprocess),
        ("--epochs", args.epochs),
        ("--warmup-steps", args.warmup_steps),
        ("--lr-scheduler", args.lr_scheduler),
        ("--seed", args.seed),
        ("--output-dir", args.output_dir),
        ("--init-lora-weights", args.init_lora_weights),
        ("--ema-alpha", args.ema_alpha),
        ("--pseudo-loss-weight", args.pseudo_loss_weight),
        ("--max-grad-norm", args.max_grad_norm),
        ("--segmentation-head-lr", args.segmentation_head_lr),
        ("--hard-dice-interval", args.hard_dice_interval),
        ("--labeled-per-batch", args.labeled_per_batch),
        ("--pseudo-per-batch", args.pseudo_per_batch),
        ("--source-balanced-epoch-mode", args.source_balanced_epoch_mode),
        ("--source-balanced-epoch-batches", args.source_balanced_epoch_batches),
    ]

    cli_args = []
    for flag, value in arg_specs:
        if value is not None:
            cli_args.extend([flag, str(value)])

    if args.no_ema:
        cli_args.append("--no-ema")
    if args.no_aug:
        cli_args.append("--no-aug")
    if args.no_hard_dice:
        cli_args.append("--no-hard-dice")
    if args.train_segmentation_head:
        cli_args.append("--train-segmentation-head")
    if args.no_train_segmentation_head:
        cli_args.append("--no-train-segmentation-head")
    if args.log_gradient_norms:
        cli_args.append("--log-gradient-norms")
    if args.log_loss_component_gradients:
        cli_args.append("--log-loss-component-gradients")
    if args.loss_component_grad_interval is not None:
        cli_args.extend([
            "--loss-component-grad-interval",
            str(args.loss_component_grad_interval),
        ])
    if args.source_balanced_batch:
        cli_args.append("--source-balanced-batch")
    if args.no_source_balanced_batch:
        cli_args.append("--no-source-balanced-batch")

    return cli_args


# ============================================================================
# Distributed Training Utilities
# ============================================================================

def setup_distributed():
    """Initialize distributed training environment."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    return local_rank


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    """Check if this is the main process (rank 0)."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_world_size():
    """Get the number of processes."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """Get the rank of current process."""
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def print_rank0(*args, **kwargs):
    """Print only on rank 0."""
    if is_main_process():
        print(*args, **kwargs)


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def configure_reproducibility(config):
    """Configure deterministic training behavior from config."""
    training_cfg = config.get("training", {})
    seed = int(training_cfg.get("seed", 42))
    deterministic_cfg = training_cfg.get("deterministic", {})
    deterministic_enabled = bool(deterministic_cfg.get("enabled", True))
    hashseed_was_set_at_start = os.environ.get("PYTHONHASHSEED") is not None

    seed_everything(seed)

    if deterministic_enabled:
        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            str(deterministic_cfg.get("cublas_workspace_config", ":4096:8")),
        )
        torch.backends.cudnn.benchmark = bool(deterministic_cfg.get("cudnn_benchmark", False))
        torch.backends.cudnn.deterministic = bool(deterministic_cfg.get("cudnn_deterministic", True))
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = bool(deterministic_cfg.get("allow_tf32", False))
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = bool(deterministic_cfg.get("allow_tf32", False))

        if bool(deterministic_cfg.get("use_deterministic_algorithms", True)):
            torch.use_deterministic_algorithms(
                True,
                warn_only=bool(deterministic_cfg.get("warn_only", False)),
            )
    else:
        torch.use_deterministic_algorithms(False)

    print_rank0(
        "Reproducibility | "
        f"seed={seed} | "
        f"deterministic={deterministic_enabled} | "
        f"deterministic_algorithms={torch.are_deterministic_algorithms_enabled()} | "
        f"cublas={os.environ.get('CUBLAS_WORKSPACE_CONFIG')} | "
        f"pythonhashseed={os.environ.get('PYTHONHASHSEED', 'not set')}"
    )
    if not hashseed_was_set_at_start:
        print_rank0(
            "Warning: PYTHONHASHSEED was not set before process start. "
            "Use the sh/ scripts or run with PYTHONHASHSEED=<seed> for fully fixed process-level hashing."
        )
    return seed


def make_worker_init_fn(base_seed, rank):
    """Create a deterministic DataLoader worker seeding function."""
    def seed_worker(worker_id):
        worker_seed = int(base_seed) + int(rank) * 100000 + int(worker_id)
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)

    return seed_worker


def make_torch_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


class COCOSegmentDataset(Dataset):
    """Dataset class for COCO format segmentation data"""
    def __init__(
        self,
        data_dir,
        split="train",
        augmentation_config=None,
        seed=0,
        pseudo_loss_weight=1.0,
        image_preprocess="stretch",
    ):
        """
        Args:
            data_dir: Root directory containing train/valid/test folders
            split: One of 'train', 'valid', 'test'
            augmentation_config: Optional mild augmentation config. Applied only to train split.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.split_dir = self.data_dir / split
        self.augmentation_config = augmentation_config or {}
        self.use_augmentation = split == "train" and bool(self.augmentation_config.get("enabled", False))
        self.seed = int(seed)
        self.epoch = 0
        self.pseudo_loss_weight = float(pseudo_loss_weight)
        self.image_preprocess = validate_preprocess_mode(image_preprocess)

        # Load COCO annotations
        ann_file = self.split_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")

        with open(ann_file, 'r') as f:
            self.coco_data = json.load(f)

        # Build index: image_id -> image info
        self.images = {img['id']: img for img in self.coco_data['images']}
        self.image_ids = sorted(list(self.images.keys()))

        # Build index: image_id -> list of annotations
        self.img_to_anns = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        # Load categories
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        print(f"Loaded COCO dataset: {split} split")
        print(f"  Images: {len(self.image_ids)}")
        print(f"  Annotations: {len(self.coco_data['annotations'])}")
        print(f"  Categories: {self.categories}")

        self.resolution = 1008
        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        if self.use_augmentation:
            print(f"  Augmentation: {self.augmentation_config}")
        if split == "train" and self.pseudo_loss_weight != 1.0:
            print(f"  Pseudo loss weight: {self.pseudo_loss_weight}")
        print(f"  Image preprocess: {self.image_preprocess} -> {self.resolution}x{self.resolution}")

    def __len__(self):
        return len(self.image_ids)

    @staticmethod
    def _image_is_pseudo(img_info):
        source = str(img_info.get("source", "")).lower()
        file_name = Path(str(img_info.get("file_name", ""))).name
        return source == "pseudo" or file_name.startswith("pseudo__")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _sample_augmentation(self, idx):
        if not self.use_augmentation:
            return {
                "hflip": False,
                "vflip": False,
                "angle": 0.0,
                "brightness": 1.0,
                "contrast": 1.0,
            }

        cfg = self.augmentation_config
        rng = random.Random(self.seed + self.epoch * 1000003 + int(idx))
        angle = 0.0
        if rng.random() < float(cfg.get("rotation_prob", 0.0)):
            max_degrees = float(cfg.get("rotation_degrees", 0.0))
            angle = rng.uniform(-max_degrees, max_degrees)

        brightness = 1.0
        if rng.random() < float(cfg.get("brightness_prob", 0.0)):
            limit = float(cfg.get("brightness", 0.0))
            brightness = rng.uniform(max(0.0, 1.0 - limit), 1.0 + limit)

        contrast = 1.0
        if rng.random() < float(cfg.get("contrast_prob", 0.0)):
            limit = float(cfg.get("contrast", 0.0))
            contrast = rng.uniform(max(0.0, 1.0 - limit), 1.0 + limit)

        return {
            "hflip": rng.random() < float(cfg.get("hflip_prob", 0.0)),
            "vflip": rng.random() < float(cfg.get("vflip_prob", 0.0)),
            "angle": angle,
            "brightness": brightness,
            "contrast": contrast,
        }

    def _apply_image_augmentation(self, pil_image, aug):
        if aug["hflip"]:
            pil_image = ImageOps.mirror(pil_image)
        if aug["vflip"]:
            pil_image = ImageOps.flip(pil_image)
        if aug["angle"] != 0.0:
            pil_image = pil_image.rotate(
                aug["angle"],
                resample=PILImage.BILINEAR,
                expand=False,
                fillcolor=(0, 0, 0),
            )
        if aug["brightness"] != 1.0:
            pil_image = ImageEnhance.Brightness(pil_image).enhance(aug["brightness"])
        if aug["contrast"] != 1.0:
            pil_image = ImageEnhance.Contrast(pil_image).enhance(aug["contrast"])
        return pil_image

    def _apply_mask_augmentation(self, mask_np, aug):
        mask_np = mask_np.astype(bool)
        if aug["hflip"]:
            mask_np = np.fliplr(mask_np)
        if aug["vflip"]:
            mask_np = np.flipud(mask_np)
        if aug["angle"] != 0.0:
            mask_img = PILImage.fromarray(mask_np.astype(np.uint8) * 255)
            mask_img = mask_img.rotate(
                aug["angle"],
                resample=PILImage.NEAREST,
                expand=False,
                fillcolor=0,
            )
            mask_np = np.asarray(mask_img) > 0
        return np.ascontiguousarray(mask_np)

    @staticmethod
    def _box_from_mask(mask_np, geometry):
        ys, xs = np.where(mask_np)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1 = float(xs.min())
        y1 = float(ys.min())
        x2 = float(xs.max() + 1)
        y2 = float(ys.max() + 1)
        return torch.tensor(
            geometry.normalized_box_from_xywh(x1, y1, x2 - x1, y2 - y1),
            dtype=torch.float32,
        )

    def _decode_mask(self, segmentation, orig_h, orig_w):
        if isinstance(segmentation, dict):
            return mask_utils.decode(segmentation) > 0
        if isinstance(segmentation, list):
            rles = mask_utils.frPyObjects(segmentation, orig_h, orig_w)
            rle = mask_utils.merge(rles)
            return mask_utils.decode(rle) > 0
        raise ValueError(f"Unknown segmentation format: {type(segmentation)}")

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        is_pseudo_image = self._image_is_pseudo(img_info)
        sample_source = "pseudo" if is_pseudo_image else "labeled"
        sample_loss_weight = self.pseudo_loss_weight if is_pseudo_image else 1.0

        # Load image
        img_path = self.split_dir / img_info['file_name']
        pil_image = PILImage.open(img_path).convert("RGB")
        orig_w, orig_h = pil_image.size
        aug = self._sample_augmentation(idx)
        pil_image = self._apply_image_augmentation(pil_image, aug)

        # Get annotations for this image
        annotations = self.img_to_anns.get(img_id, [])

        objects = []
        object_class_names = []

        geometry = build_spatial_transform(
            orig_w, orig_h, self.resolution, self.image_preprocess
        )

        for i, ann in enumerate(annotations):
            # Get bbox - format is [x, y, width, height] in COCO format
            bbox_coco = ann.get("bbox", None)
            if bbox_coco is None:
                continue

            # Get class name from category_id
            category_id = ann.get("category_id", 0)
            class_name = self.categories.get(category_id, "object")
            object_class_names.append(class_name)

            # Handle segmentation mask (polygon or RLE format)
            segment = None
            segmentation = ann.get("segmentation", None)
            mask_valid_region = None
            box_tensor = None

            if segmentation:
                try:
                    mask_np = self._decode_mask(segmentation, orig_h, orig_w)
                    mask_np = self._apply_mask_augmentation(mask_np, aug)

                    bbox_segmentation = ann.get("bbox_segmentation", None)
                    box_mask_np = None
                    if bbox_segmentation is not None:
                        box_mask_np = self._decode_mask(bbox_segmentation, orig_h, orig_w)
                        box_mask_np = self._apply_mask_augmentation(box_mask_np, aug)

                    valid_region_path = ann.get("mask_valid_region", None)
                    valid_region_np = None
                    if valid_region_path:
                        valid_region_path = Path(valid_region_path)
                        if not valid_region_path.is_absolute():
                            valid_region_path = self.split_dir / valid_region_path
                        valid_region_np = np.array(
                            PILImage.open(valid_region_path).convert("L")
                        ) > 0
                        valid_region_np = self._apply_mask_augmentation(valid_region_np, aug)

                    box_source = (
                        box_mask_np
                        if box_mask_np is not None and np.asarray(box_mask_np).any()
                        else mask_np
                    )
                    box_tensor = self._box_from_mask(box_source, geometry)
                    if box_tensor is None:
                        object_class_names.pop()
                        continue

                    segment = torch.from_numpy(
                        preprocess_binary_mask(mask_np, geometry)
                    )
                    if valid_region_np is not None:
                        mask_valid_region = torch.from_numpy(
                            preprocess_binary_mask(valid_region_np, geometry)
                        )
                    else:
                        mask_valid_region = torch.from_numpy(valid_content_mask(geometry))

                except Exception as e:
                    print(f"Warning: Error processing mask for image {img_id}, ann {i}: {e}")
                    segment = None
                    object_class_names.pop()
                    continue

            if box_tensor is None:
                # Convert source-coordinate COCO xywh to SAM3 normalized CxCyWH.
                x, y, w, h = bbox_coco
                box_tensor = torch.tensor([
                    *geometry.normalized_box_from_xywh(x, y, w, h),
                ], dtype=torch.float32)

            obj = Object(
                bbox=box_tensor,
                area=(box_tensor[2] * box_tensor[3]).item(),
                object_id=len(objects),
                segment=segment,
                mask_valid_region=mask_valid_region,
                source=sample_source,
                loss_weight=sample_loss_weight,
            )
            objects.append(obj)

        # Resize image after all source-resolution augmentations.
        pil_image = preprocess_pil_image(pil_image, geometry, PILImage.BILINEAR)
        image_tensor = self.transform(pil_image)

        image_obj = Image(
            data=image_tensor,
            objects=objects,
            size=(self.resolution, self.resolution),
            source=sample_source,
            loss_weight=sample_loss_weight,
        )

        # Construct Queries - one per unique category
        # Each query maps to only the objects of that category
        from collections import defaultdict

        # Group object IDs by their class name
        class_to_object_ids = defaultdict(list)
        for obj, class_name in zip(objects, object_class_names):
            class_to_object_ids[class_name.lower()].append(obj.object_id)

        # Create one query per category
        queries = []
        if len(class_to_object_ids) > 0:
            for query_text, obj_ids in class_to_object_ids.items():
                query = FindQueryLoaded(
                    query_text=query_text,
                    image_id=0,
                    object_ids_output=obj_ids,
                    is_exhaustive=True,
                    query_processing_order=0,
                    inference_metadata=InferenceMetadata(
                        coco_image_id=img_id,
                        original_image_id=img_id,
                        original_category_id=0,
                        original_size=(orig_h, orig_w),
                        object_id=-1,
                        frame_index=-1
                    )
                )
                queries.append(query)
        else:
            # No annotations: train an exhaustive negative query for the dataset category.
            negative_query_text = next(iter(self.categories.values()), "object").lower()
            query = FindQueryLoaded(
                query_text=negative_query_text,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=InferenceMetadata(
                    coco_image_id=img_id,
                    original_image_id=img_id,
                    original_category_id=0,
                    original_size=(orig_h, orig_w),
                    object_id=-1,
                    frame_index=-1
                )
            )
            queries.append(query)

        return Datapoint(
            find_queries=queries,
            images=[image_obj],
            raw_images=[pil_image]
        )


def merge_overlapping_masks(binary_masks, scores, boxes, iou_threshold=0.3):
    """
    Merge overlapping masks that likely represent the same object.

    Args:
        binary_masks: Binary masks [N, H, W]
        scores: Confidence scores [N]
        boxes: Bounding boxes [N, 4]
        iou_threshold: IoU threshold for merging (default: 0.3)

    Returns:
        Tuple of (merged_masks, merged_scores, merged_boxes)
    """
    if len(binary_masks) == 0:
        return binary_masks, scores, boxes

    # Sort by score (highest first)
    sorted_indices = torch.argsort(scores, descending=True)
    binary_masks = binary_masks[sorted_indices]
    scores = scores[sorted_indices]
    boxes = boxes[sorted_indices]

    merged_masks = []
    merged_scores = []
    merged_boxes = []
    used = torch.zeros(len(binary_masks), dtype=torch.bool)

    for i in range(len(binary_masks)):
        if used[i]:
            continue

        current_mask = binary_masks[i].clone()
        current_score = scores[i].item()
        current_box = boxes[i]
        used[i] = True

        # Find overlapping masks and merge them
        for j in range(i + 1, len(binary_masks)):
            if used[j]:
                continue

            # Compute IoU
            intersection = (current_mask & binary_masks[j]).sum().item()
            union = (current_mask | binary_masks[j]).sum().item()
            iou = intersection / union if union > 0 else 0

            # If overlaps significantly, merge it
            if iou > iou_threshold:
                current_mask = current_mask | binary_masks[j]
                current_score = max(current_score, scores[j].item())
                used[j] = True

        merged_masks.append(current_mask)
        merged_scores.append(current_score)
        merged_boxes.append(current_box)

    if len(merged_masks) > 0:
        merged_masks = torch.stack(merged_masks)
        merged_scores = torch.tensor(merged_scores, device=scores.device)
        merged_boxes = torch.stack(merged_boxes)
    else:
        merged_masks = binary_masks[:0]
        merged_scores = scores[:0]
        merged_boxes = boxes[:0]

    return merged_masks, merged_scores, merged_boxes


def convert_predictions_to_coco_format(predictions_list, image_ids, resolution=288, score_threshold=0.0, merge_overlaps=True, iou_threshold=0.3, debug=False):
    """
    Convert model predictions to COCO format for evaluation.

    OPTIMIZATION: Keep masks at native model output resolution (288×288)
    GT is downsampled to match, so no upsampling needed!

    Args:
        predictions_list: List of prediction dictionaries from the model
        image_ids: List of image IDs corresponding to predictions
        resolution: Mask resolution for evaluation (default: 288, model's native output)
        score_threshold: Minimum score threshold for predictions
        merge_overlaps: Whether to merge overlapping predictions (default: True)
        iou_threshold: IoU threshold for merging overlaps (default: 0.3)
        debug: Print debug information

    Returns:
        List of prediction dictionaries in COCO format
    """
    coco_predictions = []
    pred_id = 0

    for img_id, preds in zip(image_ids, predictions_list):
        if preds is None or len(preds.get('pred_logits', [])) == 0:
            continue

        # Extract predictions
        logits = preds['pred_logits']  # [num_queries, 1]
        boxes = preds['pred_boxes']    # [num_queries, 4]
        masks = preds['pred_masks']    # [num_queries, H, W]

        scores = torch.sigmoid(logits).squeeze(-1)  # [num_queries]

        # Filter by score threshold
        valid_mask = scores > score_threshold
        num_before = len(scores)
        scores = scores[valid_mask]
        boxes = boxes[valid_mask]
        masks = masks[valid_mask]

        if debug and img_id == image_ids[0]:  # Debug first image only
            print(f"  Image {img_id}: {num_before} queries -> {len(scores)} after filtering (threshold={score_threshold})")

        # Convert masks to binary (apply sigmoid first, then threshold)
        binary_masks = (torch.sigmoid(masks) > 0.5).cpu()

        # Merge overlapping predictions to avoid over-segmentation penalty
        if merge_overlaps and len(binary_masks) > 0:
            num_before_merge = len(binary_masks)
            binary_masks, scores, boxes = merge_overlapping_masks(
                binary_masks, scores.cpu(), boxes.cpu(), iou_threshold=iou_threshold
            )
            if debug and img_id == image_ids[0]:
                print(f"  Merged {num_before_merge} predictions -> {len(binary_masks)} (IoU threshold={iou_threshold})")

        # Encode masks to RLE (at native resolution - much faster!)
        if len(binary_masks) > 0:
            # Check if masks have content
            mask_areas = binary_masks.flatten(1).sum(1)

            if debug and img_id == image_ids[0]:
                print(f"  Mask shape: {binary_masks.shape}")
                print(f"  Mask areas: min={mask_areas.min():.0f}, max={mask_areas.max():.0f}, mean={mask_areas.float().mean():.0f}")

            rles = rle_encode(binary_masks)

            for idx, (rle, score, box) in enumerate(zip(rles, scores.cpu().tolist(), boxes.cpu().tolist())):
                # Convert box from normalized [cx, cy, w, h] to [x, y, w, h] in pixel coordinates
                cx, cy, w, h = box
                x = (cx - w/2) * resolution
                y = (cy - h/2) * resolution
                w = w * resolution
                h = h * resolution

                coco_predictions.append({
                    'image_id': int(img_id),
                    'category_id': 1,  # Single category for instance segmentation
                    'segmentation': rle,
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'score': float(score),
                    'id': pred_id
                })
                pred_id += 1

    return coco_predictions


def create_coco_gt_from_dataset(dataset, image_ids=None, mask_resolution=288):
    """
    Create COCO ground truth dictionary from SimpleSAM3Dataset.

    OPTIMIZATION: Downsample GT masks to match prediction resolution (288×288)
    instead of upsampling predictions to 1008×1008. Much faster!

    Args:
        dataset: SimpleSAM3Dataset instance
        image_ids: Optional list of specific image IDs to include
        mask_resolution: Resolution to downsample masks to (default: 288 to match model output)

    Returns:
        Dictionary in COCO format
    """
    coco_gt = {
        'info': {
            'description': 'SAM3 LoRA Validation Dataset',
            'version': '1.0',
            'year': 2024
        },
        'images': [],
        'annotations': [],
        'categories': [{'id': 1, 'name': 'object'}]
    }

    ann_id = 0
    indices = range(len(dataset)) if image_ids is None else image_ids

    # Scale factor for boxes (masks will be at mask_resolution, boxes scaled accordingly)
    scale_factor = mask_resolution / dataset.resolution

    for idx in indices:
        # Add image entry at mask resolution
        coco_gt['images'].append({
            'id': int(idx),
            'width': mask_resolution,
            'height': mask_resolution,
            'is_instance_exhaustive': True  # Required for cgF1 evaluation
        })

        # Get datapoint
        datapoint = dataset[idx]

        # Add annotations
        for obj in datapoint.images[0].objects:
            # Convert normalized CxCyWH box to COCO [x, y, w, h] at mask_resolution
            cx, cy, bw, bh = (obj.bbox * mask_resolution).tolist()
            x, y, w, h = cx - bw / 2, cy - bh / 2, bw, bh

            ann = {
                'id': ann_id,
                'image_id': int(idx),
                'category_id': 1,
                'bbox': [x, y, w, h],
                'area': w * h,
                'iscrowd': 0,
                'ignore': 0
            }

            # Add segmentation if available - downsample to mask_resolution
            if obj.segment is not None:
                # Downsample mask from 1008×1008 to mask_resolution×mask_resolution
                mask_tensor = obj.segment.unsqueeze(0).unsqueeze(0).float()
                downsampled_mask = torch.nn.functional.interpolate(
                    mask_tensor,
                    size=(mask_resolution, mask_resolution),
                    mode='bilinear',
                    align_corners=False
                ) > 0.5

                mask_np = downsampled_mask.squeeze().cpu().numpy().astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask_np))
                rle['counts'] = rle['counts'].decode('utf-8')
                ann['segmentation'] = rle

            coco_gt['annotations'].append(ann)
            ann_id += 1

    return coco_gt


def convert_predictions_to_coco_format_original_res(predictions_list, image_ids, dataset, model_resolution=288, score_threshold=0.0, merge_overlaps=True, iou_threshold=0.3, debug=False):
    """
    Convert model predictions to COCO format at ORIGINAL image resolution.

    This matches the inference approach (infer_sam.py) where:
    1. Masks are upsampled from 288x288 to original image size
    2. Boxes are scaled to original image size
    3. Evaluation happens at original resolution

    Args:
        predictions_list: List of predictions per image
        image_ids: List of image IDs (indices into dataset)
        dataset: Dataset to get original image sizes
        model_resolution: Model output resolution (default: 288)
        score_threshold: Confidence threshold
        merge_overlaps: Whether to merge overlapping predictions
        iou_threshold: IoU threshold for merging
        debug: Print debug info
    """
    coco_predictions = []
    pred_id = 0

    if debug:
        print(f"\n[DEBUG] Converting {len(predictions_list)} predictions to COCO format (ORIGINAL RESOLUTION)...")
        if merge_overlaps:
            print(f"[DEBUG] Overlapping segment merging ENABLED (IoU threshold={iou_threshold})")

    for img_id, preds in zip(image_ids, predictions_list):
        if preds is None or len(preds.get('pred_logits', [])) == 0:
            continue

        # Get original image size from dataset
        datapoint = dataset[img_id]
        orig_h, orig_w = datapoint.find_queries[0].inference_metadata.original_size

        logits = preds['pred_logits']
        boxes = preds['pred_boxes']
        masks = preds['pred_masks']  # [N, 288, 288]

        scores = torch.sigmoid(logits).squeeze(-1)

        # Filter by score threshold
        valid_mask = scores > score_threshold
        num_before = len(scores)
        scores = scores[valid_mask]
        boxes = boxes[valid_mask]
        masks = masks[valid_mask]

        if debug and img_id == image_ids[0]:
            print(f"[DEBUG] Image {img_id}: {num_before} queries -> {len(scores)} after filtering (threshold={score_threshold})")
            if len(scores) > 0:
                print(f"[DEBUG]   Original size: {orig_w}x{orig_h}")
                print(f"[DEBUG]   Filtered scores: min={scores.min():.4f}, max={scores.max():.4f}, mean={scores.mean():.4f}")

        if len(masks) == 0:
            continue

        # Upsample masks from 288x288 to original resolution (like infer_sam.py)
        # Process on GPU then immediately move to CPU to save memory
        masks_sigmoid = torch.sigmoid(masks)  # [N, 288, 288]
        masks_upsampled = torch.nn.functional.interpolate(
            masks_sigmoid.unsqueeze(1).float(),  # [N, 1, 288, 288]
            size=(orig_h, orig_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)  # [N, orig_h, orig_w]

        binary_masks = (masks_upsampled > 0.5).cpu()

        # Free GPU memory immediately after upsampling
        del masks_sigmoid, masks_upsampled
        torch.cuda.empty_cache()

        # Merge overlapping predictions
        if merge_overlaps and len(binary_masks) > 0:
            num_before_merge = len(binary_masks)
            binary_masks, scores, boxes = merge_overlapping_masks(
                binary_masks, scores.cpu(), boxes.cpu(), iou_threshold=iou_threshold
            )
            if debug and img_id == image_ids[0]:
                print(f"[DEBUG]   Merged {num_before_merge} predictions -> {len(binary_masks)} (IoU threshold={iou_threshold})")

        if len(binary_masks) > 0:
            mask_areas = binary_masks.flatten(1).sum(1)

            if debug and img_id == image_ids[0]:
                print(f"[DEBUG]   Upsampled mask shape: {binary_masks.shape}")
                print(f"[DEBUG]   Mask areas: min={mask_areas.min():.0f}, max={mask_areas.max():.0f}, mean={mask_areas.float().mean():.0f}")

            rles = rle_encode(binary_masks)

            for idx, (rle, score, box) in enumerate(zip(rles, scores.cpu().tolist(), boxes.cpu().tolist())):
                # Convert box from normalized [0,1] to original image coordinates
                cx, cy, w_norm, h_norm = box
                x = (cx - w_norm/2) * orig_w
                y = (cy - h_norm/2) * orig_h
                w = w_norm * orig_w
                h = h_norm * orig_h

                # Clamp coordinates to image bounds
                x = max(0, min(x, orig_w))
                y = max(0, min(y, orig_h))
                w = max(0, min(w, orig_w - x))
                h = max(0, min(h, orig_h - y))

                # Skip if box is too small after clamping
                if w < 1 or h < 1:
                    continue

                pred_dict = {
                    'image_id': int(img_id),
                    'category_id': 1,
                    'segmentation': rle,
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'score': float(score),
                    'id': pred_id
                }

                if debug and img_id == image_ids[0] and idx == 0:
                    print(f"[DEBUG]   First prediction bbox (at {orig_w}x{orig_h}): {pred_dict['bbox']}")

                coco_predictions.append(pred_dict)
                pred_id += 1

    return coco_predictions


def create_coco_gt_from_dataset_original_res(dataset, image_ids=None, debug=False):
    """
    Create COCO ground truth dictionary from dataset at ORIGINAL resolution.

    This matches the inference approach (infer_sam.py) where GT is kept
    at original image size for evaluation.

    Args:
        dataset: Dataset with images and annotations
        image_ids: List of image IDs to include (None = all)
        debug: Print debug info
    """
    if debug:
        print(f"\n[DEBUG] Creating COCO ground truth (ORIGINAL RESOLUTION)...")

    coco_gt = {
        'info': {
            'description': 'SAM3 LoRA Validation Dataset',
            'version': '1.0',
            'year': 2024
        },
        'images': [],
        'annotations': [],
        'categories': [{'id': 1, 'name': 'object'}]
    }

    ann_id = 0
    indices = range(len(dataset)) if image_ids is None else image_ids

    for idx in indices:
        datapoint = dataset[idx]

        # Get original image size
        orig_h, orig_w = datapoint.find_queries[0].inference_metadata.original_size

        coco_gt['images'].append({
            'id': int(idx),
            'width': orig_w,
            'height': orig_h,
            'is_instance_exhaustive': True
        })

        for obj in datapoint.images[0].objects:
            # Convert normalized CxCyWH box to COCO [x, y, w, h] at original size
            cx, cy, bw, bh = obj.bbox.tolist()
            w = bw * orig_w
            h = bh * orig_h
            x = cx * orig_w - w / 2
            y = cy * orig_h - h / 2

            ann = {
                'id': ann_id,
                'image_id': int(idx),
                'category_id': 1,
                'bbox': [x, y, w, h],
                'area': w * h,
                'iscrowd': 0,
                'ignore': 0
            }

            if obj.segment is not None:
                # Upsample mask from 1008x1008 to original size
                mask_tensor = obj.segment.unsqueeze(0).unsqueeze(0).float()
                upsampled_mask = torch.nn.functional.interpolate(
                    mask_tensor,
                    size=(orig_h, orig_w),
                    mode='bilinear',
                    align_corners=False
                ) > 0.5

                mask_np = upsampled_mask.squeeze().cpu().numpy().astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(mask_np))
                rle['counts'] = rle['counts'].decode('utf-8')
                ann['segmentation'] = rle

            coco_gt['annotations'].append(ann)
            ann_id += 1

    if debug:
        print(f"[DEBUG] Created {len(coco_gt['images'])} images, {len(coco_gt['annotations'])} annotations")
        if len(coco_gt['annotations']) > 0:
            sample_gt = coco_gt['annotations'][0]
            sample_img = coco_gt['images'][0]
            print(f"[DEBUG] Sample GT: image_id={sample_gt['image_id']}, bbox={sample_gt['bbox']}, image_size={sample_img['width']}x{sample_img['height']}")

    return coco_gt


class SourceBalancedBatchSampler:
    """Build batches with a fixed labeled/pseudo composition."""

    def __init__(
        self,
        dataset,
        labeled_per_batch,
        pseudo_per_batch,
        seed=0,
        epoch_mode="dataset",
        epoch_batches=None,
        num_replicas=1,
        rank=0,
    ):
        self.dataset = dataset
        self.labeled_per_batch = int(labeled_per_batch)
        self.pseudo_per_batch = int(pseudo_per_batch)
        self.seed = int(seed)
        self.epoch = 0
        self.epoch_mode = str(epoch_mode).lower()
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)

        if self.labeled_per_batch < 0 or self.pseudo_per_batch < 0:
            raise ValueError("labeled_per_batch and pseudo_per_batch must be non-negative")
        self.batch_size = self.labeled_per_batch + self.pseudo_per_batch
        if self.batch_size <= 0:
            raise ValueError("source-balanced batch size must be > 0")
        if self.num_replicas <= 0:
            raise ValueError("num_replicas must be > 0")
        if self.rank < 0 or self.rank >= self.num_replicas:
            raise ValueError(f"rank must be in [0, {self.num_replicas}), got {self.rank}")

        self.labeled_indices, self.pseudo_indices = self._split_source_indices(dataset)
        if self.labeled_per_batch > 0 and not self.labeled_indices:
            raise ValueError("source-balanced batch requested labeled samples, but none were found")
        if self.pseudo_per_batch > 0 and not self.pseudo_indices:
            raise ValueError("source-balanced batch requested pseudo samples, but none were found")

        if epoch_batches is not None:
            self.num_batches = int(epoch_batches)
            if self.num_batches <= 0:
                raise ValueError("source-balanced epoch_batches must be > 0")
        else:
            self.num_batches = self._infer_num_batches()

    @staticmethod
    def _image_is_pseudo(image_info):
        source = str(image_info.get("source", "")).lower()
        file_name = Path(str(image_info.get("file_name", ""))).name
        return source == "pseudo" or file_name.startswith("pseudo__")

    @classmethod
    def _split_source_indices(cls, dataset):
        labeled_indices = []
        pseudo_indices = []
        for idx, image_id in enumerate(dataset.image_ids):
            image_info = dataset.images[image_id]
            if cls._image_is_pseudo(image_info):
                pseudo_indices.append(idx)
            else:
                labeled_indices.append(idx)
        return labeled_indices, pseudo_indices

    def _infer_num_batches(self):
        if self.epoch_mode == "dataset":
            return int(math.ceil(len(self.dataset) / self.batch_size))
        if self.epoch_mode == "labeled":
            if self.labeled_per_batch <= 0:
                raise ValueError("source-balanced epoch_mode='labeled' requires labeled_per_batch > 0")
            return int(max(math.ceil(len(self.labeled_indices) / self.labeled_per_batch), 1))
        if self.epoch_mode == "pseudo":
            if self.pseudo_per_batch <= 0:
                raise ValueError("source-balanced epoch_mode='pseudo' requires pseudo_per_batch > 0")
            return int(max(math.ceil(len(self.pseudo_indices) / self.pseudo_per_batch), 1))
        if self.epoch_mode == "max_source":
            labeled_batches = (
                math.ceil(len(self.labeled_indices) / self.labeled_per_batch)
                if self.labeled_per_batch > 0
                else 0
            )
            pseudo_batches = (
                math.ceil(len(self.pseudo_indices) / self.pseudo_per_batch)
                if self.pseudo_per_batch > 0
                else 0
            )
            return int(max(labeled_batches, pseudo_batches, 1))
        raise ValueError(
            "source-balanced epoch_mode must be one of: dataset, labeled, pseudo, max_source"
        )

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    @staticmethod
    def _reshuffle(pool, rng):
        pool = list(pool)
        rng.shuffle(pool)
        return pool

    def _take(self, pool, position, count, rng):
        if count <= 0:
            return [], pool, position

        selected = []
        while len(selected) < count:
            if position >= len(pool):
                pool = self._reshuffle(pool, rng)
                position = 0
            take_n = min(count - len(selected), len(pool) - position)
            selected.extend(pool[position:position + take_n])
            position += take_n
        return selected, pool, position

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1000003)
        labeled_pool = self._reshuffle(self.labeled_indices, rng)
        pseudo_pool = self._reshuffle(self.pseudo_indices, rng)
        labeled_pos = 0
        pseudo_pos = 0

        for batch_idx in range(self.num_batches):
            labeled, labeled_pool, labeled_pos = self._take(
                labeled_pool,
                labeled_pos,
                self.labeled_per_batch,
                rng,
            )
            pseudo, pseudo_pool, pseudo_pos = self._take(
                pseudo_pool,
                pseudo_pos,
                self.pseudo_per_batch,
                rng,
            )
            batch = labeled + pseudo
            rng.shuffle(batch)
            if batch_idx % self.num_replicas == self.rank:
                yield batch

    def __len__(self):
        return (self.num_batches + self.num_replicas - 1 - self.rank) // self.num_replicas


class SAM3TrainerNative:
    def __init__(self, config_path=None, config=None, multi_gpu=False):
        if config is not None:
            self.config = config
        elif config_path is not None:
            self.config = load_training_config(config_path)
        else:
            raise ValueError("Either config_path or config must be provided")

        # Multi-GPU setup
        self.multi_gpu = multi_gpu
        self.local_rank = 0
        self.world_size = 1

        if self.multi_gpu:
            self.local_rank = setup_distributed()
            self.world_size = get_world_size()
            self.device = torch.device(f"cuda:{self.local_rank}")
            print_rank0(f"Multi-GPU training enabled with {self.world_size} GPUs")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._configure_mixed_precision()

        # Build Model
        print_rank0("Building SAM3 model...")
        model_cfg = self.config.get("model", {})
        checkpoint_path = model_cfg.get("checkpoint_path")
        if checkpoint_path:
            checkpoint_path = Path(checkpoint_path).expanduser()
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint_path}")
            checkpoint_path = str(checkpoint_path)
            print_rank0(f"Loading SAM3 checkpoint from: {checkpoint_path}")
        load_from_hf = bool(model_cfg.get("load_from_HF", True))
        self.model = build_sam3_image_model(
            device=self.device.type,
            compile=False,
            checkpoint_path=checkpoint_path,
            load_from_HF=load_from_hf,
            bpe_path="sam3/assets/bpe_simple_vocab_16e6.txt.gz",
            eval_mode=False
        )

        # Apply LoRA
        print_rank0("Applying LoRA...")
        lora_cfg = self.config["lora"]
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
            train_segmentation_head=bool(lora_cfg.get("train_segmentation_head", False)),
        )
        self.model = apply_lora_to_model(self.model, lora_config)

        init_lora_weights = model_cfg.get("init_lora_weights")
        if init_lora_weights:
            init_lora_weights = Path(init_lora_weights).expanduser()
            if not init_lora_weights.exists():
                raise FileNotFoundError(f"Initial LoRA weights not found: {init_lora_weights}")
            print_rank0(f"Loading initial LoRA weights from: {init_lora_weights}")
            load_lora_weights(self.model, str(init_lora_weights))

        stats = count_parameters(self.model)
        print_rank0(
            "Parameters | "
            f"total={stats['total_parameters']:,} | "
            f"updated={stats['trainable_parameters']:,} | "
            f"updated_ratio={stats['trainable_percentage']:.2f}%"
        )

        self.model.to(self.device)

        # Wrap model with DDP if multi-GPU
        if self.multi_gpu:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                # The full segmentation head contains auxiliary modules such
                # as semantic_seg_head that are not part of the current loss.
                # Once the head is trainable, DDP must account for those
                # unused parameters instead of waiting for their reductions.
                find_unused_parameters=bool(lora_config.train_segmentation_head),
            )
            print_rank0(f"Model wrapped with DistributedDataParallel")

        # Store reference to unwrapped model for accessing custom methods
        self._unwrapped_model = self.model.module if self.multi_gpu else self.model
        seed_everything(int(self.config["training"].get("seed", 42)) + self.local_rank)

        # Optimizer.  The complete image segmentation head is optionally
        # unfrozen (see lora.train_segmentation_head).  Keep it in its own
        # parameter group so the pretrained mask head can adapt without being
        # driven by the larger LoRA learning rate.
        base_lr = float(self.config["training"]["learning_rate"])
        mask_head_lr = float(
            self.config["training"].get(
                "segmentation_head_learning_rate",
                base_lr * 0.25,
            )
        )
        trainable_named_params = [
            (name, parameter)
            for name, parameter in self._unwrapped_model.named_parameters()
            if parameter.requires_grad
        ]
        mask_head_params = [
            parameter
            for name, parameter in trainable_named_params
            if name == "segmentation_head" or name.startswith("segmentation_head.")
        ]
        mask_head_param_ids = {id(parameter) for parameter in mask_head_params}
        other_params = [
            parameter
            for _, parameter in trainable_named_params
            if id(parameter) not in mask_head_param_ids
        ]
        optimizer_groups = []
        if other_params:
            optimizer_groups.append({"params": other_params, "lr": base_lr})
        if mask_head_params:
            optimizer_groups.append({"params": mask_head_params, "lr": mask_head_lr})
        if not optimizer_groups:
            raise RuntimeError("No trainable parameters found after applying LoRA configuration")
        self.optimizer = AdamW(
            optimizer_groups,
            weight_decay=self.config["training"]["weight_decay"],
        )
        self.base_learning_rate = base_lr
        self.segmentation_head_learning_rate = mask_head_lr
        if mask_head_params:
            print_rank0(
                "Trainable mask head: full segmentation_head | "
                f"params={sum(p.numel() for p in mask_head_params):,} | "
                f"lr={mask_head_lr:.2e} (base adaptation lr={base_lr:.2e})"
            )
        
        # Matcher & Loss
        self.matcher = BinaryHungarianMatcherV2(
            cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, focal=True
        )

        # Create loss functions with correct weights (from original SAM3 training config)
        # Note: These weights are for mask-based training
        loss_fns = [
            Boxes(weight_dict={
                "loss_bbox": 5.0,
                "loss_giou": 2.0
            }),
            IABCEMdetr(
                pos_weight=10.0,
                weight_dict={
                    "loss_ce": 20.0,
                    "presence_loss": 20.0
                },
                pos_focal=False,
                alpha=0.25,
                gamma=2,
                use_presence=True,
                pad_n_queries=200,
            ),
            MasksWithValidRegions(
                weight_dict={
                    "loss_mask": 200.0,  # Much higher weight for mask loss!
                    "loss_dice": 10.0
                },
                focal_alpha=0.25,
                focal_gamma=2.0,
                compute_aux=False
            )
        ]

        # Create one-to-many matcher for auxiliary outputs
        o2m_matcher = BinaryOneToManyMatcher(
            alpha=0.3,
            threshold=0.4,
            topk=4
        )

        # Use Sam3LossWrapper for proper loss computation
        self.loss_wrapper = Sam3LossWrapper(
            loss_fns_find=loss_fns,
            matcher=self.matcher,
            o2m_matcher=o2m_matcher,
            o2m_weight=2.0,
            use_o2m_matcher_on_o2m_aux=False,
            normalization="local",  # Use local normalization (no distributed training)
            normalize_by_valid_object_num=False,
        )
        # Match V1 validation: train with the full SAM3 objective, but select
        # checkpoints using only the unweighted soft mask Dice loss.
        self.val_loss_wrapper = Sam3LossWrapper(
            loss_fns_find=[
                MasksWithValidRegions(
                    weight_dict={"loss_dice": 1.0},
                    focal_alpha=0.25,
                    focal_gamma=2.0,
                    compute_aux=False,
                )
            ],
            matcher=self.matcher,
            o2m_matcher=o2m_matcher,
            o2m_weight=0.0,
            use_o2m_matcher_on_o2m_aux=False,
            normalization="local",
            normalize_by_valid_object_num=False,
        )
        ema_cfg = self.config["training"].get("ema", {})
        self.ema_enabled = bool(ema_cfg.get("enabled", False))
        self.ema_alpha = float(ema_cfg.get("alpha", 0.99))
        self.ema_state = None
        if self.ema_enabled:
            self.ema_state = self._init_ema_state()
            print_rank0(
                "EMA enabled for trainable adaptation params: "
                f"alpha={self.ema_alpha}"
            )

    def _configure_mixed_precision(self):
        """Configure AMP from training.mixed_precision without changing parameter dtype."""
        precision = str(self.config.get("training", {}).get("mixed_precision", "fp32")).lower()
        disabled_values = {"", "none", "no", "false", "off", "fp32", "float32"}
        bf16_values = {"bf16", "bfloat16"}
        fp16_values = {"fp16", "float16", "half"}

        self.mixed_precision = precision
        self.amp_enabled = False
        self.amp_dtype = None
        self.grad_scaler = None

        if precision in disabled_values:
            print_rank0(f"Mixed precision: disabled (requested={precision})")
            return

        if self.device.type != "cuda":
            print_rank0(
                f"Mixed precision requested as '{precision}', but device is {self.device}; "
                "AMP disabled."
            )
            return

        if precision in bf16_values:
            if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "training.mixed_precision='bf16' was requested, but this CUDA device "
                    "does not report BF16 support. Use fp16 or fp32 on this GPU."
                )
            self.amp_enabled = True
            self.amp_dtype = torch.bfloat16
        elif precision in fp16_values:
            self.amp_enabled = True
            self.amp_dtype = torch.float16
            self.grad_scaler = torch.cuda.amp.GradScaler()
        else:
            raise ValueError(
                f"Unsupported training.mixed_precision='{precision}'. "
                "Use one of: bf16, fp16, fp32/none."
            )

        dtype_name = "bf16" if self.amp_dtype is torch.bfloat16 else "fp16"
        scaler_state = "enabled" if self.grad_scaler is not None else "not used"
        print_rank0(
            f"Mixed precision: enabled | dtype={dtype_name} | "
            f"parameters remain fp32 | grad_scaler={scaler_state}"
        )

    def _autocast_context(self):
        if not self.amp_enabled:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    def _gradient_statistics(self):
        """Return global gradient diagnostics for trainable parameters.

        This is deliberately diagnostic-only: it is called after backward and
        before optimizer.step(), and does not clip or otherwise change the
        gradients. Accumulation is done on-device and synchronized once when
        converting the final scalars to Python values.
        """
        squared_norm = torch.zeros((), device=self.device, dtype=torch.float64)
        max_abs = torch.zeros((), device=self.device, dtype=torch.float32)
        all_finite = torch.ones((), device=self.device, dtype=torch.bool)
        tensors_with_grad = 0

        for parameter in self.model.parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            squared_norm += torch.sum(grad * grad, dtype=torch.float64)
            max_abs = torch.maximum(max_abs, grad.abs().max())
            all_finite = all_finite & torch.isfinite(grad).all()
            tensors_with_grad += 1

        return {
            "global_l2_norm": float(torch.sqrt(squared_norm).item()),
            "max_abs_grad": float(max_abs.item()),
            "all_finite": bool(all_finite.item()),
            "tensors_with_grad": tensors_with_grad,
        }

    def _loss_component_gradient_statistics(self, loss_dict):
        """Measure each *weighted* training-loss component without changing grads.

        ``Sam3LossWrapper`` exposes the raw terms in ``loss_dict`` but backprops
        their weighted sum as ``core_loss``.  This method uses ``autograd.grad``
        before the normal ``backward`` call, so it is a pure diagnostic and the
        optimizer sees exactly the same total gradient as it would otherwise.

        A key ending in ``_o2m`` has already been multiplied by the wrapper's
        o2m weight (2.0 in this training setup); the loss weight below is the
        remaining per-loss multiplier used by ``LossWithWeights.reduce_loss``.
        """
        component_weights = {
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_ce": 20.0,
            "presence_loss": 20.0,
            "loss_mask": 200.0,
            "loss_dice": 10.0,
        }
        trainable_params = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        component_stats = {}

        # The wrapper returns a distinct key for the main prediction, every
        # auxiliary decoder prediction, and the O2M branch.  They are all part
        # of one conceptual loss type, so sum them first and differentiate that
        # sum.  This produces six meaningful gradients rather than dozens of
        # per-branch gradients, and keeps diagnostic overhead bounded.
        for base_key, loss_weight in component_weights.items():
            branches = []
            weighted_terms = []
            for loss_key in sorted(loss_dict):
                if not (
                    loss_key == base_key
                    or loss_key.startswith(base_key + "_")
                ):
                    continue
                raw_loss = loss_dict[loss_key]
                if not isinstance(raw_loss, torch.Tensor):
                    continue
                weighted_term = raw_loss * loss_weight
                weighted_terms.append(weighted_term)
                branches.append({
                    "key": loss_key,
                    "raw_loss": float(raw_loss.detach().float().item()),
                    # O2M's factor of 2 has already been applied to its raw key.
                    "weighted_loss": float(weighted_term.detach().float().item()),
                })

            if not weighted_terms:
                continue
            weighted_loss = sum(weighted_terms)
            stats = {
                "base_loss": base_key,
                "raw_loss": sum(branch["raw_loss"] for branch in branches),
                "loss_weight": loss_weight,
                "weighted_loss": float(weighted_loss.detach().float().item()),
                "branches": branches,
            }

            # Zero-valued placeholder losses (e.g. unavailable presence head)
            # have no graph and therefore contribute exactly zero gradient.
            if not weighted_loss.requires_grad:
                stats.update({
                    "global_l2_norm": 0.0,
                    "max_abs_grad": 0.0,
                    "all_finite": True,
                    "tensors_with_grad": 0,
                })
                component_stats[base_key] = stats
                continue

            component_grads = torch.autograd.grad(
                weighted_loss,
                trainable_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            squared_norm = torch.zeros((), device=self.device, dtype=torch.float64)
            max_abs = torch.zeros((), device=self.device, dtype=torch.float32)
            all_finite = torch.ones((), device=self.device, dtype=torch.bool)
            tensors_with_grad = 0
            for grad in component_grads:
                if grad is None:
                    continue
                grad = grad.detach().float()
                squared_norm += torch.sum(grad * grad, dtype=torch.float64)
                max_abs = torch.maximum(max_abs, grad.abs().max())
                all_finite = all_finite & torch.isfinite(grad).all()
                tensors_with_grad += 1

            stats.update({
                "global_l2_norm": float(torch.sqrt(squared_norm).item()),
                "max_abs_grad": float(max_abs.item()),
                "all_finite": bool(all_finite.item()),
                "tensors_with_grad": tensors_with_grad,
            })
            component_stats[base_key] = stats

        return component_stats

    def _build_lr_scheduler(self, total_steps):
        """Build a per-optimizer-step LR scheduler from the training config."""
        training_cfg = self.config["training"]
        scheduler_name = training_cfg.get("lr_scheduler", "constant").lower()
        warmup_steps = int(training_cfg.get("warmup_steps", 0))
        total_steps = max(int(total_steps), 1)
        valid_schedulers = {"cosine", "linear", "constant"}

        if scheduler_name not in valid_schedulers:
            raise ValueError(
                f"Unsupported lr_scheduler '{scheduler_name}'. "
                f"Expected one of: {', '.join(sorted(valid_schedulers))}."
            )

        if warmup_steps >= total_steps:
            print_rank0(
                f"Warning: warmup_steps ({warmup_steps}) >= total_steps ({total_steps}); "
                "LR will only warm up and will not decay."
            )

        def lr_lambda(step):
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)

            if scheduler_name == "constant":
                return 1.0

            decay_steps = max(total_steps - warmup_steps, 1)
            progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)

            if scheduler_name == "cosine":
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            if scheduler_name == "linear":
                return 1.0 - progress

        print_rank0(
            f"Using {scheduler_name} LR scheduler: "
            f"total_steps={total_steps}, warmup_steps={warmup_steps}"
        )
        return LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def _trainable_named_parameters(self):
        return [
            (name, param)
            for name, param in self._unwrapped_model.named_parameters()
            if param.requires_grad
        ]

    def _init_ema_state(self):
        return {
            name: param.detach().clone()
            for name, param in self._trainable_named_parameters()
        }

    @torch.no_grad()
    def _update_ema(self):
        if not self.ema_enabled:
            return
        for name, param in self._trainable_named_parameters():
            self.ema_state[name].mul_(self.ema_alpha).add_(
                param.detach(), alpha=1.0 - self.ema_alpha
            )

    @torch.no_grad()
    def _copy_ema_to_model(self):
        backup = {}
        for name, param in self._trainable_named_parameters():
            backup[name] = param.detach().clone()
            param.data.copy_(self.ema_state[name].to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def _restore_trainable_params(self, backup):
        named_params = dict(self._trainable_named_parameters())
        for name, value in backup.items():
            named_params[name].data.copy_(value.to(device=named_params[name].device, dtype=named_params[name].dtype))

    def _save_ema_lora_weights(self, save_path, verbose=True):
        if not self.ema_enabled:
            return
        ema_state_cpu = {
            name: value.detach().cpu()
            for name, value in self.ema_state.items()
        }
        torch.save(ema_state_cpu, save_path)
        if verbose:
            print(f"Saved EMA adaptation weights to {save_path}")

    def _move_to_device(self, obj, device):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, list):
            return [self._move_to_device(x, device) for x in obj]
        if isinstance(obj, tuple):
            return tuple(self._move_to_device(x, device) for x in obj)
        if isinstance(obj, dict):
            return {k: self._move_to_device(v, device) for k, v in obj.items()}
        if hasattr(obj, "__dataclass_fields__"):
            for field in obj.__dataclass_fields__:
                val = getattr(obj, field)
                setattr(obj, field, self._move_to_device(val, device))
            return obj
        return obj

    def _compute_validation_loss(self, val_loader, desc="Validation"):
        self.model.eval()
        val_loss_sum = 0.0
        val_nonempty_images = 0
        val_empty_images = 0

        with torch.no_grad():
            for batch_idx, batch_dict in enumerate(val_loader, start=1):
                input_batch = batch_dict["input"]
                input_batch = self._move_to_device(input_batch, self.device)

                find_targets = [
                    self._unwrapped_model.back_convert(target)
                    for target in input_batch.find_targets
                ]

                for targets in find_targets:
                    for k, v in targets.items():
                        if isinstance(v, torch.Tensor):
                            targets[k] = v.to(self.device)

                num_boxes = find_targets[0]["num_boxes"]
                nonempty_mask = num_boxes > 0
                valid_image_count = int(nonempty_mask.sum().item())
                batch_image_count = int(num_boxes.numel())
                val_empty_images += batch_image_count - valid_image_count

                if valid_image_count == 0:
                    continue

                with self._autocast_context():
                    outputs_list = self.model(input_batch)

                    with SAM3Output.iteration_mode(
                        outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
                    ) as outputs_iter:
                        for stage_outputs, stage_targets in zip(outputs_iter, find_targets):
                            stage_targets_list = [stage_targets] * len(stage_outputs)
                            for outputs, targets in zip(stage_outputs, stage_targets_list):
                                outputs["indices"] = self.matcher(outputs, targets)
                                if "aux_outputs" in outputs:
                                    for aux_out in outputs["aux_outputs"]:
                                        aux_out["indices"] = self.matcher(aux_out, targets)

                    loss_dict = self.val_loss_wrapper(outputs_list, find_targets)
                    total_loss = loss_dict["loss_dice"]
                val_loss_sum += total_loss.item() * valid_image_count
                val_nonempty_images += valid_image_count

        if self.multi_gpu:
            val_stats_tensor = torch.tensor(
                [val_loss_sum, val_nonempty_images, val_empty_images],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(val_stats_tensor, op=dist.ReduceOp.SUM)
            val_loss_sum = val_stats_tensor[0].item()
            val_nonempty_images = int(val_stats_tensor[1].item())
            val_empty_images = int(val_stats_tensor[2].item())

        if val_nonempty_images == 0:
            raise RuntimeError("Validation set has no non-empty masks; cannot compute validation Dice loss.")

        avg_val_loss = val_loss_sum / val_nonempty_images
        return avg_val_loss, val_nonempty_images, val_empty_images

    def _compute_validation_hard_dice(self, hard_val_loader, hard_cfg, desc="Hard Validation"):
        self.model.eval()
        tta_views = ivd.tta_flip_dims(str(hard_cfg.get("tta", "all-flips")))
        select = str(hard_cfg.get("select", "union"))
        score_threshold = float(hard_cfg.get("score_threshold", 0.3))
        mask_threshold = float(hard_cfg.get("mask_threshold", 0.40))
        nms_iou = float(hard_cfg.get("nms_iou", 0.5))
        max_masks = int(hard_cfg.get("max_masks", 100))

        dice_sum = 0.0
        image_count = 0
        total_intersection = 0
        total_pred_area = 0
        total_gt_area = 0
        empty_pred_images = 0

        with torch.no_grad():
            for batch_dict in hard_val_loader:
                input_batch = ivd.move_to_device(batch_dict["input"], self.device)
                tta_outputs = []
                for _, flip_dims in tta_views:
                    tta_batch = ivd.make_tta_batch(input_batch, flip_dims)
                    with self._autocast_context():
                        outputs = self.model(tta_batch)
                    final_outputs = ivd.extract_final_outputs(outputs)
                    pred_logits_batch = final_outputs["pred_logits"].detach().cpu()
                    pred_masks_batch = ivd.inverse_tta_masks(
                        final_outputs["pred_masks"].detach().cpu(),
                        flip_dims,
                    )
                    tta_outputs.append((pred_logits_batch, pred_masks_batch))

                for batch_idx, meta in enumerate(batch_dict["metas"]):
                    pred_mask, pred_info = ivd.tta_prediction_to_binary_mask(
                        tta_outputs=tta_outputs,
                        batch_idx=batch_idx,
                        original_size=meta["original_size"],
                        select=select,
                        score_threshold=score_threshold,
                        mask_threshold=mask_threshold,
                        nms_iou=nms_iou,
                        max_masks=max_masks,
                        spatial_transform=meta.get("spatial_transform"),
                    )
                    dice, intersection, pred_area, gt_area = ivd.dice_from_masks(
                        pred_mask,
                        meta["gt_mask"],
                    )
                    dice_sum += dice
                    image_count += 1
                    total_intersection += intersection
                    total_pred_area += pred_area
                    total_gt_area += gt_area
                    empty_pred_images += int(pred_info["pred_area"] == 0)

        if self.multi_gpu:
            stats = torch.tensor(
                [
                    dice_sum,
                    image_count,
                    total_intersection,
                    total_pred_area,
                    total_gt_area,
                    empty_pred_images,
                ],
                device=self.device,
                dtype=torch.float64,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            dice_sum = stats[0].item()
            image_count = int(stats[1].item())
            total_intersection = int(stats[2].item())
            total_pred_area = int(stats[3].item())
            total_gt_area = int(stats[4].item())
            empty_pred_images = int(stats[5].item())

        if image_count == 0:
            raise RuntimeError(f"{desc}: no non-empty validation images for hard Dice")

        global_denom = total_pred_area + total_gt_area
        return {
            "mean_dice": float(dice_sum / image_count),
            "global_dice": float(2.0 * total_intersection / global_denom)
            if global_denom
            else math.nan,
            "num_images": int(image_count),
            "empty_pred_images": int(empty_pred_images),
            "total_intersection": int(total_intersection),
            "total_pred_area": int(total_pred_area),
            "total_gt_area": int(total_gt_area),
            "select": select,
            "score_threshold": score_threshold,
            "mask_threshold": mask_threshold,
            "nms_iou": nms_iou,
            "max_masks": max_masks,
            "tta": str(hard_cfg.get("tta", "all-flips")),
            "tta_views": len(tta_views),
        }
        
    def train(self):
        # Get data directory from config (should point to directory containing train/valid folders)
        data_dir = self.config["training"]["data_dir"]
        seed = int(self.config["training"].get("seed", 42))
        rank = get_rank() if self.multi_gpu else 0
        worker_init_fn = make_worker_init_fn(seed, rank)
        train_generator = make_torch_generator(seed + rank)
        val_generator = make_torch_generator(seed + 10000 + rank)
        hard_val_generator = make_torch_generator(seed + 20000 + rank)
        evaluation_cfg = self.config.get("evaluation", {})
        hard_dice_cfg = evaluation_cfg.get("hard_dice", {}) or {}
        if isinstance(hard_dice_cfg, bool):
            hard_dice_cfg = {"enabled": hard_dice_cfg}
        hard_dice_enabled = bool(hard_dice_cfg.get("enabled", True))
        hard_dice_interval = max(int(hard_dice_cfg.get("interval", 5)), 1)

        # Load datasets using COCO format
        print_rank0(f"\nLoading training data from {data_dir}...")
        pseudo_loss_weight = float(self.config["training"].get("pseudo_loss_weight", 1.0))
        image_preprocess = validate_preprocess_mode(
            self.config["training"].get("image_preprocess", "stretch")
        )
        print_rank0(f"Pseudo loss weight: {pseudo_loss_weight}")
        print_rank0(f"Image preprocess: {image_preprocess} -> 1008x1008")
        train_ds = COCOSegmentDataset(
            data_dir=data_dir,
            split="train",
            augmentation_config=self.config["training"].get("augmentation"),
            seed=seed,
            pseudo_loss_weight=pseudo_loss_weight,
            image_preprocess=image_preprocess,
        )

        # Check if validation data exists
        has_validation = False
        val_ds = None

        try:
            print_rank0(f"\nLoading validation data from {data_dir}...")
            val_ds = COCOSegmentDataset(
                data_dir=data_dir,
                split="valid",
                seed=seed,
                image_preprocess=image_preprocess,
            )
            if len(val_ds) > 0:
                has_validation = True
                print_rank0(f"Found validation data: {len(val_ds)} images")
            else:
                print_rank0(f"Validation dataset is empty.")
                val_ds = None
        except Exception as e:
            print_rank0(f"Could not load validation data: {e}")
            val_ds = None

        if not has_validation:
            val_ds = None

        def collate_fn(batch):
            return collate_fn_api(batch, dict_key="input", with_seg_masks=True)

        source_balanced_cfg = self.config["training"].get("source_balanced_batch", {}) or {}
        source_balanced_enabled = bool(source_balanced_cfg.get("enabled", False))

        # Create samplers for distributed training
        train_sampler = None
        val_sampler = None
        train_batch_sampler = None

        if self.multi_gpu:
            if not source_balanced_enabled:
                train_sampler = DistributedSampler(
                    train_ds,
                    num_replicas=self.world_size,
                    rank=get_rank(),
                    shuffle=True,
                    seed=seed,
                )
            if has_validation:
                val_sampler = DistributedSampler(
                    val_ds,
                    num_replicas=self.world_size,
                    rank=get_rank(),
                    shuffle=False,
                    seed=seed,
                )

        if source_balanced_enabled:
            train_batch_sampler = SourceBalancedBatchSampler(
                train_ds,
                labeled_per_batch=source_balanced_cfg.get("labeled_per_batch", 2),
                pseudo_per_batch=source_balanced_cfg.get("pseudo_per_batch", 2),
                seed=seed,
                epoch_mode=source_balanced_cfg.get("epoch_mode", "dataset"),
                epoch_batches=source_balanced_cfg.get("epoch_batches"),
                num_replicas=self.world_size if self.multi_gpu else 1,
                rank=get_rank() if self.multi_gpu else 0,
            )

            if is_main_process():
                print_rank0(
                    "Source-balanced training batches enabled: "
                    f"labeled_per_batch={train_batch_sampler.labeled_per_batch}, "
                    f"pseudo_per_batch={train_batch_sampler.pseudo_per_batch}, "
                    f"batch_size={train_batch_sampler.batch_size}, "
                    f"labeled_images={len(train_batch_sampler.labeled_indices)}, "
                    f"pseudo_images={len(train_batch_sampler.pseudo_indices)}, "
                    f"batches_per_epoch={len(train_batch_sampler)}, "
                    f"epoch_mode={train_batch_sampler.epoch_mode}"
                )

            train_loader = DataLoader(
                train_ds,
                batch_sampler=train_batch_sampler,
                collate_fn=collate_fn,
                num_workers=self.config["training"].get("num_workers", 0),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                generator=train_generator,
            )
        else:
            train_loader = DataLoader(
                train_ds,
                batch_size=self.config["training"]["batch_size"],
                shuffle=(train_sampler is None),  # Only shuffle if not using sampler
                sampler=train_sampler,
                collate_fn=collate_fn,
                num_workers=self.config["training"].get("num_workers", 0),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                generator=train_generator,
            )

        if has_validation:
            val_loader = DataLoader(
                val_ds,
                batch_size=self.config["training"]["batch_size"],
                shuffle=False,
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=self.config["training"].get("num_workers", 0),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                generator=val_generator,
            )
        else:
            val_loader = None

        hard_val_loader = None
        if has_validation and hard_dice_enabled:
            ivd.load_runtime_dependencies()
            hard_val_ds = ivd.ValidDiceDataset(
                val_data_dir=Path(data_dir) / "valid",
                resolution=int(hard_dice_cfg.get("resolution", 1008)),
                prompt=hard_dice_cfg.get("prompt"),
                skip_empty_gt=not bool(hard_dice_cfg.get("include_empty_gt", False)),
                image_preprocess=image_preprocess,
            )
            hard_val_batch_size = int(
                hard_dice_cfg.get("batch_size") or self.config["training"]["batch_size"]
            )
            hard_val_loader = DataLoader(
                hard_val_ds,
                batch_size=hard_val_batch_size,
                shuffle=False,
                collate_fn=ivd.collate_for_inference,
                num_workers=int(
                    hard_dice_cfg.get(
                        "num_workers",
                        self.config["training"].get("num_workers", 0),
                    )
                ),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
                generator=hard_val_generator,
            )
            print_rank0(
                "Hard Dice validation enabled: "
                f"images={len(hard_val_ds)}, "
                f"select={hard_dice_cfg.get('select', 'union')}, "
                f"score_threshold={hard_dice_cfg.get('score_threshold', 0.3)}, "
                f"mask_threshold={hard_dice_cfg.get('mask_threshold', 0.40)}, "
                f"tta={hard_dice_cfg.get('tta', 'all-flips')}, "
                f"image_preprocess={image_preprocess}, "
                f"interval={hard_dice_interval}, "
                f"batch_size={hard_val_batch_size}"
            )

        self.model.train()

        # Weights from a standard SAM config roughly
        weight_dict = {
            "loss_ce": 2.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_mask": 5.0,
            "loss_dice": 5.0
        }

        epochs = self.config["training"]["num_epochs"]
        total_train_steps = epochs * len(train_loader)
        scheduler = self._build_lr_scheduler(total_steps=total_train_steps)
        selection_metric = self.config.get("evaluation", {}).get("selection_metric", "val_loss")
        if selection_metric != "val_loss":
            raise ValueError(
                "train_sam3_lora_native.py currently supports only "
                "evaluation.selection_metric='val_loss' during training. "
                "Use validate_sam3_lora.py after training for full IoU/mAP/cgF1 metrics."
        )
        best_raw_val_loss = float('inf')
        best_ema_val_loss = float('inf')
        best_raw_hard_dice = -float('inf')
        best_ema_hard_dice = -float('inf')
        print_rank0(f"Starting training for {epochs} epochs...")
        checkpoint_selection_desc = (
            "raw and EMA checkpoints are selected independently"
            if self.ema_enabled
            else "raw checkpoints are selected"
        )
        print_rank0(
            f"Checkpoint selection metric: {selection_metric} (mask Dice loss, V1-style); "
            f"{checkpoint_selection_desc} (lower is better)"
        )
        if hard_val_loader is not None:
            print_rank0(
                "Additional checkpoint selection metric: hard mean Dice "
                "(same postprocess path as infer_valid_dice.py; higher is better; "
                f"epoch 1 + every {hard_dice_interval} epochs + final epoch)"
            )

        if has_validation:
            print_rank0(f"Training samples: {len(train_ds)}, Validation samples: {len(val_ds)}")
        else:
            print_rank0(f"Training samples: {len(train_ds)}")
            print_rank0("⚠️  No validation data found - training without validation")

        if train_batch_sampler is not None:
            global_batch_size = train_batch_sampler.batch_size * (self.world_size if self.multi_gpu else 1)
            print_rank0(
                "Effective training batch size: "
                f"{train_batch_sampler.batch_size} x {self.world_size if self.multi_gpu else 1} = "
                f"{global_batch_size} "
                f"({train_batch_sampler.labeled_per_batch} labeled + "
                f"{train_batch_sampler.pseudo_per_batch} pseudo per rank)"
            )
        elif self.multi_gpu:
            print_rank0(f"Effective batch size: {self.config['training']['batch_size']} x {self.world_size} = {self.config['training']['batch_size'] * self.world_size}")

        # Create output directory
        out_dir = Path(self.config["output"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        log_gradient_norms = bool(
            self.config["training"].get("log_gradient_norms", False)
        )
        log_loss_component_gradients = bool(
            self.config["training"].get("log_loss_component_gradients", False)
        )
        loss_component_grad_interval = max(
            1,
            int(self.config["training"].get("loss_component_grad_interval", 10)),
        )
        configured_max_grad_norm = self.config["training"].get("max_grad_norm")
        max_grad_norm = (
            float(configured_max_grad_norm)
            if configured_max_grad_norm is not None
            and float(configured_max_grad_norm) > 0.0
            else None
        )
        optimizer_parameters = [
            parameter
            for parameter_group in self.optimizer.param_groups
            for parameter in parameter_group["params"]
        ]
        grad_log_handle = None
        component_grad_log_handle = None
        global_update_step = 0
        if max_grad_norm is None:
            print_rank0("Global gradient clipping: disabled")
        else:
            print_rank0(f"Global gradient clipping: L2 max_norm={max_grad_norm}")
        if log_gradient_norms and is_main_process():
            grad_log_path = out_dir / "grad_norm_stats.jsonl"
            grad_log_handle = open(grad_log_path, "w")
            print_rank0(f"Gradient-norm logging enabled: {grad_log_path}")
        if log_loss_component_gradients and is_main_process():
            component_grad_log_path = out_dir / "loss_component_grad_stats.jsonl"
            component_grad_log_handle = open(component_grad_log_path, "w")
            print_rank0(
                "Loss-component gradient logging enabled "
                f"(every {loss_component_grad_interval} updates): "
                f"{component_grad_log_path}"
            )

        for epoch in range(epochs):
            train_ds.set_epoch(epoch)
            # Set epoch for distributed sampler (required for proper shuffling)
            if self.multi_gpu and train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if train_batch_sampler is not None:
                train_batch_sampler.set_epoch(epoch)

            # Track training losses for this epoch
            train_losses = []

            for step_idx, batch_dict in enumerate(train_loader, start=1):
                input_batch = batch_dict["input"]

                # Move to device
                input_batch = self._move_to_device(input_batch, self.device)

                # Prepare targets for loss
                # input_batch.find_targets is a list of BatchedFindTarget (one per stage)
                find_targets = [self._unwrapped_model.back_convert(target) for target in input_batch.find_targets]

                # Move targets to device
                for targets in find_targets:
                    for k, v in targets.items():
                        if isinstance(v, torch.Tensor):
                            targets[k] = v.to(self.device)

                with self._autocast_context():
                    # Forward pass
                    # outputs_list is SAM3Output, we need to pass the whole thing to loss_wrapper
                    outputs_list = self.model(input_batch)

                    # Add matcher indices to outputs (required by Sam3LossWrapper)
                    # Use SAM3Output.iteration_mode to properly iterate over outputs
                    with SAM3Output.iteration_mode(
                        outputs_list, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
                    ) as outputs_iter:
                        for stage_outputs, stage_targets in zip(outputs_iter, find_targets):
                            # stage_targets is a single target dict, replicate for all steps
                            stage_targets_list = [stage_targets] * len(stage_outputs)
                            for outputs, targets in zip(stage_outputs, stage_targets_list):
                                # Compute indices for main output
                                outputs["indices"] = self.matcher(outputs, targets)

                                # Also add indices to auxiliary outputs if they exist
                                if "aux_outputs" in outputs:
                                    for aux_out in outputs["aux_outputs"]:
                                        aux_out["indices"] = self.matcher(aux_out, targets)

                    # Compute loss using Sam3LossWrapper
                    # This handles num_boxes calculation and proper weighting
                    loss_dict = self.loss_wrapper(outputs_list, find_targets)

                    # Extract total loss
                    total_loss = loss_dict[CORE_LOSS_KEY]

                next_update_step = global_update_step + 1
                should_log_component_gradients = (
                    log_loss_component_gradients
                    and (
                        next_update_step == 1
                        or next_update_step % loss_component_grad_interval == 0
                    )
                )

                # Backward
                self.optimizer.zero_grad(set_to_none=True)
                component_grad_stats = None
                if should_log_component_gradients and is_main_process():
                    component_grad_stats = self._loss_component_gradient_statistics(
                        loss_dict
                    )
                if self.grad_scaler is not None:
                    self.grad_scaler.scale(total_loss).backward()
                    if max_grad_norm is not None or log_gradient_norms:
                        # GradScaler keeps scaled gradients until unscale_ is
                        # called; clip/log the true gradient rather than the
                        # implementation-dependent scaled value.
                        self.grad_scaler.unscale_(self.optimizer)
                else:
                    total_loss.backward()

                # Keep the diagnostic's historical global_l2_norm as the
                # pre-clip value, then apply the configured global L2 clip.
                # For bf16 there is no GradScaler, so this directly operates
                # on the fp32 parameter gradients produced by backward().
                pre_clip_grad_stats = (
                    self._gradient_statistics()
                    if log_gradient_norms and is_main_process()
                    else None
                )
                clip_total_norm = None
                if max_grad_norm is not None:
                    clip_total_norm = torch.nn.utils.clip_grad_norm_(
                        optimizer_parameters,
                        max_norm=max_grad_norm,
                        norm_type=2.0,
                        error_if_nonfinite=False,
                    )

                global_update_step = next_update_step
                if log_gradient_norms and is_main_process():
                    post_clip_grad_stats = self._gradient_statistics()
                    pre_clip_norm = pre_clip_grad_stats["global_l2_norm"]
                    clip_scale = (
                        min(1.0, max_grad_norm / max(pre_clip_norm, 1e-12))
                        if max_grad_norm is not None
                        else 1.0
                    )
                    grad_log_handle.write(json.dumps({
                        "epoch": epoch + 1,
                        "batch_in_epoch": step_idx,
                        "optimizer_step": global_update_step,
                        "loss": float(total_loss.detach().item()),
                        "lr_before_step": float(self.optimizer.param_groups[0]["lr"]),
                        # Backward-compatible names: these remain pre-clip.
                        **pre_clip_grad_stats,
                        "max_grad_norm": max_grad_norm,
                        "clip_total_norm": (
                            float(clip_total_norm.item())
                            if clip_total_norm is not None
                            else None
                        ),
                        "clip_scale": clip_scale,
                        "was_clipped": (
                            pre_clip_norm > max_grad_norm
                            if max_grad_norm is not None
                            else False
                        ),
                        "post_clip_global_l2_norm": post_clip_grad_stats[
                            "global_l2_norm"
                        ],
                        "post_clip_max_abs_grad": post_clip_grad_stats[
                            "max_abs_grad"
                        ],
                    }) + "\n")
                    grad_log_handle.flush()
                if component_grad_stats is not None:
                    weighted_component_loss_sum = sum(
                        component["weighted_loss"]
                        for component in component_grad_stats.values()
                    )
                    component_grad_log_handle.write(json.dumps({
                        "epoch": epoch + 1,
                        "batch_in_epoch": step_idx,
                        "optimizer_step": global_update_step,
                        "core_loss": float(total_loss.detach().item()),
                        "weighted_component_loss_sum": weighted_component_loss_sum,
                        "unattributed_core_loss": (
                            float(total_loss.detach().item())
                            - weighted_component_loss_sum
                        ),
                        "lr_before_step": float(self.optimizer.param_groups[0]["lr"]),
                        "components": component_grad_stats,
                    }) + "\n")
                    component_grad_log_handle.flush()

                if self.grad_scaler is not None:
                    self.grad_scaler.step(self.optimizer)
                    self.grad_scaler.update()
                else:
                    self.optimizer.step()
                scheduler.step()
                self._update_ema()

                # Track training loss
                train_losses.append(total_loss.item())

            # Calculate average training loss for this epoch
            avg_train_loss = sum(train_losses) / len(train_losses) if train_losses else 0.0
            should_run_hard_dice = (
                hard_val_loader is not None
                and (
                    epoch == 0
                    or epoch == epochs - 1
                    or ((epoch + 1) % hard_dice_interval == 0)
                )
            )

            # Validation loss is the checkpoint selection metric during training.
            if has_validation and val_loader is not None:
                raw_val_loss, val_nonempty_images, val_empty_images = self._compute_validation_loss(
                    val_loader,
                    desc="Raw Validation",
                )
                raw_is_best = raw_val_loss < best_raw_val_loss
                if raw_is_best:
                    best_raw_val_loss = raw_val_loss

                raw_hard_metrics = None
                raw_hard_is_best = False
                if should_run_hard_dice:
                    raw_hard_metrics = self._compute_validation_hard_dice(
                        hard_val_loader,
                        hard_dice_cfg,
                        desc="Raw Hard Validation",
                    )
                    raw_hard_is_best = raw_hard_metrics["mean_dice"] > best_raw_hard_dice
                    if raw_hard_is_best:
                        best_raw_hard_dice = raw_hard_metrics["mean_dice"]

                ema_val_loss = None
                ema_is_best = False
                ema_hard_metrics = None
                ema_hard_is_best = False
                if self.ema_enabled:
                    backup = self._copy_ema_to_model()

                    try:
                        ema_val_loss, _, _ = self._compute_validation_loss(
                            val_loader,
                            desc="EMA Validation",
                        )
                        if should_run_hard_dice:
                            ema_hard_metrics = self._compute_validation_hard_dice(
                                hard_val_loader,
                                hard_dice_cfg,
                                desc="EMA Hard Validation",
                            )
                    finally:
                        if backup is not None:
                            self._restore_trainable_params(backup)

                    ema_is_best = ema_val_loss < best_ema_val_loss
                    if ema_is_best:
                        best_ema_val_loss = ema_val_loss
                    if ema_hard_metrics is not None:
                        ema_hard_is_best = ema_hard_metrics["mean_dice"] > best_ema_hard_dice
                        if ema_hard_is_best:
                            best_ema_hard_dice = ema_hard_metrics["mean_dice"]

                # Save models based on validation loss (only on rank 0)
                if is_main_process():
                    # Get underlying model from DDP wrapper
                    model_to_save = self.model.module if self.multi_gpu else self.model
                    save_lora_weights(model_to_save, str(out_dir / "last_lora_weights.pt"), verbose=False)
                    if self.ema_enabled:
                        self._save_ema_lora_weights(str(out_dir / "last_ema_lora_weights.pt"), verbose=False)

                    if raw_is_best:
                        save_lora_weights(model_to_save, str(out_dir / "best_lora_weights.pt"), verbose=False)
                    if self.ema_enabled and ema_is_best:
                        self._save_ema_lora_weights(str(out_dir / "best_ema_lora_weights.pt"), verbose=False)
                    if raw_hard_is_best:
                        save_lora_weights(
                            model_to_save,
                            str(out_dir / "best_hard_lora_weights.pt"),
                            verbose=False,
                        )
                    if self.ema_enabled and ema_hard_is_best:
                        self._save_ema_lora_weights(
                            str(out_dir / "best_hard_ema_lora_weights.pt"),
                            verbose=False,
                        )

                raw_hard_text = (
                    f"{raw_hard_metrics['mean_dice']:.4f}"
                    if raw_hard_metrics is not None
                    else "n/a"
                )
                ema_hard_text = (
                    f"{ema_hard_metrics['mean_dice']:.4f}"
                    if ema_hard_metrics is not None
                    else "n/a"
                )

                if self.ema_enabled:
                    print_rank0(
                        f"\nEpoch {epoch+1}/{epochs} - "
                        f"Train Loss: {avg_train_loss:.6f}, "
                        f"Raw Val Dice Loss: {raw_val_loss:.6f}, "
                        f"EMA Val Dice Loss: {ema_val_loss:.6f}, "
                        f"Raw Hard Dice: {raw_hard_text}, "
                        f"EMA Hard Dice: {ema_hard_text}, "
                        f"Val Non-empty: {val_nonempty_images}, "
                        f"Skipped Empty: {val_empty_images}, "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}, "
                        f"Raw Best: {'yes' if raw_is_best else 'no'}, "
                        f"EMA Best: {'yes' if ema_is_best else 'no'}, "
                        f"Raw Hard Best: {'yes' if raw_hard_is_best else 'no'}, "
                        f"EMA Hard Best: {'yes' if ema_hard_is_best else 'no'}"
                    )
                else:
                    print_rank0(
                        f"\nEpoch {epoch+1}/{epochs} - "
                        f"Train Loss: {avg_train_loss:.6f}, "
                        f"Val Dice Loss: {raw_val_loss:.6f}, "
                        f"Hard Dice: {raw_hard_text}, "
                        f"Val Non-empty: {val_nonempty_images}, "
                        f"Skipped Empty: {val_empty_images}, "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}, "
                        f"Best: {'yes' if raw_is_best else 'no'}, "
                        f"Hard Best: {'yes' if raw_hard_is_best else 'no'}"
                    )

                if is_main_process():
                    # Log to file
                    with open(out_dir / "val_stats.json", "a") as f:
                        f.write(json.dumps({
                            "epoch": epoch + 1,
                            "train_loss": avg_train_loss,
                            "val_loss": ema_val_loss if self.ema_enabled else raw_val_loss,
                            "val_loss_name": "loss_dice",
                            "val_soft_dice": (
                                1.0 - ema_val_loss if self.ema_enabled else 1.0 - raw_val_loss
                            ),
                            "raw_val_loss": raw_val_loss,
                            "raw_val_soft_dice": 1.0 - raw_val_loss,
                            "ema_val_loss": ema_val_loss,
                            "ema_val_soft_dice": 1.0 - ema_val_loss if ema_val_loss is not None else None,
                            "raw_val_hard_mean_dice": (
                                raw_hard_metrics["mean_dice"]
                                if raw_hard_metrics is not None
                                else None
                            ),
                            "raw_val_hard_global_dice": (
                                raw_hard_metrics["global_dice"]
                                if raw_hard_metrics is not None
                                else None
                            ),
                            "ema_val_hard_mean_dice": (
                                ema_hard_metrics["mean_dice"]
                                if ema_hard_metrics is not None
                                else None
                            ),
                            "ema_val_hard_global_dice": (
                                ema_hard_metrics["global_dice"]
                                if ema_hard_metrics is not None
                                else None
                            ),
                            "raw_hard_is_best": raw_hard_is_best,
                            "ema_hard_is_best": (
                                ema_hard_is_best if self.ema_enabled else None
                            ),
                            "best_raw_hard_dice": (
                                best_raw_hard_dice
                                if best_raw_hard_dice > -float("inf")
                                else None
                            ),
                            "best_ema_hard_dice": (
                                best_ema_hard_dice
                                if best_ema_hard_dice > -float("inf")
                                else None
                            ),
                            "hard_dice_postprocess": (
                                {
                                    "select": raw_hard_metrics["select"],
                                    "score_threshold": raw_hard_metrics["score_threshold"],
                                    "mask_threshold": raw_hard_metrics["mask_threshold"],
                                    "nms_iou": raw_hard_metrics["nms_iou"],
                                    "max_masks": raw_hard_metrics["max_masks"],
                                    "tta": raw_hard_metrics["tta"],
                                    "tta_views": raw_hard_metrics["tta_views"],
                                    "num_images": raw_hard_metrics["num_images"],
                                }
                                if raw_hard_metrics is not None
                                else None
                            ),
                            "val_nonempty_images": val_nonempty_images,
                            "val_skipped_empty_images": val_empty_images,
                            "raw_is_best": raw_is_best,
                            "ema_is_best": ema_is_best if self.ema_enabled else None,
                            "best_raw_val_loss": best_raw_val_loss,
                            "best_ema_val_loss": best_ema_val_loss if self.ema_enabled else None,
                            "validated_model": "raw+ema" if self.ema_enabled else "raw",
                            "lr": scheduler.get_last_lr()[0],
                        }) + "\n")

                torch.cuda.empty_cache()

                # Back to training mode
                self.model.train()
            else:
                print_rank0(
                    f"\nEpoch {epoch+1}/{epochs} - "
                    f"Train Loss: {avg_train_loss:.6f}, "
                    f"LR: {scheduler.get_last_lr()[0]:.2e}"
                )

                # No validation - just save model each epoch (only on rank 0)
                if is_main_process():
                    model_to_save = self.model.module if self.multi_gpu else self.model
                    save_lora_weights(model_to_save, str(out_dir / "last_lora_weights.pt"), verbose=False)
                    if self.ema_enabled:
                        self._save_ema_lora_weights(str(out_dir / "last_ema_lora_weights.pt"), verbose=False)

        # Synchronize before final save
        if grad_log_handle is not None:
            grad_log_handle.close()
        if component_grad_log_handle is not None:
            component_grad_log_handle.close()

        if self.multi_gpu:
            dist.barrier()

        # Final save (only on rank 0)
        if is_main_process():
            if has_validation:
                print(f"\n{'='*80}")
                print(f"✅ Training complete!")
                print(f"{'='*80}")
                if self.ema_enabled:
                    print(f"Best raw validation Dice loss: {best_raw_val_loss:.6f}")
                    print(f"Best EMA validation Dice loss: {best_ema_val_loss:.6f}")
                else:
                    print(f"Best validation Dice loss: {best_raw_val_loss:.6f}")
                if hard_val_loader is not None:
                    print(f"Best raw hard mean Dice: {best_raw_hard_dice:.6f}")
                    if self.ema_enabled:
                        print(f"Best EMA hard mean Dice: {best_ema_hard_dice:.6f}")
                print(f"\nModels saved to {out_dir}:")
                if self.ema_enabled:
                    print(f"  - best_lora_weights.pt (best raw validation Dice loss)")
                else:
                    print(f"  - best_lora_weights.pt (best validation Dice loss)")
                print(f"  - last_lora_weights.pt (last epoch)")
                if hard_val_loader is not None:
                    print(f"  - best_hard_lora_weights.pt (best raw hard mean Dice)")
                if self.ema_enabled:
                    print(f"  - best_ema_lora_weights.pt (best EMA validation Dice loss)")
                    print(f"  - last_ema_lora_weights.pt (last EMA)")
                    if hard_val_loader is not None:
                        print(f"  - best_hard_ema_lora_weights.pt (best EMA hard mean Dice)")
                print(f"\n📊 To compute full metrics (mAP, cgF1) with NMS:")
                print(f"   python validate_sam3_lora.py \\")
                print(f"     --config <config_path> \\")
                best_weights = "best_ema_lora_weights.pt" if self.ema_enabled else "best_lora_weights.pt"
                print(f"     --weights {out_dir}/{best_weights} \\")
                print(f"     --val_data_dir <data_dir>/valid")
                print(f"{'='*80}")
            else:
                # If no validation, copy last to best
                import shutil
                last_path = out_dir / "last_lora_weights.pt"
                best_path = out_dir / "best_lora_weights.pt"
                if last_path.exists():
                    shutil.copy(last_path, best_path)
                if self.ema_enabled:
                    last_ema_path = out_dir / "last_ema_lora_weights.pt"
                    best_ema_path = out_dir / "best_ema_lora_weights.pt"
                    if last_ema_path.exists():
                        shutil.copy(last_ema_path, best_ema_path)

                print(f"\n{'='*80}")
                print(f"✅ Training complete!")
                print(f"{'='*80}")
                print(f"\nModels saved to {out_dir}:")
                print(f"  - best_lora_weights.pt (copy of last epoch)")
                print(f"  - last_lora_weights.pt (last epoch)")
                if self.ema_enabled:
                    print(f"  - best_ema_lora_weights.pt (copy of last EMA)")
                    print(f"  - last_ema_lora_weights.pt (last EMA)")
                print(f"\nℹ️  No validation data - consider adding data/valid/ for better model selection")
                print(f"{'='*80}")

        # Cleanup distributed training
        if self.multi_gpu:
            cleanup_distributed()

def launch_distributed_training(args):
    """Launch training with multiple GPUs using torchrun subprocess."""
    import subprocess
    import sys

    devices = args.device
    num_gpus = len(devices)
    device_str = ",".join(map(str, devices))

    print(f"Launching distributed training on GPUs: {devices}")
    print(f"Number of processes: {num_gpus}")

    # Build the command
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        "--master_port", str(args.master_port),
        sys.argv[0],  # This script
        "--config", args.config,
        "--device", *map(str, devices),
        "--_launched_by_torchrun"  # Internal flag to indicate we're in subprocess
    ]
    cmd.extend(cli_override_args(args))

    # Set environment variable for visible devices
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device_str
    launch_config = load_training_config(args.config)
    launch_training_cfg = launch_config.get("training", {})
    launch_det_cfg = launch_training_cfg.get("deterministic", {})
    launch_seed = int(args.seed if args.seed is not None else launch_training_cfg.get("seed", 42))
    env["PYTHONHASHSEED"] = str(launch_seed)
    env["CUBLAS_WORKSPACE_CONFIG"] = str(
        launch_det_cfg.get("cublas_workspace_config", env.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8"))
    )

    # Run the subprocess
    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SAM3 with LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single GPU (default GPU 0):
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml

  Single GPU (specific GPU):
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml --device 1

  Multi-GPU (GPUs 0 and 1):
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml --device 0 1

  Multi-GPU (GPUs 0, 2, 3):
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml --device 0 2 3

  Multi-GPU (all 4 GPUs):
    python train_sam3_lora_native.py --config configs/full_lora_config.yaml --device 0 1 2 3
        """
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/full_lora_config.yaml",
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--device",
        type=int,
        nargs="+",
        default=[0],
        help="GPU device ID(s) to use. Single value for single GPU, multiple values for multi-GPU. "
             "Example: --device 0 (single GPU), --device 0 1 2 (3 GPUs)"
    )
    parser.add_argument(
        "--master_port",
        type=int,
        default=29500,
        help="Master port for distributed training (default: 29500)"
    )
    parser.add_argument("--lr", type=float, default=None, help="Override training.learning_rate")
    parser.add_argument("--rank", type=int, default=None, help="Override lora.rank")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override lora.alpha")
    parser.add_argument("--lora-dropout", type=float, default=None, help="Override lora.dropout")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training.batch_size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override training.num_workers")
    parser.add_argument("--data-dir", type=str, default=None, help="Override training.data_dir")
    parser.add_argument(
        "--image-preprocess",
        choices=PREPROCESS_MODES,
        default=None,
        help="Override training.image_preprocess; SAM3 still receives a square 1008x1008 tensor.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training.num_epochs")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Override training.warmup_steps")
    parser.add_argument("--seed", type=int, default=None, help="Override training.seed")
    parser.add_argument(
        "--lr-scheduler",
        choices=["cosine", "linear", "constant"],
        default=None,
        help="Override training.lr_scheduler",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override output.output_dir")
    parser.add_argument(
        "--init-lora-weights",
        type=str,
        default=None,
        help="Initialize trainable LoRA weights from an existing LoRA .pt file before fine-tuning",
    )
    parser.add_argument("--ema-alpha", type=float, default=None, help="Override training.ema.alpha")
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA for this run")
    parser.add_argument("--no-aug", action="store_true", help="Disable training augmentation for this run")
    parser.add_argument(
        "--pseudo-loss-weight",
        type=float,
        default=None,
        help="Loss multiplier for pseudo-labeled images/objects; labeled data keeps weight 1.0",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help=(
            "Override training.max_grad_norm. A positive value enables global "
            "L2 gradient clipping immediately before optimizer.step(); set 0 to disable."
        ),
    )
    parser.add_argument(
        "--segmentation-head-lr",
        type=float,
        default=None,
        help=(
            "Override training.segmentation_head_learning_rate for the fully "
            "unfrozen image segmentation head"
        ),
    )
    parser.add_argument(
        "--train-segmentation-head",
        action="store_true",
        help="Unfreeze the complete image segmentation_head (pixel/mask head)",
    )
    parser.add_argument(
        "--no-train-segmentation-head",
        action="store_true",
        help="Keep the image segmentation_head frozen",
    )
    parser.add_argument(
        "--log-gradient-norms",
        action="store_true",
        help=(
            "Write pre-update gradient L2 norm, maximum absolute gradient, "
            "loss, and learning rate to grad_norm_stats.jsonl"
        ),
    )
    parser.add_argument(
        "--log-loss-component-gradients",
        action="store_true",
        help=(
            "Periodically measure the pre-update gradient generated by each "
            "weighted training-loss component and write loss_component_grad_stats.jsonl"
        ),
    )
    parser.add_argument(
        "--loss-component-grad-interval",
        type=int,
        default=None,
        help=(
            "Measure loss-component gradients every N optimizer updates "
            "(the first update is always measured; default 10)"
        ),
    )
    parser.add_argument(
        "--no-hard-dice",
        action="store_true",
        help="Disable evaluation.hard_dice.enabled during training",
    )
    parser.add_argument(
        "--hard-dice-interval",
        type=int,
        default=None,
        help="Run hard Dice validation every N epochs; epoch 1 and final epoch are always evaluated",
    )
    parser.add_argument(
        "--source-balanced-batch",
        action="store_true",
        help="Build each training batch with a fixed labeled/pseudo composition",
    )
    parser.add_argument(
        "--no-source-balanced-batch",
        action="store_true",
        help="Disable training.source_balanced_batch.enabled",
    )
    parser.add_argument(
        "--labeled-per-batch",
        type=int,
        default=None,
        help="Number of labeled images per source-balanced training batch",
    )
    parser.add_argument(
        "--pseudo-per-batch",
        type=int,
        default=None,
        help="Number of pseudo-labeled images per source-balanced training batch",
    )
    parser.add_argument(
        "--source-balanced-epoch-mode",
        choices=["dataset", "labeled", "pseudo", "max_source"],
        default=None,
        help=(
            "How many balanced batches to draw per epoch. "
            "'dataset' keeps roughly len(dataset)/batch_size steps; "
            "'labeled' covers labeled images once per epoch; "
            "'pseudo' covers pseudo images once per epoch; "
            "'max_source' covers the larger source once per epoch."
        ),
    )
    parser.add_argument(
        "--source-balanced-epoch-batches",
        type=int,
        default=None,
        help="Explicit number of source-balanced training batches per epoch",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training (set automatically by torchrun)"
    )
    parser.add_argument(
        "--_launched_by_torchrun",
        action="store_true",
        help=argparse.SUPPRESS  # Hidden argument for internal use
    )
    args = parser.parse_args()

    if args.train_segmentation_head and args.no_train_segmentation_head:
        parser.error("--train-segmentation-head and --no-train-segmentation-head are mutually exclusive")

    # Determine if multi-GPU training is requested
    num_devices = len(args.device)
    is_torchrun_subprocess = args._launched_by_torchrun or "LOCAL_RANK" in os.environ

    if num_devices > 1 and not is_torchrun_subprocess:
        # Multi-GPU requested but not yet in torchrun - launch it
        launch_distributed_training(args)
    else:
        # Single GPU or already in torchrun subprocess
        multi_gpu = num_devices > 1 and is_torchrun_subprocess
        config = load_training_config(args.config)
        overrides = apply_cli_overrides(config, args)
        log_handle = setup_output_logging(config)

        if not multi_gpu and num_devices == 1:
            # Single GPU mode - set the device
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device[0])
            print(f"Using single GPU: {args.device[0]}")

        try:
            configure_reproducibility(config)
            save_run_config(config, overrides)
            trainer = SAM3TrainerNative(config_path=args.config, config=config, multi_gpu=multi_gpu)
            trainer.train()
        finally:
            close_output_logging(log_handle)
