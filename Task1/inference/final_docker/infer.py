#!/usr/bin/env python3
"""Task-1 STU-Net + semi-supervised SegResNet probability ensemble.

Both members are five-fold ensembles.  Each model family first averages its
five native-space foreground probability maps.  The final probability is
``0.5 * STU-Net + 0.5 * SegResNet``; no TTA is used.  It is thresholded at
0.40 and only then reduced to its largest 26-connected component.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage


MODEL_ROOT = Path("/workspace/models/task1")
STUNET_TASK = "Task501_MVAA_T1CT"
STUNET_TRAINER = "STUNetTrainer_base_ft"
STUNET_PLANS = "nnUNetPlansv2.1"
SEGRESNET_OVERLAP = 0.75


@dataclass(frozen=True)
class SegResNetSpec:
    fold: int
    root: Path
    config: Path
    checkpoint: Path
    scripts_dir: Path

    @property
    def tag(self) -> str:
        return f"segresnet_ssl_fold{self.fold}"


def case_id_from_image(image_path: Path) -> str:
    if image_path.name.endswith(".nii.gz"):
        return image_path.name[:-7]
    if image_path.name.endswith(".nii"):
        return image_path.name[:-4]
    raise ValueError(f"Unsupported image filename: {image_path}")


def discover_images(input_dir: Path) -> list[Path]:
    """Prefer the official ``/input/t1_ct`` mount but accept a Task-1 mount."""
    for candidate in (input_dir / "t1_ct", input_dir / "task1", input_dir):
        if not candidate.is_dir():
            continue
        images = sorted(
            path
            for path in candidate.rglob("*")
            if path.is_file() and (path.name.endswith(".nii.gz") or path.name.endswith(".nii"))
        )
        if images:
            identifiers = [case_id_from_image(image) for image in images]
            if len(identifiers) != len(set(identifiers)):
                raise RuntimeError(f"Duplicate Task-1 case IDs under {candidate}: {identifiers}")
            print(f"Task 1 input directory: {candidate}", flush=True)
            print(f"Task 1 cases: {len(images)}", flush=True)
            return images
    raise RuntimeError(f"No NIfTI Task-1 images found under {input_dir}")


def write_runtime_datalist(images: Sequence[Path], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"testing": [{"image": str(path)} for path in images]}), encoding="utf-8")


def build_segresnet_specs(model_root: Path) -> list[SegResNetSpec]:
    specs = []
    for fold in range(5):
        root = model_root / "segresnet_ssl" / f"fold_{fold}"
        specs.append(
            SegResNetSpec(
                fold=fold,
                root=root,
                config=root / "configs" / "hyper_parameters.yaml",
                checkpoint=root / "weights" / "model.pt",
                scripts_dir=root / "scripts",
            )
        )
    missing = [path for spec in specs for path in (spec.config, spec.checkpoint, spec.scripts_dir) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing packaged semi-supervised SegResNet files:\n" + "\n".join(map(str, missing)))
    return specs


def stunet_model_folder(model_root: Path) -> Path:
    return (
        model_root
        / "stunet"
        / "results"
        / "nnUNet"
        / "3d_fullres"
        / STUNET_TASK
        / f"{STUNET_TRAINER}__{STUNET_PLANS}"
    )


def validate_stunet_package(model_root: Path) -> Path:
    folder = stunet_model_folder(model_root)
    expected = [folder / "plans.pkl"]
    for fold in range(5):
        expected += [folder / f"fold_{fold}" / "model_best.model", folder / f"fold_{fold}" / "model_best.model.pkl"]
    missing = [path for path in expected if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing packaged STU-Net files:\n" + "\n".join(map(str, missing)))
    return folder


def load_segresnet_api(scripts_dir: Path) -> Any:
    sys.path.insert(0, str(scripts_dir))
    import segmenter  # type: ignore

    return segmenter


def build_segresnet(segmenter_module: Any, spec: SegResNetSpec, input_dir: Path, datalist: Path, log_dir: Path) -> Any:
    log_dir.mkdir(parents=True, exist_ok=True)
    overrides = {
        "bundle_root": str(spec.root),
        "data_file_base_dir": str(input_dir),
        "data_list_file_path": str(datalist),
        "infer#enabled": True,
        "infer#ckpt_name": str(spec.checkpoint),
        "infer#save_mask": False,
        "infer#output_path": str(log_dir / "prediction"),
        "validate#enabled": False,
        "finetune#enabled": False,
        "auto_scale_allowed": False,
        "amp": True,
        "cuda": True,
        "ckpt_path": str(log_dir / "state"),
        "log_output_file": str(log_dir / "runner.log"),
    }
    model = segmenter_module.Segmenter(config_file=str(spec.config), config_dict=overrides, rank=0, global_rank=0)
    if not hasattr(model.sliding_inferrer, "overlap"):
        raise AttributeError("Auto3DSeg sliding inferrer does not expose an overlap attribute")
    model.sliding_inferrer.overlap = SEGRESNET_OVERLAP
    return model


def foreground_probability(prediction: Any) -> np.ndarray:
    tensor = prediction.as_tensor() if hasattr(prediction, "as_tensor") else torch.as_tensor(prediction)
    tensor = tensor.detach().float().cpu()
    if tensor.ndim == 4:
        tensor = tensor[1] if tensor.shape[0] > 1 else tensor[0]
    if tensor.ndim != 3:
        raise RuntimeError(f"Expected a 3D foreground probability map, got {tuple(tensor.shape)}")
    return tensor.numpy()


@torch.no_grad()
def infer_segresnet_probability(segmenter: Any, segmenter_module: Any, image_path: Path) -> np.ndarray:
    transform = segmenter.get_data_transform_builder()(augment=False, resample_label=False)
    batch = segmenter_module.list_data_collate([transform({"image": str(image_path)})])
    memory_format = torch.channels_last_3d if segmenter.config["channels_last"] else torch.preserve_format
    image = batch["image"].as_subclass(torch.Tensor).to(memory_format=memory_format, device=segmenter.device)
    with segmenter_module.autocast(enabled=segmenter.config["amp"]):
        logits = segmenter.sliding_inferrer(inputs=image, network=segmenter.model)
    prediction = segmenter.logits2pred(logits, sigmoid=segmenter.config["sigmoid"]).cpu()
    post_transform = segmenter_module.DataTransformBuilder.get_postprocess_transform(
        save_mask=False,
        invert=True,
        transform=transform,
        sigmoid=segmenter.config["sigmoid"],
        output_path=None,
        resample=segmenter.config["resample"],
        data_root_dir=segmenter.config["data_file_base_dir"],
    )
    batch["pred"] = segmenter_module.convert_to_dst_type(
        prediction, batch["image"], dtype=prediction.dtype, device=prediction.device
    )[0]
    prediction = [post_transform(item)["pred"] for item in segmenter_module.decollate_batch(batch)][0]
    return foreground_probability(prediction)


def release_model(model: Any) -> None:
    if hasattr(model, "model"):
        model.model.cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()


def accumulate_segresnet_probabilities(
    images: Sequence[Path], specs: Sequence[SegResNetSpec], input_dir: Path, work_dir: Path, probability_dir: Path
) -> None:
    datalist = work_dir / "task1_runtime_datalist.json"
    write_runtime_datalist(images, datalist)
    probability_dir.mkdir(parents=True, exist_ok=True)
    api = load_segresnet_api(specs[0].scripts_dir)
    for index, spec in enumerate(specs, start=1):
        print(f"Loading SegResNet model {index}/5: {spec.tag}", flush=True)
        model = build_segresnet(api, spec, input_dir, datalist, work_dir / "logs" / spec.tag)
        try:
            for case_index, image_path in enumerate(images, start=1):
                identifier = case_id_from_image(image_path)
                print(f"  {spec.tag}: {case_index}/{len(images)} {identifier}", flush=True)
                probability = infer_segresnet_probability(model, api, image_path).astype(np.float32, copy=False)
                destination = probability_dir / f"{identifier}.npy"
                if destination.exists():
                    previous = np.load(destination)
                    if previous.shape != probability.shape:
                        raise RuntimeError(f"{identifier}: inconsistent SegResNet probability shape")
                    probability = previous + probability
                np.save(destination, probability)
        finally:
            release_model(model)
    for image_path in images:
        destination = probability_dir / f"{case_id_from_image(image_path)}.npy"
        np.save(destination, np.load(destination).astype(np.float32, copy=False) / float(len(specs)))


def run_stunet_probability_inference(images: Sequence[Path], model_root: Path, temporary_root: Path) -> Path:
    validate_stunet_package(model_root)
    input_dir = temporary_root / "stunet_input"
    output_dir = temporary_root / "stunet_output"
    input_dir.mkdir(parents=True)
    for image_path in images:
        identifier = case_id_from_image(image_path)
        link = input_dir / f"{identifier}_0000.nii.gz"
        link.symlink_to(image_path.resolve())

    source_root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["RESULTS_FOLDER"] = str(model_root / "stunet" / "results")
    env["nnUNet_raw_data_base"] = str(temporary_root / "nnunet_raw")
    env["nnUNet_preprocessed"] = str(temporary_root / "nnunet_preprocessed")
    command = [
        sys.executable,
        "-m",
        "nnunet.inference.predict_simple",
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
        "-t",
        STUNET_TASK,
        "-tr",
        STUNET_TRAINER,
        "-m",
        "3d_fullres",
        "-p",
        STUNET_PLANS,
        "-f",
        "0",
        "1",
        "2",
        "3",
        "4",
        "-chk",
        "model_best",
        "-z",
        "--disable_tta",
        "--step_size",
        "0.5",
        "--num_threads_preprocessing",
        "1",
        "--num_threads_nifti_save",
        "1",
        "--overwrite_existing",
    ]
    print("Running STU-Net five-fold ensemble (no TTA)", flush=True)
    subprocess.run(command, check=True, env=env)
    missing = [
        case_id_from_image(image_path)
        for image_path in images
        if not (output_dir / f"{case_id_from_image(image_path)}.npz").is_file()
        or not (output_dir / f"{case_id_from_image(image_path)}.pkl").is_file()
    ]
    if missing:
        raise RuntimeError(f"STU-Net did not produce probabilities for: {missing}")
    return output_dir


def stunet_probability(npz_path: Path, reference_shape: tuple[int, ...]) -> np.ndarray:
    softmax = np.load(npz_path)["softmax"].astype(np.float32, copy=False)
    if softmax.ndim != 4 or softmax.shape[0] != 2:
        raise RuntimeError(f"Unexpected STU-Net softmax shape in {npz_path}: {softmax.shape}")
    foreground = softmax[1]
    with npz_path.with_suffix(".pkl").open("rb") as handle:
        properties = pickle.load(handle)
    bbox = properties.get("crop_bbox")
    if bbox is not None:
        restored = np.zeros(tuple(int(value) for value in properties["original_size_of_raw_data"]), dtype=np.float32)
        slices = tuple(slice(int(bounds[0]), int(bounds[0]) + foreground.shape[axis]) for axis, bounds in enumerate(bbox))
        restored[slices] = foreground
        foreground = restored
    foreground = foreground.transpose(2, 1, 0)  # nnU-Net z,y,x -> NIfTI x,y,z
    if foreground.shape != reference_shape:
        raise RuntimeError(f"{npz_path.name}: STU-Net shape {foreground.shape} != input {reference_shape}")
    return foreground


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if count <= 1:
        return (mask > 0).astype(np.uint8, copy=False)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (labels == int(sizes.argmax())).astype(np.uint8)


def save_prediction(mask: np.ndarray, reference: nib.Nifti1Image, destination: Path) -> None:
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8, copy=False), reference.affine, header), str(destination))


def run_inference(images: Sequence[Path], model_root: Path, input_dir: Path, output_dir: Path, work_dir: Path, threshold: float) -> None:
    specs = build_segresnet_specs(model_root)
    with tempfile.TemporaryDirectory(prefix="mvaa_t1_ensemble_", dir=str(work_dir)) as temporary:
        temporary_root = Path(temporary)
        segresnet_dir = temporary_root / "segresnet_probabilities"
        accumulate_segresnet_probabilities(images, specs, input_dir, work_dir, segresnet_dir)
        stunet_dir = run_stunet_probability_inference(images, model_root, temporary_root)
        cases = []
        for image_path in images:
            identifier = case_id_from_image(image_path)
            reference = nib.load(str(image_path))
            segresnet = np.load(segresnet_dir / f"{identifier}.npy").astype(np.float32, copy=False)
            if segresnet.shape != reference.shape:
                raise RuntimeError(f"{identifier}: SegResNet shape {segresnet.shape} != input {reference.shape}")
            stunet = stunet_probability(stunet_dir / f"{identifier}.npz", reference.shape)
            fused = 0.5 * stunet + 0.5 * segresnet
            mask = largest_connected_component(fused >= threshold)
            output_name = f"{identifier}_pred.nii.gz"
            save_prediction(mask, reference, output_dir / output_name)
            cases.append({"case_id": identifier, "segmentation": output_name})
            print(f"Saved {output_name}: foreground={int(mask.sum())}", flush=True)
    (output_dir / "task1_predictions.json").write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--threshold", type=float, default=0.40)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Task 1 inference requires an NVIDIA GPU, but CUDA is unavailable.")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(f"--threshold must be in [0, 1], got {args.threshold}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    images = discover_images(args.input_dir)
    validate_stunet_package(args.model_root)
    print(
        "Task 1 ensemble: STU-Net 5-fold 0.5 + semi-supervised SegResNet 5-fold 0.5; "
        f"SegResNet overlap={SEGRESNET_OVERLAP:.2f}; no-TTA; threshold={args.threshold:.3f}; largest-CC=True",
        flush=True,
    )
    run_inference(images, args.model_root, args.input_dir, args.output_dir, args.work_dir, args.threshold)


if __name__ == "__main__":
    main()
