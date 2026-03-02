#!/usr/bin/env python3
"""Evaluate Watermark Anything (inference only) on Pascal VOC masks (COCO format)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

# Ensure repository root is importable when running `python scripts/...`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from pycocotools import mask as maskUtils
try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

from watermark_anything.augmentation.augmenter import Augmenter
from watermark_anything.data.loader import CocoImageIDWrapper, custom_collate
from watermark_anything.data.metrics import iou, psnr
from watermark_anything.data.transforms import get_transforms_segmentation, normalize_img, unnormalize_img
from watermark_anything.losses.ssim import ssim
from watermark_anything.models import Wam, build_embedder, build_extractor
from watermark_anything.modules.jnd import JND


DEFAULT_THRESHOLDS = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference-only WAM evaluation on VOC2012.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--params-json", type=str, default="checkpoints/params.json")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/wam_mit.pth")
    parser.add_argument("--image-dir", type=str, default="")
    parser.add_argument("--annotation-file", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--sample-mode", type=str, default="sequential", choices=["sequential", "random"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thresholds", type=str, default="5,10,20,30,40,50,60,70,80,90,95,100")
    parser.add_argument(
        "--subset-area-source",
        type=str,
        default="transformed_mask",
        choices=["transformed_mask", "original_mask"],
        help="Mask area definition for subset buckets.",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/pascal_eval")
    parser.add_argument("--audit", action="store_true", help="Run reproducibility + sanity checks and save visual evidence.")
    parser.add_argument("--audit-samples", type=int, default=12, help="Number of image evidence samples to save.")
    parser.add_argument("--audit-repro-runs", type=int, default=2, help="How many repeated runs (same seed) for reproducibility check.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        if device_arg == "mps":
            try:
                _ = torch.zeros(1, device="mps")
                return torch.device("mps")
            except Exception:
                print("Warning: MPS requested but not usable on this macOS/PyTorch setup. Falling back to CPU.")
                return torch.device("cpu")
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        try:
            _ = torch.zeros(1, device="mps")
            return torch.device("mps")
        except Exception:
            pass
    return torch.device("cpu")


def autodetect_voc_paths() -> tuple[str, str]:
    candidates = [
        (
            "voc2coco/pascal/VOC2012_train_val/split_images/val",
            "voc2coco/pascal/VOC2012_train_val/voc2012_val_combined_coco.json",
        ),
        (
            "assets/VOC2012_train_val/split_images/val",
            "assets/VOC2012_train_val/voc2012_val_combined_coco.json",
        ),
        (
            "voc2coco/pascal/VOC2012_train_val/VOC2012_train_val/JPEGImages",
            "voc2coco/pascal/VOC2012_train_val/voc2012_val_combined_coco.json",
        ),
    ]
    for image_dir, ann_file in candidates:
        if os.path.exists(image_dir) and os.path.exists(ann_file):
            return image_dir, ann_file
    raise FileNotFoundError(
        "Could not auto-detect VOC validation paths. "
        "Set --image-dir and --annotation-file explicitly."
    )


def load_model_from_checkpoint(
    params_json: str,
    ckpt_path: str,
    device: torch.device,
) -> tuple[Wam, argparse.Namespace]:
    with open(params_json, "r", encoding="utf-8") as f:
        params = json.load(f)
    args = argparse.Namespace(**params)

    embedder_cfg = OmegaConf.load(args.embedder_config)
    embedder_params = embedder_cfg[args.embedder_model]
    extractor_cfg = OmegaConf.load(args.extractor_config)
    extractor_params = extractor_cfg[args.extractor_model]
    augmenter_cfg = OmegaConf.load(args.augmentation_config)
    attenuation_cfg = OmegaConf.load(args.attenuation_config)

    embedder = build_embedder(args.embedder_model, embedder_params, args.nbits)
    extractor = build_extractor(extractor_cfg.model, extractor_params, args.img_size, args.nbits)
    augmenter = Augmenter(**augmenter_cfg)
    try:
        attenuation = JND(
            **attenuation_cfg[args.attenuation],
            preprocess=unnormalize_img,
            postprocess=normalize_img,
        )
    except Exception:
        attenuation = None

    wam = Wam(embedder, extractor, augmenter, attenuation, args.scaling_w, args.scaling_i)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    wam.load_state_dict(checkpoint)
    wam = wam.to(device).eval()
    return wam, args


def compute_mask_bin(mask_percent: float, thresholds: list[int]) -> int:
    lower = 0.0
    for i, upper in enumerate(thresholds):
        if lower <= mask_percent <= upper:
            return i
        lower = float(upper)
    return len(thresholds) - 1


def mean_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {"psnr": float("nan"), "ssim": float("nan"), "acc": float("nan"), "iou_1": float("nan"), "iou_0": float("nan")}
    return {
        "psnr": float(np.mean([x["psnr"] for x in items])),
        "ssim": float(np.mean([x["ssim"] for x in items])),
        "acc": float(np.mean([x["acc"] for x in items])),
        "iou_1": float(np.mean([x["iou_1"] for x in items])),
        "iou_0": float(np.mean([x["iou_0"] for x in items])),
    }


def bit_accuracy_inference_safe(
    preds: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    threshold: float = 0.0,
) -> torch.Tensor:
    """MPS-safe bit accuracy inference (keeps ops in float32)."""
    preds = preds > threshold  # B,K,H,W bool
    targets = targets > 0.5    # B,K bool
    masks = masks > 0.5        # B,1,H,W bool
    masks = masks.expand_as(preds)

    per_sample = []
    for mask_i, pred_i, target_i in zip(masks, preds, targets):
        selected = pred_i.masked_select(mask_i).view(pred_i.shape[0], -1)  # K,N
        mean_bits = selected.float().mean(dim=-1) > 0.5  # K
        acc = (mean_bits == target_i).float().mean()     # scalar
        per_sample.append(acc)
    return torch.stack(per_sample, dim=0)


def validate_annotation_paths(image_dir: str, ann_file: str) -> dict[str, Any]:
    with open(ann_file, "r", encoding="utf-8") as f:
        ann = json.load(f)
    images = ann.get("images", [])
    annotations = ann.get("annotations", [])
    missing = [im["file_name"] for im in images if not os.path.exists(os.path.join(image_dir, im["file_name"]))]
    ann_ids = {a.get("image_id") for a in annotations}
    img_ids = {im.get("id") for im in images}
    no_ann = [im["file_name"] for im in images if im.get("id") not in ann_ids]
    return {
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_missing_files": len(missing),
        "num_images_without_ann": len(no_ann),
        "missing_examples": missing[:5],
        "without_ann_examples": no_ann[:5],
        "all_ann_image_ids_exist": ann_ids.issubset(img_ids),
    }


def overlay_mask(img: torch.Tensor, mask: torch.Tensor, color: tuple[float, float, float], alpha: float = 0.45) -> torch.Tensor:
    colored = torch.zeros_like(img)
    colored[0] = color[0]
    colored[1] = color[1]
    colored[2] = color[2]
    mask3 = mask.repeat(3, 1, 1)
    return (img * (1 - alpha * mask3) + colored * (alpha * mask3)).clamp(0, 1)


def save_audit_panel(
    out_path: Path,
    img_norm: torch.Tensor,
    mask_gt: torch.Tensor,
    mask_pred_logits: torch.Tensor,
) -> None:
    img = unnormalize_img(img_norm.cpu()).clamp(0, 1)
    gt = (mask_gt.cpu() > 0.5).float()
    pred_prob = torch.sigmoid(mask_pred_logits.cpu())
    pred_bin = (pred_prob > 0.5).float()

    gt_rgb = gt.repeat(3, 1, 1)
    pred_prob_rgb = pred_prob.repeat(3, 1, 1)
    pred_bin_rgb = pred_bin.repeat(3, 1, 1)
    gt_overlay = overlay_mask(img, gt, color=(0.0, 1.0, 0.0))
    pred_overlay = overlay_mask(img, pred_bin, color=(1.0, 0.1, 0.1))

    grid = torch.stack([img, gt_rgb, pred_prob_rgb, pred_bin_rgb, gt_overlay, pred_overlay], dim=0)
    save_image(grid, str(out_path), nrow=6)


def evaluate_once(
    wam: Wam,
    dataloader: DataLoader,
    device: torch.device,
    thresholds: list[int],
    mode: str = "gt",
    subset_area_source: str = "transformed_mask",
    original_mask_percents: list[float] | None = None,
    save_evidence_dir: Path | None = None,
    save_evidence_n: int = 0,
    progress_desc: str = "Evaluating VOC",
) -> dict[str, Any]:
    bin_metrics: dict[int, list[dict[str, float]]] = defaultdict(list)
    global_metrics: list[dict[str, float]] = []
    evidence_saved = 0

    iterator = dataloader
    if tqdm is not None:
        iterator = tqdm(dataloader, desc=progress_desc, unit="batch")

    seen = 0
    for imgs, masks in iterator:
        if imgs.numel() == 0:
            continue

        imgs = imgs.to(device, non_blocking=True)
        masks = masks.float().to(device, non_blocking=True)
        if mode == "shifted_masks":
            if masks.shape[0] > 1:
                masks = torch.roll(masks, shifts=1, dims=0)
            else:
                masks = 1.0 - masks

        msgs = wam.get_random_msg(imgs.shape[0]).to(device)
        deltas_w = wam.embedder(imgs, msgs)
        imgs_w = wam.scaling_i * imgs + wam.scaling_w * deltas_w
        if wam.attenuation is not None:
            imgs_w = wam.attenuation(imgs, imgs_w)

        imgs_masked = imgs_w * masks + imgs * (1.0 - masks)
        preds = wam.detector(imgs_masked)
        mask_preds = preds[:, 0:1, :, :]
        bit_preds = preds[:, 1:, :, :]

        psnr_vals = psnr(imgs_masked, imgs)
        ssim_vals = ssim(
            unnormalize_img(imgs_masked).clamp(0, 1),
            unnormalize_img(imgs).clamp(0, 1),
            data_range=1.0,
            size_average=False,
        )
        iou1_vals = iou(mask_preds, masks, label=1)
        iou0_vals = iou(mask_preds, masks, label=0)
        acc_vals = bit_accuracy_inference_safe(bit_preds, msgs, F.sigmoid(mask_preds)).nan_to_num(nan=0.0)
        transformed_mask_percent_vals = (masks.mean(dim=(1, 2, 3)) * 100.0).detach().cpu().tolist()
        if subset_area_source == "original_mask" and original_mask_percents is not None:
            mask_percent_vals = original_mask_percents[seen:seen + imgs.shape[0]]
        else:
            mask_percent_vals = transformed_mask_percent_vals

        for i in range(imgs.shape[0]):
            m = {
                "psnr": float(psnr_vals[i].item()),
                "ssim": float(ssim_vals[i].item()),
                "acc": float(acc_vals[i].item()),
                "iou_1": float(iou1_vals[i].item()),
                "iou_0": float(iou0_vals[i].item()),
            }
            global_metrics.append(m)
            bin_idx = compute_mask_bin(mask_percent_vals[i], thresholds)
            bin_metrics[bin_idx].append(m)

            if save_evidence_dir is not None and evidence_saved < save_evidence_n:
                save_audit_panel(
                    save_evidence_dir / f"sample_{evidence_saved:03d}.png",
                    imgs[i],
                    masks[i],
                    mask_preds[i],
                )
                evidence_saved += 1
        seen += imgs.shape[0]

    global_result = mean_metrics(global_metrics)
    per_subset_means = [mean_metrics(bin_metrics[idx]) for idx in range(len(thresholds)) if len(bin_metrics[idx]) > 0]
    subsets_mean_result = mean_metrics(per_subset_means)
    subset_lengths = [len(bin_metrics[idx]) for idx in range(len(thresholds))]
    return {
        "global_metrics": global_metrics,
        "global_result": global_result,
        "subset_lengths": subset_lengths,
        "subsets_mean_result": subsets_mean_result,
    }


def compute_original_mask_percents_for_dataset(dataset_obj: Any) -> list[float]:
    if isinstance(dataset_obj, Subset):
        base = dataset_obj.dataset
        indices = dataset_obj.indices
    else:
        base = dataset_obj
        indices = list(range(len(dataset_obj)))

    if not hasattr(base, "coco") or not hasattr(base, "ids"):
        raise ValueError("original_mask subset mode requires COCO-style dataset.")

    percents: list[float] = []
    for idx in indices:
        img_id = base.ids[idx]
        anns = base.coco.loadAnns(base.coco.getAnnIds(img_id))
        img_info = base.coco.loadImgs(img_id)[0]
        h, w = int(img_info["height"]), int(img_info["width"])
        union = np.zeros((h, w), dtype=np.uint8)
        for ann in anns:
            rle = base.coco.annToRLE(ann)
            m = maskUtils.decode(rle)
            union = np.maximum(union, m.astype(np.uint8))
        percents.append(float(union.mean() * 100.0))
    return percents


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = resolve_device(args.device)
    if not args.image_dir or not args.annotation_file:
        image_dir, ann_file = autodetect_voc_paths()
    else:
        image_dir, ann_file = args.image_dir, args.annotation_file

    wam, model_args = load_model_from_checkpoint(args.params_json, args.checkpoint, device)

    train_transform, train_mask_transform, val_transform, val_mask_transform = get_transforms_segmentation(model_args.img_size)
    _ = train_transform, train_mask_transform  # keep identical signature usage
    dataset = CocoImageIDWrapper(
        root=image_dir,
        annFile=ann_file,
        transform=val_transform,
        mask_transform=val_mask_transform,
        random_nb_object=False,
        multi_w=False,
    )
    if args.max_samples > 0:
        n = min(args.max_samples, len(dataset))
        if args.sample_mode == "sequential":
            chosen = list(range(n))
        else:
            rng = np.random.default_rng(args.seed)
            chosen = rng.choice(len(dataset), size=n, replace=False).tolist()
            chosen.sort()
        dataset = Subset(dataset, chosen)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=custom_collate,
    )

    thresholds = [int(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    original_mask_percents = None
    if args.subset_area_source == "original_mask":
        original_mask_percents = compute_original_mask_percents_for_dataset(dataset)
    start = time.time()
    evidence_dir = Path(args.output_dir) / "audit_samples"
    if args.audit:
        evidence_dir.mkdir(parents=True, exist_ok=True)
    eval_res = evaluate_once(
        wam=wam,
        dataloader=dataloader,
        device=device,
        thresholds=thresholds,
        mode="gt",
        subset_area_source=args.subset_area_source,
        original_mask_percents=original_mask_percents,
        save_evidence_dir=evidence_dir if args.audit else None,
        save_evidence_n=args.audit_samples if args.audit else 0,
        progress_desc="Evaluating VOC (GT masks)",
    )
    duration = time.time() - start

    print("Parsed arguments:")
    print(f"Device: {device}")
    print(f"Model config file: {args.params_json}")
    print(f"Model path: {args.checkpoint}")
    print(f"Dataset path: {image_dir}")
    print(f"Sample mode: {args.sample_mode}")
    print(f"Subset area source: {args.subset_area_source}")
    print(f"Global dataset len: {len(eval_res['global_metrics'])}")

    for idx, thr in enumerate(thresholds):
        print(f"Subset <= {thr}% mask len: {eval_res['subset_lengths'][idx]}")

    print(f"Global Result: {eval_res['global_result']}")
    print(f"Subsets mean result: {eval_res['subsets_mean_result']}")
    print(f"Execution time: {duration:.2f} seconds")

    if not args.audit:
        return

    print("\nAudit:")
    integrity = validate_annotation_paths(image_dir=image_dir, ann_file=ann_file)
    print(f"- Annotation images: {integrity['num_images']}, annotations: {integrity['num_annotations']}")
    print(f"- Missing image files: {integrity['num_missing_files']} (examples: {integrity['missing_examples']})")
    print(f"- Images without annotations: {integrity['num_images_without_ann']} (examples: {integrity['without_ann_examples']})")
    print(f"- All annotation image_ids present in images[]: {integrity['all_ann_image_ids_exist']}")
    saved_panels = len(list(evidence_dir.glob("sample_*.png")))
    print(f"- Visual evidence saved: {saved_panels} panels in {evidence_dir}")
    print("  Panel columns = [image, gt mask, pred prob, pred bin, gt overlay, pred overlay]")

    repro_results = []
    for run_idx in range(args.audit_repro_runs):
        set_seed(args.seed)
        res = evaluate_once(
            wam=wam,
            dataloader=dataloader,
            device=device,
            thresholds=thresholds,
            mode="gt",
            subset_area_source=args.subset_area_source,
            original_mask_percents=original_mask_percents,
            progress_desc=f"Audit reproducibility run {run_idx + 1}/{args.audit_repro_runs}",
        )
        repro_results.append(res["global_result"])
    if len(repro_results) >= 2:
        base = repro_results[0]
        comp = repro_results[1]
        deltas = {k: abs(base[k] - comp[k]) for k in base.keys()}
        print(f"- Reproducibility delta run1 vs run2: {deltas}")
    else:
        deltas = {}

    set_seed(args.seed)
    shifted = evaluate_once(
        wam=wam,
        dataloader=dataloader,
        device=device,
        thresholds=thresholds,
        mode="shifted_masks",
        subset_area_source=args.subset_area_source,
        original_mask_percents=original_mask_percents,
        progress_desc="Audit sanity (shifted masks)",
    )["global_result"]
    print(f"- Sanity shifted-mask Result: {shifted}")

    integrity_ok = (
        integrity["num_missing_files"] == 0
        and integrity["num_images_without_ann"] == 0
        and integrity["all_ann_image_ids_exist"]
    )
    repro_ok = (len(deltas) == 0) or all(v < 1e-8 for v in deltas.values())
    audit_status = "PASS" if (integrity_ok and repro_ok) else "WARN"
    print(f"- Audit verdict: {audit_status}")

    report = {
        "main": eval_res,
        "integrity": integrity,
        "reproducibility": repro_results,
        "reproducibility_deltas": deltas,
        "sanity_shifted_masks": shifted,
        "audit_verdict": audit_status,
        "args": vars(args),
    }
    report_path = Path(args.output_dir) / "audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"- Audit report saved to: {report_path}")


if __name__ == "__main__":
    main()
