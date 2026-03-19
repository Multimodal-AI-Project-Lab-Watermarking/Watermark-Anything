from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from pycocotools import mask as mask_utils
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from notebooks.inference_utils import default_transform, load_model_from_checkpoint
from watermark_anything.data.transforms import unnormalize_img


def quantize_to_uint8_range(img: torch.Tensor) -> torch.Tensor:
    # Match PNG quantization used by image viewers: [0,1] -> uint8 -> [0,1].
    return torch.round(img.clamp(0, 1) * 255.0) / 255.0


class CocoImageById(CocoDetection):
    def __init__(self, root: str, ann_file: str, image_ids: list[int], image_size: int, transform=None):
        super().__init__(root=root, annFile=ann_file, transform=transform)
        self.ids = image_ids
        self.image_size = image_size

    def __getitem__(self, index: int):
        if not isinstance(index, int):
            raise ValueError(f"Index must be int, got {type(index)}")
        image_id = int(self.ids[index])
        image = self._load_image(image_id)
        mask = self._load_union_mask(image_id)
        image, mask = self._square_crop_then_resize(image, mask, self.image_size)
        if self.transform is not None:
            image = self.transform(image)
        return image, mask, image_id

    def _load_union_mask(self, image_id: int) -> torch.Tensor:
        anns = self.coco.loadAnns(self.coco.getAnnIds(image_id))
        image_info = self.coco.loadImgs(image_id)[0]
        mask = np.zeros((image_info["height"], image_info["width"]), dtype=np.float32)
        for ann in anns:
            rle = self.coco.annToRLE(ann)
            decoded = mask_utils.decode(rle)
            mask = np.maximum(mask, decoded)
        return torch.tensor(mask, dtype=torch.float32)[None, ...]

    @staticmethod
    def _square_crop_then_resize(image, mask: torch.Tensor, image_size: int):
        side = min(image.height, image.width)
        image = TF.center_crop(image, [side, side])
        mask = TF.center_crop(mask, [side, side])
        image = TF.resize(image, [image_size, image_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
        mask = TF.resize(mask, [image_size, image_size], interpolation=InterpolationMode.NEAREST)
        return image, mask


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "mps":
        try:
            _ = torch.zeros(1, device="mps")
            return torch.device("mps")
        except Exception:
            print("Warning: MPS requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            try:
                _ = torch.zeros(1, device="mps")
                return torch.device("mps")
            except Exception:
                pass
        return torch.device("cpu")
    return torch.device(device_arg)


def parse_image_ids(args: argparse.Namespace) -> list[int]:
    ids: list[int] = []
    if args.image_ids:
        ids.extend(int(x) for x in args.image_ids)
    if args.image_ids_file:
        with open(args.image_ids_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            if "ids" not in payload:
                raise ValueError("image_ids_file dict must contain key 'ids'.")
            payload = payload["ids"]
        if not isinstance(payload, list):
            raise ValueError("image_ids_file must contain a list of image IDs.")
        ids.extend(int(x) for x in payload)
    deduped: list[int] = []
    seen = set()
    for image_id in ids:
        if image_id not in seen:
            deduped.append(image_id)
            seen.add(image_id)
    return deduped


@torch.no_grad()
def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    image_ids = parse_image_ids(args)
    if not image_ids:
        raise ValueError("No image IDs provided. Use --image_ids and/or --image_ids_file.")

    dataset_cfg = OmegaConf.load(args.dataset_config_path)
    if dataset_cfg["type"] != "coco":
        raise ValueError(f"Expected dataset type 'coco', got '{dataset_cfg['type']}'.")

    device = resolve_device(args.device)
    wam = load_model_from_checkpoint(args.model_config_path, args.model_path).to(device).eval()
    message_length = wam.get_random_msg(1).shape[-1]

    dataset = CocoImageById(
        root=dataset_cfg["data_dir"],
        ann_file=dataset_cfg["ann_file"],
        image_ids=image_ids,
        image_size=args.image_size,
        transform=default_transform,
    )

    out_root = Path(args.output_dir)
    out_original = out_root / "original"
    out_watermark = out_root / "watermark"
    out_residual = out_root / "residual"
    out_original.mkdir(parents=True, exist_ok=True)
    out_watermark.mkdir(parents=True, exist_ok=True)
    out_residual.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Images to process: {len(dataset)}")
    print(f"Watermark bits: {message_length}")
    print(f"Resize: {args.image_size}x{args.image_size}")
    print(f"Residual scale: {args.residual_scale}")
    print(f"Output dir: {out_root}")

    psnr_rows: list[tuple[int, float]] = []

    for i in tqdm(range(len(dataset)), desc="Watermarking COCO IDs"):
        image, mask, image_id = dataset[i]
        image = image.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)

        if args.full_image_mask:
            mask = torch.ones_like(mask)

        wm_msg = wam.get_random_msg(1).to(device)
        outputs = wam.embed(image, wm_msg)
        watermarked_full = outputs["imgs_w"]
        watermarked_local = watermarked_full * mask + image * (1.0 - mask)
        original_vis = quantize_to_uint8_range(unnormalize_img(image))
        watermarked_vis = quantize_to_uint8_range(unnormalize_img(watermarked_local))
        residual = quantize_to_uint8_range(torch.abs((watermarked_vis - original_vis) * args.residual_scale))
        mse = torch.mean((watermarked_vis - original_vis) ** 2).item()
        psnr_value = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
        psnr_rows.append((image_id, psnr_value))

        save_image(original_vis, out_original / f"WAM_{image_id}_original.png")
        save_image(watermarked_vis, out_watermark / f"WAM_{image_id}_watermark.png")
        save_image(residual, out_residual / f"WAM_{image_id}_residual.png")

    psnr_path = out_root / "psnr_scores.csv"
    with open(psnr_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "psnr_db"])
        for image_id, psnr_value in psnr_rows:
            writer.writerow([image_id, f"{psnr_value:.6f}" if math.isfinite(psnr_value) else "inf"])

    finite_values = [v for _, v in psnr_rows if math.isfinite(v)]
    if finite_values:
        mean_psnr = sum(finite_values) / len(finite_values)
        print(f"Mean PSNR (dB): {mean_psnr:.4f}")
    print(f"PSNR file: {psnr_path}")
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Create watermarked outputs for selected COCO image IDs and export "
            "original, watermarked and residual images."
        )
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_config_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--image_ids", type=int, nargs="*", default=None)
    parser.add_argument("--image_ids_file", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--residual_scale", type=float, default=10.0)
    parser.add_argument("--image_size", "--crop_size", dest="image_size", type=int, default=512)
    parser.add_argument("--full_image_mask", action="store_true")
    main(parser.parse_args())
