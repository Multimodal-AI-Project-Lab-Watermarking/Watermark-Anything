from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import lpips
from omegaconf import OmegaConf
from pycocotools import mask as maskUtils
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from tqdm.auto import tqdm

try:
    from torchmetrics.image import FrechetInceptionDistance
except ImportError:
    from torchmetrics.image.fid import FrechetInceptionDistance

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# notebooks/inference_utils imports matplotlib; ensure cache dir is writable.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from notebooks.inference_utils import default_transform, load_model_from_checkpoint
from watermark_anything.Noise import Noise
from watermark_anything.data.loader import custom_collate
from watermark_anything.data.metrics import iou, msg_predict_inference, psnr
from watermark_anything.data.transforms import unnormalize_img
from watermark_anything.losses.ssim import ssim


class CocoTestSubset(CocoDetection):
    def __init__(self, root, annFile, subset_ids, transform=None, mask_transform=None):
        super().__init__(root, annFile, transform=transform, target_transform=mask_transform)
        self.ids = subset_ids

    def __getitem__(self, index: int):
        if not isinstance(index, int):
            raise ValueError(f"Index must be of type integer, got {type(index)} instead.")

        image_id = self.ids[index]
        img = self._load_image(image_id)
        mask = self._load_mask(image_id)
        if mask is None:
            return None

        img, mask = self.transforms(img, mask)
        return img, mask

    def _load_mask(self, image_id):
        anns = self.coco.loadAnns(self.coco.getAnnIds(image_id))
        img_info = self.coco.loadImgs(image_id)[0]
        mask = np.zeros((img_info["height"], img_info["width"]), dtype=np.float32)
        for ann in anns:
            rle = self.coco.annToRLE(ann)
            m = maskUtils.decode(rle)
            mask = np.maximum(mask, m)
        return torch.tensor(mask, dtype=torch.float32)[None, ...]


def identity_mask_transform(mask: torch.Tensor) -> torch.Tensor:
    return mask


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


def eval_sample(image, mask, message_length, wam, device, noise, lpips_model, fid):
    result = {}

    # Keep test.py structure (explicit message), but use official WAM inference API.
    message = torch.from_numpy(np.random.choice([0, 1], (image.shape[0], message_length))).float().to(device)

    outputs = wam.embed(image, message)
    wm_image = outputs["imgs_w"]

    # Localized watermarking, analogous to test.py fusion.
    wm_image_fused = wm_image * mask + image * (1.0 - mask)

    # Mirror the MaskWM evaluation flow: apply noise on the detector resolution.
    detector_size = getattr(wam, "img_size_extractor", 256)
    wm_image_fused_resized = F.interpolate(
        wm_image_fused,
        size=(detector_size, detector_size),
        mode="bilinear",
        align_corners=False,
    )
    mask_resized = F.interpolate(
        mask,
        size=(detector_size, detector_size),
        mode="nearest",
    )

    wm_image_distorted, mask_distorted = noise(wm_image_fused_resized, mask_resized)

    preds = wam.detect(wm_image_distorted)["preds"]
    mask_pred_logits = preds[:, 0:1, :, :]
    mask_pred_prob = torch.sigmoid(mask_pred_logits)
    bit_preds = preds[:, 1:, :, :]

    # Use the original WAM inference helper directly (run on CPU to avoid MPS float64 limitation).
    pred_message = msg_predict_inference(
        bit_preds.detach().cpu(),
        mask_pred_prob.detach().cpu(),
    )
    bit_acc = (pred_message == (message.detach().cpu() > 0.5)).float().mean().item()

    # Match MaskWM fidelity protocol: evaluate the direct watermarked image before fusion/distortion.
    result["psnr"] = psnr(wm_image, image).mean().item()
    result["ssim"] = ssim(
        unnormalize_img(wm_image).clamp(0, 1),
        unnormalize_img(image).clamp(0, 1),
        data_range=1.0,
        size_average=True,
    ).item()
    result["lpips"] = lpips_model(wm_image, image).item()
    result["acc"] = bit_acc
    result["iou_1"] = iou(mask_pred_logits, mask_distorted, label=1).mean().item()
    result["iou_0"] = iou(mask_pred_logits, mask_distorted, label=0).mean().item()

    fid.update(unnormalize_img(wm_image).clamp(0, 1), real=False)
    fid.update(unnormalize_img(image).clamp(0, 1), real=True)
    return result


def eval_subset(dataset, message_length, wam, device, noise, lpips_model, num_workers):
    fid = FrechetInceptionDistance(normalize=True).to(device)
    running_result = {
        "psnr": 0.0,
        "ssim": 0.0,
        "lpips": 0.0,
        "acc": 0.0,
        "iou_1": 0.0,
        "iou_0": 0.0,
        "fid": 0.0,
    }
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        collate_fn=custom_collate,
    )

    total_dataset_size = 0
    for images, masks in tqdm(dataloader):
        if images.numel() == 0:
            continue
        image = images[0].unsqueeze(0).to(device)
        mask = masks[0].unsqueeze(0).float().to(device)
        result = eval_sample(image, mask, message_length, wam, device, noise, lpips_model, fid)
        for key in running_result.keys():
            if key == "fid":
                continue
            running_result[key] += float(result[key])
        total_dataset_size += 1

    if total_dataset_size == 0:
        return {k: float("nan") for k in running_result}

    for key in running_result.keys():
        if key == "fid":
            continue
        running_result[key] /= total_dataset_size
    running_result["fid"] = fid.compute().item()
    return running_result


@torch.no_grad()
def main(args):
    set_seed(args.seed)
    start_time = time.time()

    print("Parsed arguments:")
    print(f"Device: {args.device}")
    print(f"Model config file: {args.model_config_path}")
    print(f"Model path: {args.model_path}")
    print(f"Dataset config path: {args.dataset_config_path}")
    print(f"Image ID save path: {args.img_ids_path}")
    print(f"Distortions: {args.distortions}")
    print(f"Random seed: {args.seed}")
    print(f"Num workers: {args.num_workers}")
    print(f"Skip global eval: {args.skip_global}")
    print(f"Test output path: {args.test_out_path}")

    os.makedirs(os.path.dirname(args.test_out_path), exist_ok=True)

    device = resolve_device(args.device)
    dataset_config = OmegaConf.load(args.dataset_config_path)
    assert dataset_config["type"] in ["coco", "pascal"], "Only coco and pascal dataset types are supported."
    noise = Noise(args.distortions).to(device).eval()

    # Reuse official notebook loader for maximum consistency.
    if args.verbose:
        wam = load_model_from_checkpoint(args.model_config_path, args.model_path).to(device).eval()
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            wam = load_model_from_checkpoint(args.model_config_path, args.model_path).to(device).eval()
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    message_length = wam.get_random_msg(1).shape[-1]
    print(
        "Loaded WAM model: "
        f"nbits={message_length}, "
        f"img_size_extractor={getattr(wam, 'img_size_extractor', 'unknown')}, "
        f"attenuation={'on' if wam.attenuation is not None else 'off'}"
    )

    print("start testing")

    with open(args.img_ids_path, "r", encoding="utf-8") as jf:
        subset_img_ids = json.load(jf)

    global_result = None
    global_subset = None
    if not args.skip_global:
        global_subset = CocoTestSubset(
            root=dataset_config["data_dir"],
            annFile=dataset_config["ann_file"],
            subset_ids=subset_img_ids["global"],
            transform=default_transform,
            mask_transform=identity_mask_transform,
        )
        global_result = eval_subset(global_subset, message_length, wam, device, noise, lpips_model, args.num_workers)
        print(f"Global Result: {global_result}")

    running_result = {
        "psnr": 0.0,
        "ssim": 0.0,
        "lpips": 0.0,
        "acc": 0.0,
        "iou_1": 0.0,
        "iou_0": 0.0,
        "fid": 0.0,
    }
    used_subsets = 0

    for key in subset_img_ids["local"].keys():
        local_subset = CocoTestSubset(
            root=dataset_config["data_dir"],
            annFile=dataset_config["ann_file"],
            subset_ids=subset_img_ids["local"][key],
            transform=default_transform,
            mask_transform=identity_mask_transform,
        )
        subset_result = eval_subset(local_subset, message_length, wam, device, noise, lpips_model, args.num_workers)
        print(f"Subset <= {key}% mask result: {subset_result}")
        if not np.isnan(subset_result["psnr"]):
            used_subsets += 1
            for metric in running_result.keys():
                running_result[metric] += float(subset_result[metric])

    if used_subsets > 0:
        for metric in running_result.keys():
            running_result[metric] /= used_subsets
    else:
        running_result = {k: float("nan") for k in running_result}

    print(f"Subsets mean result : {running_result}")
    execution_time = time.time() - start_time
    print(f"Execution time: {execution_time:.2f} seconds")

    with open(args.test_out_path, "w", encoding="utf-8") as f:
        f.write("Parsed arguments:\n")
        f.write(f"Device: {args.device}\n")
        f.write(f"Model config file: {args.model_config_path}\n")
        f.write(f"Model path: {args.model_path}\n")
        f.write(f"Dataset config file: {args.dataset_config_path}\n")
        f.write(f"Image ID save path: {args.img_ids_path}\n")
        f.write(f"Distortions: {args.distortions}\n")
        f.write(f"Random seed: {args.seed}\n\n")
        f.write(f"Num workers: {args.num_workers}\n")
        f.write(f"Skip global eval: {args.skip_global}\n\n")
        if global_subset is not None:
            f.write(f"Global dataset len: {len(global_subset)}\n")
        for key in subset_img_ids["local"].keys():
            f.write(f"Subset <= {key}% mask len: {len(subset_img_ids['local'][key])}\n")
        f.write("=================================================\n")
        if global_result is not None:
            f.write(f"Global Result: {global_result}\n")
        f.write(f"Subsets mean result: {running_result}\n")
        f.write(f"Execution time: {execution_time:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str)
    parser.add_argument("--model_config_path", type=str)
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--dataset_config_path", type=str)
    parser.add_argument("--img_ids_path", type=str)
    parser.add_argument("--distortions", type=str, default="Identity()")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--skip_global", action="store_true")
    parser.add_argument("--test_out_path", type=str)
    parser.add_argument("--verbose", action="store_true")
    main(parser.parse_args())
