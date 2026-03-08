import json
import os
import numpy as np
import torch
import argparse
from omegaconf import OmegaConf
from kornia.metrics import psnr, ssim
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from tqdm import tqdm
from torch.utils.data import DataLoader
import time
from torch.utils.data import Dataset
from PIL import Image
from pycocotools import mask as maskUtils
from accelerate.utils import set_seed
from models import Noise
from utils import get_transforms, load_watermark_model, custom_collate, denormalize, decoded_message_accuracy, calculate_iou_score

class CocoTestSubset(CocoDetection):
    def __init__(self, root, annFile, subset_ids, transform=None, mask_transform=None):
        super().__init__(root, annFile, transform=transform, target_transform=mask_transform)
        self.ids = subset_ids

    def __getitem__(self, index: int) -> tuple[torch.Tensor, np.ndarray]:
        if not isinstance(index, int):
            raise ValueError(f"Index must be of type integer, got {type(index)} instead.")

        id = self.ids[index]
        img = self._load_image(id)
        mask = self._load_mask(id)
        if mask is None:
            return None  # Skip this image if no valid mask is available

        img, mask = self.transforms(img, mask)
        return img, mask

    def _load_mask(self, id):
        anns = self.coco.loadAnns(self.coco.getAnnIds(id))
        img_info = self.coco.loadImgs(id)[0]
        mask = np.zeros((img_info['height'], img_info['width']), dtype=np.float32)
        # collect mask for all objects (all obj masks become merged into a single binary mask)
        for ann in anns:
            rle = self.coco.annToRLE(ann)
            m = maskUtils.decode(rle)
            mask = np.maximum(mask, m)
        return torch.tensor(mask, dtype=torch.float32)[None, ...]  # Add channel dimension

class DutsTestSubset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, mask_transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.mask_transform = mask_transform

        self.image_paths = self._get_image_paths(image_dir)
        self.mask_map = self._build_mask_map(mask_dir)

    def _get_image_paths(self, path):
        exts = {".jpg", ".jpeg", ".png"}
        paths = []
        for root, _, files in os.walk(path):
            for filename in files:
                if os.path.splitext(filename)[1].lower() in exts:
                    paths.append(os.path.join(root, filename))
        return sorted(paths)

    def _build_mask_map(self, path):
        exts = {".png", ".jpg", ".jpeg"}
        mapping = {}
        for root, _, files in os.walk(path):
            for filename in files:
                if os.path.splitext(filename)[1].lower() in exts:
                    stem = os.path.splitext(filename)[0]
                    mapping[stem] = os.path.join(root, filename)
        return mapping

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        stem = os.path.splitext(os.path.basename(image_path))[0]
        mask_path = self.mask_map.get(stem)
        if mask_path is None:
            return None

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform is not None:
            image = self.transform(image)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        if not torch.is_tensor(mask):
            mask = TF.to_tensor(mask)
        mask = (mask > 0.5).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        return image, mask

def eval_subset(dataset, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device):
    running_result = {
        "psnr": 0.0,
        "ssim": 0.0,
        "acc": 0.0,
        "iou_1": 0.0,
        "iou_0": 0.0
    }
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate,
    )
    total_dataset_size = len(dataset)
    if ED_model_flag:
        total_dataset_size *= 2

    for images, masks in tqdm(dataloader):
        image = images[0].unsqueeze(0).to(device)
        mask = masks[0].unsqueeze(0).to(device)
        result = eval_sample(image, mask, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device)
        for key in running_result.keys():
            running_result[key] += float(result[key])

        if not ED_model_flag:
            continue

        #  add inverted mask evaluation for local (ED) model
        inverted_mask = 1 - mask
        result = eval_sample(image, inverted_mask, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device)
        for key in running_result.keys():
            running_result[key] += float(result[key])

    for key in running_result.keys():
        running_result[key] /= total_dataset_size
    return running_result

def eval_sample(image, mask, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device):
    result = {}
    message = torch.Tensor(np.random.choice([0, 1], (image.shape[0], message_length))).to(device)
    image_256 = F.interpolate(image, size=[256, 256], mode="bilinear")
    mask_256 = F.interpolate(mask, size=[256, 256], mode="bilinear")
    wm_image_256 = wm_model.encoder(image_256,
                                    message,
                                    mask_256[:,:1] if ED_model_flag else None,
                                    use_jnd=True,
                                    jnd_factor=jnd_factor,
                                    blue=True)
    wm_image = (F.interpolate((wm_image_256 - image_256), size=[image_size, image_size], mode="bilinear") + image).clamp_(-1, 1)
    wm_image_fused = wm_image * mask + image * (1 - mask)
    wm_image_fused_256 = TF.resize(wm_image_fused, [256, 256])
    wm_image_fused_256_noised, noised_mask = wm_model.noise(wm_image_fused_256, mask)
    decoded_message, mask_pred_256 = wm_model.decoder(wm_image_fused_256_noised)
    threshold = 0.5 # Threshold for binary mask
    mask_pred = F.interpolate(mask_pred_256, size=[image_size, image_size], mode="bilinear")
    mask_pred = (mask_pred > threshold).float()
    result["psnr"] = psnr(denormalize(wm_image), denormalize(image), 1).item()
    result["ssim"] = torch.mean(ssim(denormalize(wm_image), denormalize(image), window_size=11)).item()
    result["acc"] = decoded_message_accuracy(message, decoded_message)
    result["iou_1"], result["iou_0"] = calculate_iou_score(mask_pred, noised_mask)
    return result

@torch.no_grad()
def main(args):
    set_seed(args.seed)
    start_time = time.time()
    # Print parsed arguments
    print("Parsed arguments:")
    print(f"Device: {args.device}")
    print(f"Model config file: {args.model_config_path}")
    print(f"Model path: {args.model_path}")
    print(f"Dataset config path: {args.dataset_config_path}")
    print(f"Image ID save path: {args.img_ids_path}")
    print(f"Distortions: {args.distortions}")
    print(f"Random seed: {args.seed}")
    print(f"Test output path: {args.test_out_path}")
    os.makedirs(os.path.dirname(args.test_out_path), exist_ok=True)

    #-------------- load models ----------------#
    device = args.device
    model_config = OmegaConf.load(args.model_config_path)
    dataset_config = OmegaConf.load(args.dataset_config_path)
    assert dataset_config['type'] == 'coco' or dataset_config['type'] == 'pascal', "Only coco and pascal dataset types are supported."

    if "ED_" in args.model_config_path:
        jnd_factor = 1.75
        ED_model_flag = 1
    else:
        jnd_factor = 1.3
        ED_model_flag = 0

    wm_model= load_watermark_model(model_config, noise_layers="Identity()")
    wm_model.load_state_dict(torch.load(args.model_path, map_location='cpu'), strict=True)
    wm_model.noise = Noise(args.distortions)
    wm_model = wm_model.to(device)
    wm_model.eval()

    image_size = 512 # 256 in model config (interpolate bilinear later)
    message_length = model_config["wm_enc_config"]["message_length"]

    print(wm_model.encoder)
    print(wm_model.noise)
    print(wm_model.decoder)

    #--------------TESTING----------------#
    print("start testing")

    with open(args.img_ids_path, "r") as jf:
        subset_img_ids = json.load(jf)

    transform, mask_transform = get_transforms(image_size)
    global_subset = CocoTestSubset(
        root=dataset_config['data_dir'],
        annFile=dataset_config['ann_file'],
        subset_ids=subset_img_ids['global'],
        transform=transform,
        mask_transform=mask_transform
    )
    global_result = eval_subset(global_subset, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device)
    print(f"Global Result: {global_result}")

    running_result = {
        "psnr": 0.0,
        "ssim": 0.0,
        "acc": 0.0,
        "iou_1": 0.0,
        "iou_0": 0.0
    }
    for key in subset_img_ids['local'].keys():
        local_subset = CocoTestSubset(
            root=dataset_config['data_dir'],
            annFile=dataset_config['ann_file'],
            subset_ids=subset_img_ids['local'][key],
            transform=transform,
            mask_transform=mask_transform
        )
        subset_result = eval_subset(local_subset, message_length, ED_model_flag, wm_model, jnd_factor, image_size, device)
        print(f"Subset <= {key}% mask result: {subset_result}")
        for key in running_result.keys():
                running_result[key] += float(subset_result[key])
    for key in running_result.keys():
        running_result[key] = running_result[key] / len(subset_img_ids['local'].keys())
    print(f"Subsets mean result : {running_result}")
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.2f} seconds")

    #--------------save to file----------------#
    with open(args.test_out_path, "w") as f:
        f.write("Parsed arguments:\n")
        f.write(f"Device: {args.device}\n")
        f.write(f"Model config file: {args.model_config_path}\n")
        f.write(f"Model path: {args.model_path}\n")
        f.write(f"Dataset config file: {args.dataset_config_path}\n")
        f.write(f"Image ID save path: {args.img_ids_path}\n")
        f.write(f"Distortions: {args.distortions}\n")
        f.write(f"Random seed: {args.seed}\n\n")
        f.write(f"Global dataset len: {len(global_subset)}\n")
        for key in subset_img_ids['local'].keys():
            f.write(f"Subset <= {key}% mask len: {len(subset_img_ids['local'][key])}\n")
        f.write("=================================================\n")
        f.write(f"Global Result: {global_result}\n")
        f.write(f"Subsets mean result: {running_result}\n")
        f.write(f"Execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    # # disable ssl verification
    # import ssl
    # ssl._create_default_https_context = ssl._create_unverified_context

    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str)
    parser.add_argument('--model_config_path', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--dataset_config_path', type=str)
    parser.add_argument('--img_ids_path', type=str)
    parser.add_argument('--distortions', type=str, default='Identity()')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test_out_path', type=str)
    args = parser.parse_args()
    main(args)