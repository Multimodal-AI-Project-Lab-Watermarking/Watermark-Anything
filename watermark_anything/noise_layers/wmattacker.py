import torch
from torch import nn
from compressai.zoo import bmshj2018_factorized, mbt2018_mean, mbt2018, bmshj2018_hyperprior, cheng2020_anchor
import numpy as np

from .regen_pipe import ReSDPipeline

class VAEWMAttacker(nn.Module):
    def __init__(self, model_name, quality=1):
        super().__init__()
        if model_name == 'bmshj2018-factorized':
            self.model = bmshj2018_factorized(quality=quality, pretrained=True).eval()
        elif model_name == 'bmshj2018-hyperprior':
            self.model = bmshj2018_hyperprior(quality=quality, pretrained=True).eval()
        elif model_name == 'mbt2018-mean':
            self.model = mbt2018_mean(quality=quality, pretrained=True).eval()
        elif model_name == 'mbt2018':
            self.model = mbt2018(quality=quality, pretrained=True).eval()
        elif model_name == 'cheng2020-anchor':
            self.model = cheng2020_anchor(quality=quality, pretrained=True).eval()
        else:
            raise ValueError('model name not supported')

    def forward(self, image, mask):
        out = self.model(torch.clamp((image + 1) / 2, 0, 1))
        out['x_hat'].clamp_(0, 1)
        noised_image = 2 * out['x_hat'] - 1
        return noised_image, mask

class DiffWMAttacker(nn.Module):
    def __init__(self, noise_step=60):
        super().__init__()

        self.pipe = ReSDPipeline.from_pretrained("sd2-community/stable-diffusion-2-1", torch_dtype=torch.float16)
        self.pipe.set_progress_bar_config(disable=True)
        self.noise_step = noise_step

    def forward(self, image, mask):
        device = image.device
        self.pipe = self.pipe.to(device)
        generator = torch.Generator(device=device).manual_seed(1024)
        # Encode image to latents
        latents = self.pipe.vae.encode(image.half()).latent_dist.sample() * self.pipe.vae.config.scaling_factor

        # Get noisy latents
        noise = torch.randn_like(latents).to(device=device)
        timestep = torch.tensor([self.noise_step], dtype=torch.long).to(device=device)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)

        # Generate from noisy latents using the pipe (denoising process)
        prompts = [""] * image.shape[0]  # Empty prompts for batch
        head_start_step = 50 - max(self.noise_step // 20, 1)
        images = self.pipe(prompts, head_start_latents=noisy_latents, head_start_step=head_start_step, guidance_scale=7.5, generator=generator)
        images = images[0]

        # Convert PIL images back to tensor
        noised_images = []
        for img in images:
            img_array = np.asarray(img) / 255.0
            img_tensor = torch.tensor(img_array, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
            img_tensor = (img_tensor - 0.5) * 2  # Normalize to [-1, 1]
            noised_images.append(img_tensor)
        noised_image = torch.cat(noised_images, dim=0)

        return noised_image, mask
