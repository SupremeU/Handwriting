import torch
from diffusers import DPMSolverMultistepScheduler


class Diffusion:
    def __init__(
        self,
        device,
        noise_steps=1000,
        noise_offset=0.0,
        beta_start=1e-4,
        beta_end=0.02,
    ):
        self.noise_steps = noise_steps
        self.noise_offset = noise_offset
        self.device = device
        self.sampler = DPMSolverMultistepScheduler(
            num_train_timesteps=noise_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="scaled_linear",
            solver_order=2,
            prediction_type="epsilon",
            algorithm_type="dpmsolver++",
            solver_type="midpoint",
        )
        self.alpha_hat = self.sampler.alphas_cumprod.to(device)

    def noise_images(self, images, timesteps):
        alpha_hat = self.alpha_hat[timesteps, None, None, None]
        noise = torch.randn_like(images)
        if self.noise_offset:
            noise = noise + self.noise_offset * torch.randn_like(
                images[:, :, :1, :1]
            )
        noisy_images = alpha_hat.sqrt() * images + (1 - alpha_hat).sqrt() * noise
        return noisy_images, noise

    def sample_timesteps(self, batch_size):
        return torch.randint(
            0, self.noise_steps, (batch_size,), device=self.device
        )

    def predict_start_from_noise(self, noisy_images, timesteps, noise):
        alpha_hat = self.alpha_hat[timesteps, None, None, None]
        predicted = (noisy_images - (1 - alpha_hat).sqrt() * noise) / alpha_hat.sqrt()
        return predicted.clamp(-1, 1)

    @torch.no_grad()
    def sample(
        self,
        model,
        vae,
        style_imgs,
        target_chars,
        style_chars,
        sampling_steps,
        guidance_scale=7.5,
    ):
        was_training = model.training
        model.eval()
        self.sampler.set_timesteps(sampling_steps, device=self.device)

        batch_size = style_imgs.shape[0]
        latents = torch.randn(
            batch_size, 4, 16, 16, device=self.device, dtype=style_imgs.dtype
        )
        latents = latents * self.sampler.init_noise_sigma
        pad_target_chars = ["[PAD]"] * batch_size
        pad_style_chars = [
            ["[PAD]"] * len(chars) for chars in style_chars
        ]
        zero_style_imgs = torch.zeros_like(style_imgs)

        for timestep in self.sampler.timesteps:
            model_input = self.sampler.scale_model_input(latents, timestep)
            model_input = torch.cat([model_input, model_input], dim=0)
            timesteps = timestep.expand(model_input.shape[0])
            predicted_noise = model(
                model_input,
                timesteps,
                torch.cat([zero_style_imgs, style_imgs], dim=0),
                pad_target_chars + target_chars,
                pad_style_chars + style_chars,
            )
            unconditional, conditional = predicted_noise.chunk(2)
            predicted_noise = unconditional + guidance_scale * (
                conditional - unconditional
            )
            latents = self.sampler.step(
                predicted_noise, timestep, latents
            ).prev_sample

        images = vae.decode(latents / vae.config.scaling_factor).sample
        model.train(was_training)
        return (images / 2 + 0.5).clamp(0, 1)
