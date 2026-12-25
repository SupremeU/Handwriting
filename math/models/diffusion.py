import torch
from diffusers import DDIMScheduler, DPMSolverMultistepScheduler


class Diffusion:
    def __init__(
        self,
        device,
        noise_steps=1000,
        noise_offset=0.0,
        beta_start=1e-4,
        beta_end=0.02,
        sampler_type="dpm++",
    ):
        self.noise_steps = noise_steps
        self.noise_offset = noise_offset
        self.device = device
        common = dict(
            num_train_timesteps=noise_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="linear",
            prediction_type="epsilon",
        )
        if sampler_type == "dpm++":
            self.sampler = DPMSolverMultistepScheduler(
                **common,
                solver_order=2,
                algorithm_type="dpmsolver++",
                solver_type="midpoint",
            )
        elif sampler_type == "ddim":
            self.sampler = DDIMScheduler(
                **common,
                clip_sample=True,
                set_alpha_to_one=False,
            )
        else:
            raise ValueError(f"Unsupported sampler_type: {sampler_type}")

        # Use the scheduler's exact schedule so training and sampling always
        # share the same alpha values.
        self.alpha_hat = self.sampler.alphas_cumprod.to(device)

    def noise_images(self, images, timesteps):
        alpha_hat = self.alpha_hat[timesteps, None, None, None]
        noise = torch.randn_like(images)
        if self.noise_offset:
            noise = noise + self.noise_offset * torch.randn_like(images[:, :, :1, :1])
        noisy_images = alpha_hat.sqrt() * images + (1 - alpha_hat).sqrt() * noise
        return noisy_images, noise

    def sample_timesteps(self, batch_size):
        return torch.randint(0, self.noise_steps, (batch_size,), device=self.device)

    def _clamp_predicted_noise(self, predicted_noise, x, timestep):
        alpha_hat = self.alpha_hat[timestep]
        alpha_t = alpha_hat.sqrt()
        sigma_t = (1 - alpha_hat).sqrt().clamp_min(1e-8)
        predicted_x0 = (x - sigma_t * predicted_noise) / alpha_t
        predicted_x0 = predicted_x0.clamp(-1, 1)
        return (x - alpha_t * predicted_x0) / sigma_t

    @torch.no_grad()
    def sample(
        self,
        model,
        x,
        obj_bbox,
        obj_class,
        is_valid_obj,
        sampling_steps,
        clamp_x0=False,
        trace=False,
    ):
        was_training = model.training
        model.eval()
        self.sampler.set_timesteps(sampling_steps, device=self.device)

        for step_index, timestep in enumerate(self.sampler.timesteps):
            timesteps = timestep.expand(x.shape[0])
            model_input = self.sampler.scale_model_input(x, timestep)
            predicted_noise = model(
                model_input, timesteps, obj_bbox, obj_class, is_valid_obj
            )
            if clamp_x0:
                predicted_noise = self._clamp_predicted_noise(
                    predicted_noise, x, timestep
                )
            x = self.sampler.step(predicted_noise, timestep, x).prev_sample
            if trace:
                means = x.mean(dim=(2, 3)).mean(dim=0).tolist()
                stds = x.float().std(dim=(2, 3)).mean(dim=0).tolist()
                print(
                    f"step={step_index:2d}/{len(self.sampler.timesteps) - 1:2d} "
                    f"t={int(timestep):3d} "
                    f"mean=[{means[0]: .3f},{means[1]: .3f},{means[2]: .3f}] "
                    f"std=[{stds[0]:.3f},{stds[1]:.3f},{stds[2]:.3f}] "
                    f"min={x.min().item(): .3f} max={x.max().item(): .3f}",
                    flush=True,
                )

        model.train(was_training)
        return (x / 2 + 0.5).clamp(0, 1)
