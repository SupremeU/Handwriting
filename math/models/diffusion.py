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
        prediction_type="epsilon",
    ):
        self.noise_steps = noise_steps
        self.noise_offset = noise_offset
        self.device = device
        if prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(
                f"Unsupported prediction_type: {prediction_type}"
            )
        self.sampler_type = sampler_type
        self.prediction_type = prediction_type
        common = dict(
            num_train_timesteps=noise_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="linear",
            prediction_type=prediction_type,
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

    def _alpha_sigma(self, timesteps):
        alpha_hat = self.alpha_hat[timesteps, None, None, None]
        return alpha_hat.sqrt(), (1 - alpha_hat).sqrt()

    def training_target(self, images, noise, timesteps):
        if self.prediction_type == "epsilon":
            return noise
        alpha_t, sigma_t = self._alpha_sigma(timesteps)
        return alpha_t * noise - sigma_t * images

    def to_epsilon(self, model_output, sample, timesteps):
        if self.prediction_type == "epsilon":
            return model_output
        alpha_t, sigma_t = self._alpha_sigma(timesteps)
        return alpha_t * model_output + sigma_t * sample

    def to_x0(self, model_output, sample, timesteps):
        alpha_t, sigma_t = self._alpha_sigma(timesteps)
        if self.prediction_type == "epsilon":
            return (sample - sigma_t * model_output) / alpha_t
        return alpha_t * sample - sigma_t * model_output

    def _clamp_model_output(self, model_output, x, timesteps):
        alpha_t, sigma_t = self._alpha_sigma(timesteps)
        sigma_t = sigma_t.clamp_min(1e-8)
        predicted_x0 = self.to_x0(model_output, x, timesteps).clamp(-1, 1)
        if self.prediction_type == "epsilon":
            return (x - alpha_t * predicted_x0) / sigma_t
        return (alpha_t * x - predicted_x0) / sigma_t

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
        start_timestep=None,
        init_mode="random",
        trace=False,
    ):
        was_training = model.training
        model.eval()
        self.sampler.set_timesteps(sampling_steps, device=self.device)
        timesteps = self.sampler.timesteps

        start_index = 0
        if start_timestep is not None:
            selected = torch.nonzero(
                timesteps <= start_timestep, as_tuple=False
            ).flatten()
            if selected.numel() == 0:
                raise ValueError(
                    f"No sampling timestep is <= start_timestep={start_timestep}"
                )
            start_index = int(selected[0].item())
            if hasattr(self.sampler, "set_begin_index"):
                self.sampler.set_begin_index(start_index)
            elif self.sampler_type == "dpm++":
                raise RuntimeError(
                    "This diffusers version cannot start DPM++ from a later step"
                )
        elif hasattr(self.sampler, "set_begin_index"):
            self.sampler.set_begin_index(0)

        effective_start = int(timesteps[start_index].item())
        if init_mode == "white":
            alpha_hat = self.alpha_hat[effective_start]
            x = (
                alpha_hat.sqrt() * torch.ones_like(x)
                + (1 - alpha_hat).sqrt() * x
            )
        timesteps = timesteps[start_index:]

        for step_index, timestep in enumerate(timesteps, start=start_index):
            timestep_batch = timestep.expand(x.shape[0])
            model_input = self.sampler.scale_model_input(x, timestep)
            model_output = model(
                model_input,
                timestep_batch,
                obj_bbox,
                obj_class,
                is_valid_obj,
            )
            if clamp_x0:
                model_output = self._clamp_model_output(
                    model_output, x, timestep_batch
                )
            x = self.sampler.step(model_output, timestep, x).prev_sample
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
