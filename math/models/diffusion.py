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
        prediction_type="epsilon",
    ):
        self.noise_steps = noise_steps
        self.noise_offset = noise_offset
        self.device = device
        if prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(
                f"Unsupported prediction_type: {prediction_type}"
            )
        self.prediction_type = prediction_type
        common = dict(
            num_train_timesteps=noise_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="linear",
            prediction_type=prediction_type,
        )
        self.sampler = DPMSolverMultistepScheduler(
            **common,
            solver_order=2,
            algorithm_type="dpmsolver++",
            solver_type="midpoint",
        )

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

    @torch.no_grad()
    def sample(
        self,
        model,
        x,
        obj_bbox,
        obj_class,
        is_valid_obj,
        sampling_steps,
    ):
        was_training = model.training
        model.eval()
        self.sampler.set_timesteps(sampling_steps, device=self.device)

        for timestep in self.sampler.timesteps:
            timestep_batch = timestep.expand(x.shape[0])
            model_input = self.sampler.scale_model_input(x, timestep)
            model_output = model(
                model_input,
                timestep_batch,
                obj_bbox,
                obj_class,
                is_valid_obj,
            )
            x = self.sampler.step(model_output, timestep, x).prev_sample

        model.train(was_training)
        return (x / 2 + 0.5).clamp(0, 1)
