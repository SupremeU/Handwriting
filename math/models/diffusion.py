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
        self.beta = torch.linspace(beta_start, beta_end, noise_steps, device=device)
        self.alpha = 1 - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        self.sampler = DPMSolverMultistepScheduler(
            num_train_timesteps=noise_steps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule="linear",
            solver_order=2,
            prediction_type="epsilon",
            algorithm_type="dpmsolver++",
            solver_type="midpoint",
        )

    def noise_images(self, images, timesteps):
        alpha_hat = self.alpha_hat[timesteps, None, None, None]
        noise = torch.randn_like(images)
        if self.noise_offset:
            noise = noise + self.noise_offset * torch.randn_like(images[:, :, :1, :1])
        noisy_images = alpha_hat.sqrt() * images + (1 - alpha_hat).sqrt() * noise
        return noisy_images, noise

    def sample_timesteps(self, batch_size):
        return torch.randint(0, self.noise_steps, (batch_size,), device=self.device)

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
            timesteps = timestep.expand(x.shape[0])
            model_input = self.sampler.scale_model_input(x, timestep)
            predicted_noise = model(
                model_input, timesteps, obj_bbox, obj_class, is_valid_obj
            )
            x = self.sampler.step(predicted_noise, timestep, x).prev_sample

        model.train(was_training)
        return (x / 2 + 0.5).clamp(0, 1)
