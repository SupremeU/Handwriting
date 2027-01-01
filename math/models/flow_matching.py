"""Flow matching training and sampling with diffusers' Euler scheduler."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler


class FlowMatching:
    num_train_timesteps = 1000
    checkpoint_convention = "noise_minus_image"

    def __init__(self, device):
        self.device = torch.device(device)
        scheduler = self._make_scheduler()
        self.train_timesteps = scheduler.timesteps.to(self.device)
        self.train_sigmas = scheduler.sigmas.to(self.device)

    @classmethod
    def _make_scheduler(cls):
        return FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=cls.num_train_timesteps,
            shift=1.0,
        )

    def sample_timesteps(self, batch_size):
        indices = torch.randint(
            self.num_train_timesteps, (batch_size,), device=self.device
        )
        return self.train_timesteps[indices]

    def noise_images(self, images, timesteps):
        noise = torch.randn_like(images)
        indices = (self.num_train_timesteps - timesteps).long()
        sigmas = self.train_sigmas[indices].reshape(
            -1, *([1] * (images.ndim - 1))
        )
        return (1.0 - sigmas) * images + sigmas * noise, noise

    @staticmethod
    def training_target(images, noise, _timesteps):
        return noise - images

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
        if sampling_steps < 1:
            raise ValueError("sampling_steps must be positive")
        scheduler = self._make_scheduler()
        scheduler.set_timesteps(sampling_steps, device=x.device)
        was_training = model.training
        model.eval()
        x = x.float()
        try:
            for timestep in scheduler.timesteps:
                batch_timesteps = timestep.expand(x.shape[0])
                velocity = model(
                    x, batch_timesteps, obj_bbox, obj_class, is_valid_obj
                )
                x = scheduler.step(velocity.float(), timestep, x).prev_sample
        finally:
            model.train(was_training)
        return (x / 2.0 + 0.5).clamp(0.0, 1.0)
