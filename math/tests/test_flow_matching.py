import unittest

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from torch import nn

from models.flow_matching import FlowMatching
from train import check_checkpoint_compatibility


class ConstantVelocity(nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = velocity
        self.times = []

    def forward(self, images, timesteps, *_):
        self.times.append(timesteps.clone())
        return torch.full_like(images, self.velocity)


class FlowMatchingTest(unittest.TestCase):
    def test_linear_path_and_velocity_target(self):
        flow = FlowMatching("cpu")
        images = torch.ones(3, 1, 2, 2)
        times = torch.tensor([1000.0, 500.0, 1.0])
        mixed, noise = flow.noise_images(images, times)

        torch.testing.assert_close(mixed[0], noise[0])
        torch.testing.assert_close(mixed[1], (noise[1] + images[1]) / 2)
        torch.testing.assert_close(
            mixed[2], 0.999 * images[2] + 0.001 * noise[2]
        )
        torch.testing.assert_close(
            flow.training_target(images, noise, times), noise - images
        )

    def test_euler_sampling_runs_from_noise_to_image(self):
        flow = FlowMatching("cpu")
        model = ConstantVelocity(-2.0).train()
        noise = torch.full((2, 1, 2, 2), -1.0)
        empty_boxes = torch.empty(2, 0, 4)
        empty_classes = torch.empty(2, 0, dtype=torch.long)
        empty_mask = torch.empty(2, 0)

        output = flow.sample(
            model, noise, empty_boxes, empty_classes, empty_mask, 4
        )

        torch.testing.assert_close(output, torch.ones_like(output))
        self.assertTrue(model.training)
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=1.0
        )
        scheduler.set_timesteps(4)
        torch.testing.assert_close(
            torch.stack([time[0] for time in model.times]),
            scheduler.timesteps,
        )

    def test_flow_rejects_legacy_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "not a flow matching model"):
            check_checkpoint_compatibility({})
        with self.assertRaisesRegex(ValueError, "flow convention differs"):
            check_checkpoint_compatibility({"prediction_type": "flow_matching"})
        with self.assertRaisesRegex(ValueError, "not a flow matching model"):
            check_checkpoint_compatibility({"prediction_type": "v_prediction"})
        check_checkpoint_compatibility(
            {
                "prediction_type": "flow_matching",
                "flow_convention": FlowMatching.checkpoint_convention,
            }
        )


if __name__ == "__main__":
    unittest.main()
