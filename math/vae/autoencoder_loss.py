import torch
import torch.nn as nn

class AutoencoderLoss(nn.Module):
    def __init__(self,
                 logvar_init: float = 0.0,
                 kl_weight: float = 1e-06,
                 foreground_weight: float = 0.0):
        super().__init__()
        if foreground_weight < 0:
            raise ValueError("foreground_weight must be non-negative")

        self.kl_weight = kl_weight
        self.foreground_weight = foreground_weight

        self.log_var = nn.Parameter(torch.ones(size=()) * logvar_init)

    def forward(self, images, z, reconstructions, posteriors):
        images = images.float()
        reconstructions = reconstructions.float()
        rec_error = torch.abs(images - reconstructions)
        # The formula images have very little ink. Keep the white background in
        # the loss, while giving strokes and antialiased edges more weight.
        ink = ((1.0 - images.detach()) / 2.0).clamp(0.0, 1.0)
        weights = 1.0 + self.foreground_weight * ink
        rec_loss = (rec_error * weights).mean() / weights.mean()
        nll_loss = rec_loss / torch.exp(self.log_var) + self.log_var
        kl_loss = posteriors.kl().float().mean()

        loss = nll_loss + self.kl_weight * kl_loss

        return loss
