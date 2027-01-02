import torch
import torch.nn as nn

class AutoencoderLoss(nn.Module):
    def __init__(self,
                 logvar_init: float = 0.0,
                 kl_weight: float = 1e-06,
                 foreground_weight: float = 0.0,
                 background_weight: float = 0.0):
        super().__init__()
        if foreground_weight < 0:
            raise ValueError("foreground_weight must be non-negative")
        if background_weight < 0:
            raise ValueError("background_weight must be non-negative")

        self.kl_weight = kl_weight
        self.foreground_weight = foreground_weight
        self.background_weight = background_weight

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
        if self.background_weight:
            # The source images have a white canvas. Penalize errors there
            # independently of how much ink happens to be in the batch.
            white = (images.detach().mean(dim=1, keepdim=True) >= 0.98).to(rec_error.dtype)
            white_error = (rec_error * white).sum() / (
                white.sum() * rec_error.shape[1]
            ).clamp_min(1.0)
            rec_loss = rec_loss + self.background_weight * white_error
        nll_loss = rec_loss / torch.exp(self.log_var) + self.log_var
        kl_loss = posteriors.kl().float().mean()

        loss = nll_loss + self.kl_weight * kl_loss

        return loss
