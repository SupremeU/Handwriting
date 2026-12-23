import torch
import torch.nn as nn

class AutoencoderLoss(nn.Module):
    def __init__(self,
                 logvar_init: float = 0.0,
                 kl_weight: float = 1e-06):
        super().__init__()

        self.kl_weight = kl_weight

        self.log_var = nn.Parameter(torch.ones(size=()) * logvar_init)

    def forward(self, images, z, reconstructions, posteriors):
        z = z.to(images.device)
        reconstructions = reconstructions.to(images.device)

        rec_loss = torch.abs(images.contiguous() - reconstructions.contiguous())
        nll_loss = rec_loss

        nll_loss = nll_loss / torch.exp(self.log_var) + self.log_var
        nll_loss = nll_loss.mean()
        kl_loss = posteriors.kl().mean()

        loss = nll_loss + self.kl_weight * kl_loss

        return loss
