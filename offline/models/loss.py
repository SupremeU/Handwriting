import torch
import torch.nn as nn
import torchvision


class VGG16(nn.Module):
    def __init__(self):
        super().__init__()
        features = torchvision.models.vgg16(
            weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1
        ).features
        self.blocks = nn.ModuleList(
            [features[:5], features[5:10], features[10:17]]
        )
        self.requires_grad_(False)

    def forward(self, image):
        features = []
        for block in self.blocks:
            image = block(image)
            features.append(image)
        return features


class ContentPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg = VGG16()

    def forward(self, generated_images, target_images):
        generated_features = self.vgg(generated_images)
        with torch.no_grad():
            target_features = self.vgg(target_images)
        return sum(
            torch.mean((target - generated) ** 2)
            for target, generated in zip(target_features, generated_features)
        ) / len(generated_features)
