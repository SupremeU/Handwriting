import torch
from diffusers import ConfigMixin, ModelMixin

from models.ids_encoder import HierarchicalAggregator, IDSEncoder
from models.style_encoder import MultiScaleFormer


class FontDiffuserModel(ModelMixin, ConfigMixin):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        self.style_encoder = MultiScaleFormer(
            img_size=64,
            depths=[3, 3, 9, 3],
            embed_dims=[96, 192, 384, 512],
            num_heads=[3, 6, 10, 12],
            attention_heads=[1] * 3 + [3] * 3 + [7] * 5 + [9] * 4 + [11] * 3,
            use_layer_scale=True,
            layer_scale_init_value=1e-6,
        )
        self.ids_encoder = IDSEncoder()
        self.hierarchical_aggregator = HierarchicalAggregator()

    @staticmethod
    def masked_mean_pooling(x, lengths):
        sequence_length = x.shape[2]
        mask = (
            torch.arange(sequence_length, device=x.device).reshape(1, 1, -1)
            < lengths.unsqueeze(-1)
        ).unsqueeze(-1)
        return (x * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1)

    def forward(self, x_t, timesteps, style_imgs, target_chars, style_chars):
        (
            component_embedding,
            stroke_embedding,
            radical_embedding,
            component_length,
            stroke_length,
            radical_length,
        ) = self.ids_encoder(target_chars)
        reference_stroke, reference_stroke_length = self.ids_encoder(
            style_chars, modes=("stroke",)
        )

        similarity = self.ids_encoder.compute_similarity(
            stroke_embedding,
            stroke_length,
            reference_stroke,
            reference_stroke_length,
        )
        batch_size, num_images, channels, height, width = style_imgs.shape
        style_embedding = self.style_encoder(
            style_imgs.reshape(-1, channels, height, width)
        ).reshape(batch_size, num_images, 4, 512)
        context, context_mask = self.hierarchical_aggregator(
            style_embedding,
            component_embedding,
            radical_embedding,
            similarity,
            component_length,
            radical_length,
        )
        component_mean = self.masked_mean_pooling(
            component_embedding.unsqueeze(1), component_length.unsqueeze(1)
        ).squeeze(1)
        return self.unet(
            x_t,
            timesteps,
            context,
            component_mean,
            context_mask=context_mask,
        )
