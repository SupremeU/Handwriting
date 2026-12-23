import torch
from torch import nn


class InstanceLayoutEncoder(nn.Module):
    """Encode each symbol class and bbox into one layout token."""

    def __init__(self, num_classes, hidden_dim=128):
        super().__init__()
        self.class_embedding = nn.Embedding(
            num_classes + 1, hidden_dim, padding_idx=num_classes
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + 36 * 2 * 8 * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _box_features(boxes):
        steps = torch.linspace(0, 1, 6, device=boxes.device, dtype=boxes.dtype)
        x1, y1, x2, y2 = boxes.unbind(dim=-1)
        xs = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * steps
        ys = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * steps
        xs = xs.unsqueeze(-1).expand(*xs.shape, 6)
        ys = ys.unsqueeze(-2).expand(*ys.shape[:-1], 6, 6)
        points = torch.stack((xs, ys), dim=-1).flatten(start_dim=-3)

        frequencies = 100 ** (
            torch.arange(8, device=boxes.device, dtype=boxes.dtype) / 8
        )
        angles = points.unsqueeze(-1) * frequencies
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(start_dim=-3)

    def forward(self, obj_class, obj_bbox, is_valid_obj):
        valid = is_valid_obj.bool()
        tokens = self.fusion(
            torch.cat(
                (self.class_embedding(obj_class), self._box_features(obj_bbox)),
                dim=-1,
            )
        )
        tokens = self.norm(tokens) * valid.unsqueeze(-1)
        return {
            "layout_hidden_states": tokens,
            "layout_masks": valid,
            "layout_boxes": obj_bbox,
        }
