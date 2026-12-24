from collections import deque

import torch
from torch import nn

from .gcn import GraphTripleConvNet, _init_weights, build_mlp


class FourierBoxEncoder(nn.Module):
    """Encode normalized xyxy boxes with sinusoidal features and an MLP."""

    def __init__(self, embedding_dim, num_frequencies=8):
        super().__init__()
        frequencies = (
            (2.0 ** torch.arange(num_frequencies, dtype=torch.float32))
            * torch.pi
        )
        self.register_buffer("frequencies", frequencies, persistent=False)
        feature_dim = 4 * 2 * num_frequencies
        self.net = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, boxes):
        dtype = self.net[0].weight.dtype
        coords = boxes.to(dtype=dtype) * 2.0 - 1.0
        angles = coords.unsqueeze(-1) * self.frequencies.to(
            device=boxes.device, dtype=dtype
        )
        features = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.net(features.flatten(start_dim=1))


def build_layout_hierarchy(
    num_objects,
    triples,
    boxes,
    major_relation_ids,
    script_relation_ids,
):
    """Build non-overlapping sub-expression groups and a coarse graph.

    Nodes with children through Above/Below/Inside are treated as structural
    anchors. Their direct structural/script children and the following internal
    chain are grouped with the anchor until a nested structural anchor is met.
    Remaining symbol/script atoms form their own groups.
    """

    major_ids = {int(value) for value in major_relation_ids}
    script_ids = {int(value) for value in script_relation_ids}
    anchor_child_ids = major_ids | script_ids

    triple_list = triples.detach().cpu().tolist() if triples.numel() else []
    adjacency = [[] for _ in range(num_objects)]
    script_adjacency = [[] for _ in range(num_objects)]
    major_anchors = set()

    for source, relation, target in triple_list:
        adjacency[source].append((relation, target))
        if relation in major_ids:
            major_anchors.add(source)
        if relation in script_ids:
            script_adjacency[source].append(target)
            script_adjacency[target].append(source)

    assigned = {}
    groups = []

    for anchor in sorted(major_anchors):
        if anchor in assigned:
            continue
        group_id = len(groups)
        assigned[anchor] = group_id
        members = [anchor]
        queue = deque()

        for relation, child in adjacency[anchor]:
            if (
                relation in anchor_child_ids
                and child not in major_anchors
                and child not in assigned
            ):
                assigned[child] = group_id
                queue.append(child)

        while queue:
            node = queue.popleft()
            members.append(node)
            for _, child in adjacency[node]:
                if child in major_anchors or child in assigned:
                    continue
                assigned[child] = group_id
                queue.append(child)
        groups.append(sorted(members))

    for node in range(num_objects):
        if node in assigned:
            continue
        group_id = len(groups)
        assigned[node] = group_id
        members = []
        queue = deque([node])
        while queue:
            current = queue.popleft()
            members.append(current)
            for child in script_adjacency[current]:
                if child in assigned or child in major_anchors:
                    continue
                assigned[child] = group_id
                queue.append(child)
        groups.append(sorted(members))

    group_ids = torch.tensor(
        [assigned[index] for index in range(num_objects)], dtype=torch.long
    )

    coarse_edges = sorted(
        {
            (assigned[source], relation, assigned[target])
            for source, relation, target in triple_list
            if assigned[source] != assigned[target]
        }
    )
    coarse_edges = torch.tensor(coarse_edges, dtype=torch.long).reshape(-1, 3)

    intra_edges = [
        (source, relation, target)
        for source, relation, target in triple_list
        if assigned[source] == assigned[target]
    ]
    intra_edges = torch.tensor(intra_edges, dtype=torch.long).reshape(-1, 3)

    scaffold_boxes = None
    if boxes is not None:
        cpu_boxes = boxes.detach().cpu().float()
        scaffold_boxes = torch.empty((len(groups), 4), dtype=torch.float32)
        for group_id, members in enumerate(groups):
            member_boxes = cpu_boxes[members]
            scaffold_boxes[group_id, :2] = member_boxes[:, :2].min(dim=0).values
            scaffold_boxes[group_id, 2:] = member_boxes[:, 2:].max(dim=0).values

    return {
        "group_ids": group_ids,
        "num_groups": len(groups),
        "scaffold_boxes": scaffold_boxes,
        "coarse_edges": coarse_edges,
        "intra_edges": intra_edges,
    }


def hierarchy_to_device(hierarchy, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in hierarchy.items()
    }


def _ordered_xyxy(boxes):
    x = torch.sort(torch.stack((boxes[:, 0], boxes[:, 2]), dim=1), dim=1).values
    y = torch.sort(torch.stack((boxes[:, 1], boxes[:, 3]), dim=1), dim=1).values
    return torch.stack((x[:, 0], y[:, 0], x[:, 1], y[:, 1]), dim=1)


def _relative_to_global(relative_boxes, scaffold_boxes, group_ids):
    scaffold = scaffold_boxes[group_ids]
    relative_x = torch.sort(
        torch.stack((relative_boxes[:, 0], relative_boxes[:, 2]), dim=1), dim=1
    ).values
    relative_y = torch.sort(
        torch.stack((relative_boxes[:, 1], relative_boxes[:, 3]), dim=1), dim=1
    ).values

    widths = (scaffold[:, 2] - scaffold[:, 0]).clamp_min(1e-6)
    heights = (scaffold[:, 3] - scaffold[:, 1]).clamp_min(1e-6)

    x1 = scaffold[:, 0] + relative_x[:, 0] * widths
    x2 = scaffold[:, 0] + relative_x[:, 1] * widths
    y1 = scaffold[:, 1] + relative_y[:, 0] * heights
    y2 = scaffold[:, 1] + relative_y[:, 1] * heights
    return torch.stack((x1, y1, x2, y2), dim=1).clamp(0.0, 1.0)


class SceneVAEModel(nn.Module):
    """Hierarchical graph VAE for formula layout planning."""

    def __init__(
        self,
        args,
        num_objs,
        num_rels,
        major_relation_ids=(),
        script_relation_ids=(),
    ):
        super().__init__()
        self.latent_dim = args.model.embedding_dim
        gconv_dim = self.latent_dim
        gconv_hidden_dim = gconv_dim * 4
        self.major_relation_ids = frozenset(
            int(value) for value in major_relation_ids
        )
        self.script_relation_ids = frozenset(
            int(value) for value in script_relation_ids
        )

        self.obj_embeddings_encoder = nn.Embedding(num_objs + 1, gconv_dim)
        self.obj_embeddings_decoder = nn.Embedding(num_objs + 1, gconv_dim)
        self.rel_embeddings_encoder = nn.Embedding(num_rels, gconv_dim * 2)
        self.rel_embeddings_decoder = nn.Embedding(num_rels, gconv_dim * 2)
        self.box_embeddings = FourierBoxEncoder(gconv_dim)

        self.mlp_mean_var = build_mlp(
            [gconv_dim * 2, gconv_hidden_dim, gconv_dim * 2],
            batch_norm="batch",
            final_nonlinearity=True,
        )
        self.mlp_mean = build_mlp(
            [gconv_dim * 2, gconv_dim],
            batch_norm="batch",
            final_nonlinearity=False,
        )
        self.mlp_var = build_mlp(
            [gconv_dim * 2, gconv_dim],
            batch_norm="batch",
            final_nonlinearity=False,
        )

        self.gconv_encoder = GraphTripleConvNet(
            input_dim_obj=gconv_dim * 2,
            input_dim_pred=gconv_dim * 2,
            hidden_dim=gconv_hidden_dim,
            num_layers=5,
            pooling="avg",
            mlp_normalization="batch",
            residual=True,
        )
        self.gconv_scaffold = GraphTripleConvNet(
            input_dim_obj=gconv_dim * 2,
            input_dim_pred=gconv_dim * 2,
            hidden_dim=gconv_hidden_dim,
            num_layers=3,
            pooling="avg",
            mlp_normalization="none",
            residual=True,
        )
        self.mlp_scaffold = build_mlp(
            [gconv_dim * 2, gconv_hidden_dim, 4],
            batch_norm="none",
            final_nonlinearity=False,
        )

        self.fine_fusion = build_mlp(
            [gconv_dim * 3, gconv_hidden_dim, gconv_dim * 2],
            batch_norm="none",
            final_nonlinearity=True,
        )
        self.gconv_symbol = GraphTripleConvNet(
            input_dim_obj=gconv_dim * 2,
            input_dim_pred=gconv_dim * 2,
            hidden_dim=gconv_hidden_dim,
            num_layers=5,
            pooling="avg",
            mlp_normalization="none",
            residual=True,
        )
        self.mlp_box_relative = build_mlp(
            [gconv_dim * 2, gconv_hidden_dim, 4],
            batch_norm="none",
            final_nonlinearity=False,
        )

        for module in (
            self.box_embeddings,
            self.mlp_mean_var,
            self.mlp_mean,
            self.mlp_var,
            self.mlp_scaffold,
            self.fine_fusion,
            self.mlp_box_relative,
        ):
            module.apply(_init_weights)

    def build_hierarchy(self, num_objects, triples, boxes=None):
        return build_layout_hierarchy(
            num_objects,
            triples,
            boxes,
            self.major_relation_ids,
            self.script_relation_ids,
        )

    def encoder(self, objs, boxes, triples, obj_to_img=None):
        obj_embs = torch.cat(
            (self.obj_embeddings_encoder(objs), self.box_embeddings(boxes)),
            dim=1,
        )
        if triples.numel():
            rel_embs = self.rel_embeddings_encoder(triples[:, 1])
            all_embs, _ = self.gconv_encoder(
                obj_embs, rel_embs, triples[:, [0, 2]]
            )
        else:
            all_embs = obj_embs

        hidden = self.mlp_mean_var(all_embs)
        mean = self.mlp_mean(hidden)
        log_variance = self.mlp_var(hidden).clamp(-10.0, 10.0)
        return mean, log_variance

    @staticmethod
    def reparameterize(mean, log_variance):
        std = torch.exp(0.5 * log_variance)
        return mean + torch.randn_like(std) * std

    @staticmethod
    def _mean_pool(node_features, group_ids, num_groups):
        sums = node_features.new_zeros(num_groups, node_features.size(1))
        sums = sums.index_add(0, group_ids, node_features)
        counts = node_features.new_zeros(num_groups, 1)
        ones = node_features.new_ones(node_features.size(0), 1)
        counts = counts.index_add(0, group_ids, ones)
        return sums / counts.clamp_min(1.0)

    def decoder(self, objs, z, triples, hierarchy):
        group_ids = hierarchy["group_ids"]
        num_groups = hierarchy["num_groups"]
        class_embs = self.obj_embeddings_decoder(objs)

        coarse_init = self._mean_pool(
            torch.cat((class_embs, z), dim=1), group_ids, num_groups
        )
        coarse_edges = hierarchy["coarse_edges"]
        if coarse_edges.numel():
            coarse_rel = self.rel_embeddings_decoder(coarse_edges[:, 1])
            coarse_hidden, _ = self.gconv_scaffold(
                coarse_init, coarse_rel, coarse_edges[:, [0, 2]]
            )
        else:
            coarse_hidden = coarse_init

        scaffold_pred = _ordered_xyxy(
            torch.sigmoid(self.mlp_scaffold(coarse_hidden))
        )

        scaffold_features = self.box_embeddings(scaffold_pred)[group_ids]
        fine_hidden = self.fine_fusion(
            torch.cat((class_embs, z, scaffold_features), dim=1)
        )

        intra_edges = hierarchy["intra_edges"]
        if intra_edges.numel():
            fine_rel = self.rel_embeddings_decoder(intra_edges[:, 1])
            fine_hidden, _ = self.gconv_symbol(
                fine_hidden, fine_rel, intra_edges[:, [0, 2]]
            )

        relative_pred = torch.sigmoid(self.mlp_box_relative(fine_hidden))
        box_pred = _relative_to_global(
            relative_pred, scaffold_pred, group_ids
        )
        return box_pred, scaffold_pred

    def forward(self, objs, boxes, triples, obj_to_img=None, hierarchy=None):
        if hierarchy is None:
            hierarchy = self.build_hierarchy(objs.size(0), triples, boxes)
            hierarchy = hierarchy_to_device(hierarchy, objs.device)

        mean, log_variance = self.encoder(
            objs, boxes, triples, obj_to_img=obj_to_img
        )
        z = self.reparameterize(mean, log_variance)
        box_pred, scaffold_pred = self.decoder(objs, z, triples, hierarchy)
        return mean, log_variance, box_pred, scaffold_pred

    @torch.no_grad()
    def sample(self, objs, triples, hierarchy=None, device=None):
        if device is None:
            device = objs.device
        if hierarchy is None:
            hierarchy = self.build_hierarchy(objs.size(0), triples)
            hierarchy = hierarchy_to_device(hierarchy, device)

        dtype = next(self.parameters()).dtype
        z = torch.randn(
            objs.size(0), self.latent_dim, device=device, dtype=dtype
        )
        return self.decoder(objs, z, triples, hierarchy)
