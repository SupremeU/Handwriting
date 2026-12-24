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


def _reachable(start, scope, adjacency, blocked=None):
    blocked = blocked or set()
    seen = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node in seen or node in blocked:
            continue
        seen.add(node)
        for _, child in adjacency[node]:
            if child in scope and child not in seen and child not in blocked:
                stack.append(child)
    return seen


def _decompose_scope(
    scope,
    adjacency,
    fraction_nodes,
    boundary_relation_ids,
    above_relation_id,
    below_relation_id,
):
    """Recursively decompose one expression scope following the LG paths.

    Sub/Sup/Above/Below/Inside define structural branches. Branches with more
    than two symbols become child units. A complex fraction is explicitly
    split into an independent fraction bar, numerator unit and denominator unit.
    """

    scope = set(scope)
    candidates = {}

    # Complex fractions: if either side is complex, make bar/num/den explicit.
    for fraction in sorted(scope & fraction_nodes):
        above = set()
        below = set()
        for relation, child in adjacency[fraction]:
            if child not in scope:
                continue
            if relation == above_relation_id:
                above |= _reachable(child, scope, adjacency, {fraction})
            elif relation == below_relation_id:
                below |= _reachable(child, scope, adjacency, {fraction})

        if len(above) > 2 or len(below) > 2:
            candidates[frozenset([fraction])] = {
                "kind": "fraction_bar",
                "anchor": fraction,
                "relation": None,
            }
            if above:
                candidates[frozenset(above)] = {
                    "kind": "fraction_numerator",
                    "anchor": fraction,
                    "relation": above_relation_id,
                }
            if below:
                candidates[frozenset(below)] = {
                    "kind": "fraction_denominator",
                    "anchor": fraction,
                    "relation": below_relation_id,
                }

    # Every other structural branch of more than two symbols is a candidate.
    for anchor in scope:
        for relation, child in adjacency[anchor]:
            if child not in scope or relation not in boundary_relation_ids:
                continue
            branch = frozenset(_reachable(child, scope, adjacency, {anchor}))
            if len(branch) > 2:
                candidates.setdefault(
                    branch,
                    {
                        "kind": "subexpression",
                        "anchor": anchor,
                        "relation": relation,
                    },
                )

    candidate_sets = list(candidates)
    maximal = [
        candidate
        for candidate in candidate_sets
        if not any(candidate < other for other in candidate_sets)
    ]
    maximal.sort(key=lambda value: (min(value), len(value)))

    children = []
    used = set()
    for candidate in maximal:
        child = _decompose_scope(
            candidate,
            adjacency,
            fraction_nodes,
            boundary_relation_ids,
            above_relation_id,
            below_relation_id,
        )
        child.update(candidates[candidate])
        child["scope"] = set(candidate)
        children.append(child)
        used |= set(candidate)

    return {
        "scope": scope,
        "direct": scope - used,
        "children": children,
        "kind": "root",
        "anchor": None,
        "relation": None,
    }


def build_layout_hierarchy(
    objs,
    triples,
    boxes,
    obj_to_img,
    fraction_class_ids,
    boundary_relation_ids,
    above_relation_id,
    below_relation_id,
    inside_relation_id,
):
    """Build a recursive sub-expression forest for a batch of expressions."""

    if torch.is_tensor(objs):
        object_classes = objs.detach().cpu().tolist()
    else:
        object_classes = list(objs)
    num_objects = len(object_classes)

    if triples is not None and torch.is_tensor(triples):
        triple_list = triples.detach().cpu().tolist() if triples.numel() else []
    elif triples is not None:
        triple_list = list(triples)
    else:
        triple_list = []

    if obj_to_img is None:
        image_ids = [0] * num_objects
    elif torch.is_tensor(obj_to_img):
        image_ids = obj_to_img.detach().cpu().tolist()
    else:
        image_ids = list(obj_to_img)
    num_images = max(image_ids, default=-1) + 1

    fraction_ids = {int(value) for value in fraction_class_ids}
    boundary_ids = {int(value) for value in boundary_relation_ids}
    fraction_nodes = {
        index
        for index, class_id in enumerate(object_classes)
        if int(class_id) in fraction_ids
    }

    adjacency = [[] for _ in range(num_objects)]
    for source, relation, target in triple_list:
        adjacency[int(source)].append((int(relation), int(target)))

    units = []

    def flatten(unit, parent, image):
        unit_index = len(units)
        record = {
            "index": unit_index,
            "parent": parent,
            "image": image,
            "scope": sorted(int(index) for index in unit["scope"]),
            "direct": sorted(int(index) for index in unit["direct"]),
            "children": [],
            "kind": unit["kind"],
            "anchor": unit["anchor"],
            "relation": unit["relation"],
            "bbox": None,
        }
        units.append(record)
        for child in unit["children"]:
            child_index = flatten(child, unit_index, image)
            record["children"].append(child_index)
        return unit_index

    for image in range(num_images):
        image_scope = {
            index
            for index, image_id in enumerate(image_ids)
            if image_id == image
        }
        if not image_scope:
            continue
        tree = _decompose_scope(
            image_scope,
            adjacency,
            fraction_nodes,
            boundary_ids,
            int(above_relation_id),
            int(below_relation_id),
        )
        for child in tree["children"]:
            flatten(child, -1, image)

    num_units = len(units)
    inside_id = int(inside_relation_id)

    cpu_boxes = None
    if boxes is not None:
        cpu_boxes = (
            boxes.detach().cpu().float()
            if torch.is_tensor(boxes)
            else torch.tensor(boxes, dtype=torch.float32)
        )
        for unit in units:
            member_boxes = cpu_boxes[unit["scope"]]
            unit["bbox"] = [
                float(member_boxes[:, 0].min()),
                float(member_boxes[:, 1].min()),
                float(member_boxes[:, 2].max()),
                float(member_boxes[:, 3].max()),
            ]

    if cpu_boxes is not None:
        target_unit_boxes = torch.tensor(
            [unit["bbox"] for unit in units], dtype=torch.float32
        ).reshape(-1, 4)
    else:
        target_unit_boxes = None

    symbol_units = [-1] * num_objects
    for unit_index in reversed(range(num_units)):
        for symbol in units[unit_index]["scope"]:
            if symbol_units[symbol] == -1:
                symbol_units[symbol] = unit_index

    symbol_graph_nodes = [
        num_images + symbol_units[index]
        if symbol_units[index] >= 0
        else image_ids[index]
        for index in range(num_objects)
    ]

    coarse_edges = set()
    for unit_index, unit in enumerate(units):
        parent_node = (
            num_images + unit["parent"]
            if unit["parent"] >= 0
            else image_ids[unit["image"]]
        )
        coarse_edges.add((parent_node, inside_id, num_images + unit_index))

    intra_edges = []
    for source, relation, target in triple_list:
        source_node = symbol_graph_nodes[int(source)]
        target_node = symbol_graph_nodes[int(target)]
        if source_node != target_node:
            coarse_edges.add(
                (source_node, int(relation), target_node)
            )
        else:
            intra_edges.append(
                (int(source), int(relation), int(target))
            )

    feature_unit_ids = []
    feature_symbol_ids = []
    for symbol, image in enumerate(image_ids):
        feature_unit_ids.append(image)
        feature_symbol_ids.append(symbol)
    for unit_index, unit in enumerate(units):
        node_index = num_images + unit_index
        for symbol in unit["scope"]:
            feature_unit_ids.append(node_index)
            feature_symbol_ids.append(symbol)

    return {
        "num_images": num_images,
        "num_units": num_units,
        "num_graph_nodes": num_images + num_units,
        "symbol_units": torch.tensor(symbol_units, dtype=torch.long),
        "feature_unit_ids": torch.tensor(feature_unit_ids, dtype=torch.long),
        "feature_symbol_ids": torch.tensor(feature_symbol_ids, dtype=torch.long),
        "coarse_edges": torch.tensor(
            sorted(coarse_edges), dtype=torch.long
        ).reshape(-1, 3),
        "intra_edges": torch.tensor(
            sorted(set(intra_edges)), dtype=torch.long
        ).reshape(-1, 3),
        "unit_parents": [unit["parent"] for unit in units],
        "target_unit_boxes": target_unit_boxes,
        "units": units,
    }


def hierarchy_to_device(hierarchy, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in hierarchy.items()
    }


def _relative_to_scaffold(relative_boxes, scaffold_boxes):
    relative_x = torch.sort(
        torch.stack(
            (relative_boxes[:, 0], relative_boxes[:, 2]), dim=1
        ),
        dim=1,
    ).values
    relative_y = torch.sort(
        torch.stack(
            (relative_boxes[:, 1], relative_boxes[:, 3]), dim=1
        ),
        dim=1,
    ).values

    widths = (scaffold_boxes[:, 2] - scaffold_boxes[:, 0]).clamp_min(1e-6)
    heights = (scaffold_boxes[:, 3] - scaffold_boxes[:, 1]).clamp_min(1e-6)

    x1 = scaffold_boxes[:, 0] + relative_x[:, 0] * widths
    x2 = scaffold_boxes[:, 0] + relative_x[:, 1] * widths
    y1 = scaffold_boxes[:, 1] + relative_y[:, 0] * heights
    y2 = scaffold_boxes[:, 1] + relative_y[:, 1] * heights
    return torch.stack((x1, y1, x2, y2), dim=1).clamp(0.0, 1.0)


class SceneVAEModel(nn.Module):
    """Hierarchical graph VAE for formula layout planning."""

    def __init__(
        self,
        args,
        num_objs,
        num_rels,
        fraction_class_ids=(),
        boundary_relation_ids=(),
        above_relation_id=0,
        below_relation_id=0,
        inside_relation_id=0,
    ):
        super().__init__()
        self.latent_dim = args.model.embedding_dim
        gconv_dim = self.latent_dim
        gconv_hidden_dim = gconv_dim * 4
        self.fraction_class_ids = frozenset(
            int(value) for value in fraction_class_ids
        )
        self.boundary_relation_ids = frozenset(
            int(value) for value in boundary_relation_ids
        )
        self.above_relation_id = int(above_relation_id)
        self.below_relation_id = int(below_relation_id)
        self.inside_relation_id = int(inside_relation_id)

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

    def build_hierarchy(self, objs, triples, boxes=None, obj_to_img=None):
        return build_layout_hierarchy(
            objs,
            triples,
            boxes,
            obj_to_img,
            self.fraction_class_ids,
            self.boundary_relation_ids,
            self.above_relation_id,
            self.below_relation_id,
            self.inside_relation_id,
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
    def _aggregate_graph_features(symbol_features, hierarchy):
        num_nodes = hierarchy["num_graph_nodes"]
        unit_ids = hierarchy["feature_unit_ids"]
        symbol_ids = hierarchy["feature_symbol_ids"]
        sums = symbol_features.new_zeros(num_nodes, symbol_features.size(1))
        sums = sums.index_add(0, unit_ids, symbol_features[symbol_ids])
        counts = symbol_features.new_zeros(num_nodes, 1)
        ones = symbol_features.new_ones(unit_ids.size(0), 1)
        counts = counts.index_add(0, unit_ids, ones)
        return sums / counts.clamp_min(1.0)

    def decoder(self, objs, z, triples, hierarchy):
        num_images = hierarchy["num_images"]
        num_units = hierarchy["num_units"]
        class_embs = self.obj_embeddings_decoder(objs)
        symbol_features = torch.cat((class_embs, z), dim=1)

        graph_features = self._aggregate_graph_features(
            symbol_features, hierarchy
        )
        identity = symbol_features.new_tensor([0.0, 0.0, 1.0, 1.0])

        if num_units:
            coarse_edges = hierarchy["coarse_edges"]
            if coarse_edges.numel():
                coarse_rel = self.rel_embeddings_decoder(coarse_edges[:, 1])
                graph_hidden, _ = self.gconv_scaffold(
                    graph_features, coarse_rel, coarse_edges[:, [0, 2]]
                )
            else:
                graph_hidden = graph_features

            relative_unit_raw = torch.sigmoid(
                self.mlp_scaffold(graph_hidden[num_images:])
            )
            placed = []
            for unit_index in range(num_units):
                parent_index = hierarchy["unit_parents"][unit_index]
                parent_box = (
                    placed[parent_index]
                    if parent_index >= 0
                    else identity
                )
                placed.append(
                    _relative_to_scaffold(
                        relative_unit_raw[unit_index : unit_index + 1],
                        parent_box.unsqueeze(0),
                    )[0]
                )
            unit_boxes = torch.stack(placed, dim=0)
            scaffold_table = torch.cat((identity.unsqueeze(0), unit_boxes), dim=0)
        else:
            unit_boxes = symbol_features.new_zeros((0, 4))
            scaffold_table = identity.unsqueeze(0)

        symbol_scaffolds = scaffold_table[
            hierarchy["symbol_units"] + 1
        ]
        fine_hidden = self.fine_fusion(
            torch.cat(
                (
                    class_embs,
                    z,
                    self.box_embeddings(symbol_scaffolds),
                ),
                dim=1,
            )
        )

        intra_edges = hierarchy["intra_edges"]
        if intra_edges.numel():
            fine_rel = self.rel_embeddings_decoder(intra_edges[:, 1])
            fine_hidden, _ = self.gconv_symbol(
                fine_hidden, fine_rel, intra_edges[:, [0, 2]]
            )

        relative_pred = torch.sigmoid(self.mlp_box_relative(fine_hidden))
        box_pred = _relative_to_scaffold(relative_pred, symbol_scaffolds)
        return box_pred, unit_boxes

    def forward(self, objs, boxes, triples, obj_to_img=None, hierarchy=None):
        if obj_to_img is None:
            obj_to_img = torch.zeros_like(objs)
        if hierarchy is None:
            hierarchy = self.build_hierarchy(
                objs, triples, boxes, obj_to_img
            )
            hierarchy = hierarchy_to_device(hierarchy, objs.device)

        mean, log_variance = self.encoder(
            objs, boxes, triples, obj_to_img=obj_to_img
        )
        z = self.reparameterize(mean, log_variance)
        box_pred, scaffold_pred = self.decoder(objs, z, triples, hierarchy)
        return mean, log_variance, box_pred, scaffold_pred

    @torch.no_grad()
    def sample(
        self,
        objs,
        triples,
        obj_to_img=None,
        hierarchy=None,
        device=None,
    ):
        if device is None:
            device = objs.device
        if obj_to_img is None:
            obj_to_img = torch.zeros_like(objs)
        if hierarchy is None:
            hierarchy = self.build_hierarchy(
                objs, triples, None, obj_to_img
            )
            hierarchy = hierarchy_to_device(hierarchy, device)

        dtype = next(self.parameters()).dtype
        z = torch.randn(
            objs.size(0), self.latent_dim, device=device, dtype=dtype
        )
        return self.decoder(objs, z, triples, hierarchy)
