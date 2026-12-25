import torch

from models.eval_model import Character_Net


class ContentScore:
    """Character-classification accuracy for online handwriting trajectories."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, logits, targets):
        targets = targets.reshape(-1).to(logits.device).long()
        predictions = logits.argmax(dim=1)
        self.correct += (predictions == targets).sum().item()
        self.total += targets.numel()

    def compute(self):
        if self.total == 0:
            return 0.0
        return self.correct / self.total


def build_content_classifier(num_class, pretrained_model="", device=None):
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = Character_Net(nclass=num_class).to(device)
    if pretrained_model:
        state = torch.load(pretrained_model, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def evaluate_content_score(model, data_loader, device=None):
    device = torch.device(
        device or next(model.parameters()).device
    )
    metric = ContentScore()
    for data in data_loader:
        coords = data["coords"].to(device)
        if coords.ndim == 3 and coords.shape[-1] == 5:
            coords = coords.transpose(1, 2)
        lengths = data["coords_len"].to(device).long().reshape(-1)
        targets = data["character_id"].to(device).reshape(-1)
        logits = model(coords, lengths)
        metric.update(logits, targets)
    return metric.compute()
