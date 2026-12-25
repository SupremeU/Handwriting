import torch

from models.eval_model import offline_style


class StyleScore:
    """Writer-classification accuracy for groups of reference images."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, logits, targets):
        if logits.ndim == 3:
            logits = logits.mean(dim=1)
        targets = targets.reshape(-1).to(logits.device).long()
        predictions = logits.argmax(dim=1)
        self.correct += (predictions == targets).sum().item()
        self.total += targets.numel()

    def compute(self):
        if self.total == 0:
            return 0.0
        return self.correct / self.total


def build_style_classifier(num_class, pretrained_model="", device=None):
    device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = offline_style(num_class=num_class).to(device)
    if pretrained_model:
        state = torch.load(pretrained_model, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def evaluate_style_score(model, data_loader, device=None):
    device = torch.device(
        device or next(model.parameters()).device
    )
    metric = StyleScore()
    for images, labels in data_loader:
        logits = model(images.to(device))
        metric.update(logits, labels.to(device))
    return metric.compute()
