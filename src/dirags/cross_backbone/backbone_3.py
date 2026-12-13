"""Polyp-PVT supervised training and two-head inference, seed 42."""
import torch
from ..integrations.backbone_3 import modules
from .backbone_1 import build_pseudo, paired_forward, resize_training_batch


def heads(outputs, shape):
    if (not isinstance(outputs, (tuple, list)) or len(outputs) != 2
            or any(x.shape != shape for x in outputs)):
        raise ValueError("Expected two Polyp-PVT predictions on the input grid")
    return outputs


def supervised_loss(outputs, target):
    _, loss = modules()
    return sum(loss(x, target) for x in heads(outputs, target.shape))


def prediction(outputs, shape):
    first, second = heads(outputs, shape)
    logits = first + second
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite Polyp-PVT output")
    return logits.sigmoid() >= .5


def train_batch(model, optimizer, images, masks, names, config, epoch):
    pseudo = None
    if config["mode"] == "pdc":
        pseudo = build_pseudo(images, masks, names, training_seed=config["training_seed"], epoch=epoch-1)
    losses = []
    for size in config["training_sizes"]:
        optimizer.zero_grad(set_to_none=True)
        x, y = resize_training_batch(images, masks, size)
        if pseudo is None:
            loss = supervised_loss(model(x), y)
            loss.backward()
        else:
            xp, _ = resize_training_batch(pseudo, masks, size)
            with paired_forward(model, x, xp) as (clean, augmented):
                loss = .5 * (supervised_loss(clean, y) + supervised_loss(augmented, y))
                loss.backward()
            del clean, augmented
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError("Missing gradients or nonfinite update")
        margin = config["gradient_clip"]["margin"]
        for grad in grads:
            grad.clamp_(-margin, margin)
        optimizer.step()
        losses.append(loss.item())
        del loss, grads, grad
    return losses


def train_epoch(model, optimizer, loader, config, device, epoch):
    model.train()
    total = samples = steps = 0
    for batch in loader:
        images, masks = batch[:2]
        names = batch[2] if len(batch) == 3 else None
        losses = train_batch(model, optimizer, images.to(device), masks.to(device), names, config, epoch)
        total += sum(losses) / len(losses) * len(images)
        steps += len(losses)
        samples += len(images)
    if samples != 800 or steps != 600:
        raise RuntimeError("Expected 800 source images and 600 updates per epoch")
    return total / samples, steps


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    iou = dice = loss = count = 0
    for images, masks in loader:
        masks = masks.to(device)
        outputs = model(images.to(device))
        loss += supervised_loss(outputs, masks).item() * len(images)
        pred = prediction(outputs, masks.shape)
        true = masks >= .5
        dims = (1, 2, 3)
        intersection = (pred & true).sum(dims).float()
        union = (pred | true).sum(dims).float()
        area = pred.sum(dims).float() + true.sum(dims).float()
        iou += torch.where(union > 0, intersection / union, torch.ones_like(union)).sum().item()
        dice += torch.where(area > 0, 2 * intersection / area, torch.ones_like(area)).sum().item()
        count += len(images)
    if count != 100:
        raise RuntimeError("Expected 100 validation images")
    return dict(val_iou=iou/count, val_dice=dice/count, val_loss=loss/count)


class PredictionBridge(torch.nn.Module):
    """Keep the inclusive 0.5 decision when the shared evaluator uses argmax."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        mask = prediction(self.model(images), (len(images), 1, *images.shape[-2:])).float()
        return torch.cat((1 - mask, mask), dim=1)
