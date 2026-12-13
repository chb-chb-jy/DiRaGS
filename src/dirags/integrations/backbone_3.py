"""Load only the pinned Polyp-PVT definitions, without executing Train.py."""
from functools import lru_cache, partial
import inspect
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from .registry import profile
from .source import definitions, source_path


@lru_cache(maxsize=1)
def modules():
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
    from timm.models.vision_transformer import _cfg

    spec = profile("backbone_3")
    def load(part, names, **extra):
        path = source_path("DIRAGS_BACKBONE_3_ROOT", spec[part + "_file"])
        return definitions(path, set(names.split()), dict(torch=torch, nn=nn, F=F, **extra),
                           expected=spec[part + "_sha256"])

    encoder = load("encoder", "Mlp Attention Block OverlapPatchEmbed "
                   "PyramidVisionTransformerImpr DWConv pvt_v2_b2",
                   partial=partial, math=math, DropPath=DropPath, to_2tuple=to_2tuple,
                   trunc_normal_=trunc_normal_, _cfg=_cfg, register_model=lambda cls: cls)
    network = load("model", "BasicConv2d CFM GCN SAM ChannelAttention SpatialAttention PolypPVT",
                   pvt_v2_b2=encoder.pvt_v2_b2)
    return network, load("loss", "structure_loss").structure_loss


def build_model(pretrained=None):
    network, _ = modules()
    state = {}
    if pretrained is not None:
        if Path(pretrained).name != "pvt_v2_b2.pth":
            raise ValueError("Expected the PVTv2-B2 ImageNet initialization pvt_v2_b2.pth")
        options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
        state = torch.load(pretrained, map_location="cpu", **options)
        if not isinstance(state, dict) or not state:
            raise ValueError("Expected a plain ImageNet state dictionary")

    # Redirect only the external constructor's hard-coded load. Evaluation
    # loads a complete selected model immediately after construction.
    class ConstructorTorch:
        def __getattr__(self, key):
            return getattr(torch, key)

        def load(self, path):
            if path != "./pretrained_pth/pvt_v2_b2.pth":
                raise ValueError("Unexpected Polyp-PVT weight path")
            return state

    with patch.object(network, "torch", ConstructorTorch()):
        model = network.PolypPVT(channel=32)
    if pretrained is not None:
        expected = model.backbone.state_dict()
        if set(expected) - set(state) or set(state) - set(expected) - {"head.weight", "head.bias"}:
            raise ValueError("Unexpected or missing PVTv2-B2 tensors")
        for key, tensor in expected.items():
            if (state[key].shape != tensor.shape or not torch.isfinite(tensor).all()
                    or not torch.equal(state[key], tensor)):
                raise ValueError(f"Invalid encoder initialization: {key}")
    return model.cpu()


def check_loss():
    # Preserve the CPU random draws made by the original preflight
    # before decoder initialization, as well as the upstream legacy BCE behavior.
    _, loss = modules()
    mask = (torch.rand(2, 1, 48, 48) > .5).float()
    for target in (mask, F.avg_pool2d(mask, 3, 1, 1)):
        logits = torch.randn_like(target, requires_grad=True)
        value = loss(logits, target)
        grad, = torch.autograd.grad(value, logits)
        if not torch.isfinite(value) or not torch.isfinite(grad).all():
            raise FloatingPointError("Nonfinite Polyp-PVT structure loss or gradient")
