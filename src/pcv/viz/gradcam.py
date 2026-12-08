"""Architecture-agnostic Grad-CAM for timm models (CNN NCHW, NHWC e.g. Swin, ViT tokens)."""
from __future__ import annotations

import numpy as np

from ..models.classifiers import unwrap


def _to_nchw(feats, model):
    """Bring forward_features output to (B, C, H, W); returns (tensor, ok)."""
    import torch

    nf = getattr(model, "num_features", None)
    if feats.ndim == 4:
        if nf is not None and feats.shape[1] != nf and feats.shape[-1] == nf:
            return feats.permute(0, 3, 1, 2), True
        return feats, True
    if feats.ndim == 3:  # ViT tokens (B, N, C)
        npt = getattr(model, "num_prefix_tokens", 1)
        tok = feats[:, npt:, :]
        s = int(round(tok.shape[1] ** 0.5))
        if s * s != tok.shape[1]:
            return feats, False
        return tok.transpose(1, 2).reshape(tok.shape[0], tok.shape[2], s, s), True
    return feats, False


def gradcam(model, x, target_class: int = 1) -> np.ndarray | None:
    """x: (B,3,H,W) tensor on the model's device. Returns (B,h,w) CAMs in [0,1] or None."""
    import torch

    m = unwrap(model).eval()
    if not hasattr(m, "forward_features") or not hasattr(m, "forward_head"):
        return None
    with torch.enable_grad():
        feats = m.forward_features(x)
        feats.retain_grad()
        logits = m.forward_head(feats)
        m.zero_grad(set_to_none=True)
        logits[:, target_class].sum().backward()
        f, ok1 = _to_nchw(feats, m)
        g, ok2 = _to_nchw(feats.grad, m)
        if not (ok1 and ok2):
            return None
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * f).sum(1)).detach().float()
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return cam.cpu().numpy()
