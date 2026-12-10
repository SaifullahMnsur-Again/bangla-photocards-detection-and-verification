"""Phase 3 models: real vs fake photocard from its visual appearance.

    TimmMLP      a timm backbone (global-pooled features) + MLP head. "EfficientNet-B0 + MLP" is
                 TimmMLP("efficientnet_b0"). Exposes forward_features / forward_head for Grad-CAM.
    TimmMSMLP    the same backbone and MLP, but the MLP sees several stages (fine texture -> layout), each
                 pooled by average AND max (global level + strongest local evidence) -> multi-scale CNN + MLP.
    PatchMIL     the same backbone on native-resolution patches; image score = mean of the patch
                 log-probabilities. Optional SRM noise-residual channels (fixed high-pass filters) expose
                 editing / re-compression traces that colour images hide.
    FusionNet    one shared backbone on the full card and on K part crops (title, photo, date, ...);
                 features + part-presence flags -> MLP. Uses everything phase 2 localises.
    MLPHead      small head on frozen foundation-model embeddings (DINOv2, SigLIP, ...).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(d_in: int, hidden: int = 256, drop: float = 0.3, n_out: int = 2) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(drop), nn.Linear(d_in, hidden), nn.GELU(),
                         nn.Dropout(drop), nn.Linear(hidden, n_out))


def _backbone(timm_name: str, pretrained: bool = True, in_chans: int = 3, **kw):
    import timm

    return timm.create_model(timm_name, pretrained=pretrained, num_classes=0, in_chans=in_chans, **kw)


class TimmMLP(nn.Module):
    def __init__(self, timm_name: str, pretrained: bool = True, hidden: int = 256, drop: float = 0.3,
                 drop_rate: float = 0.2, **kw):
        super().__init__()
        self.backbone = _backbone(timm_name, pretrained, drop_rate=drop_rate, **kw)
        self.num_features = self.backbone.num_features
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
        self.pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {})
        self.head = mlp(self.num_features, hidden, drop)

    def get_classifier(self):
        return self.head

    def forward_features(self, x):
        return self.backbone.forward_features(x)

    def forward_head(self, feats):
        return self.head(self.backbone.forward_head(feats, pre_logits=True))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class TimmMSMLP(nn.Module):
    """Multi-scale CNN + MLP = the TimmMLP baseline PLUS intermediate stages.
    The final pooled features (exactly what TimmMLP uses) are kept; outputs of `stages` (timm feature_info indices,
    fine texture -> mid-level) are tapped with forward hooks, each pooled by average (global level of a cue) and max
    (its strongest local occurrence: one badly pasted logo is ~1 % of the card and vanishes in an average),
    -> LayerNorm -> Linear(proj) -> GELU, concatenated with the final features -> MLP. The difference to TimmMLP is
    therefore only what the low-level stages add. forward_features / forward_head kept for Grad-CAM."""

    def __init__(self, timm_name: str, pretrained: bool = True, stages=(1, 2, 3, 4), proj: int = 128,
                 hidden: int = 256, drop: float = 0.3, drop_rate: float = 0.2, **kw):
        super().__init__()
        self.backbone = _backbone(timm_name, pretrained, drop_rate=drop_rate, **kw)
        info = list(self.backbone.feature_info)
        sel = [info[i] for i in stages]
        self._taps: list = []
        for d in sel:
            self.backbone.get_submodule(d["module"]).register_forward_hook(self._tap)
        chans = [int(d["num_chs"]) for d in sel]
        self.pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {})
        self.num_features = self.backbone.num_features
        self.num_prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 1)
        self.projs = nn.ModuleList(nn.Sequential(nn.LayerNorm(2 * c), nn.Linear(2 * c, proj), nn.GELU()) for c in chans)
        self.head = mlp(self.num_features + proj * len(chans), hidden, drop)

    def _tap(self, module, inp, out):
        self._taps.append(out)

    def get_classifier(self):
        return nn.ModuleList([self.projs, self.head])

    def forward_features(self, x):
        self._taps = []
        return self.backbone.forward_features(x)

    def forward_head(self, feats):
        z = [p(torch.cat([f.float().mean((2, 3)), f.float().amax((2, 3))], 1)) for f, p in zip(self._taps, self.projs)]
        self._taps = []
        return self.head(torch.cat([self.backbone.forward_head(feats, pre_logits=True).float()] + z, 1))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class SRM(nn.Module):
    """Three fixed high-pass residual filters (SRM family) on the luminance -> 3 extra channels."""

    def __init__(self):
        super().__init__()
        k1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]]) / 4
        k2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2],
                           [-1, 2, -2, 2, -1]]) / 12
        k3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]) / 2
        self.register_buffer("k", torch.stack([k1, k2, k3]).float().unsqueeze(1))  # (3,1,5,5)

    def forward(self, x):
        y = (x * torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)).sum(1, True)
        r = F.conv2d(y, self.k.to(x.dtype), padding=2)
        return torch.clamp(r * 3.0, -3, 3)  # truncation as in SRM; scaled to the input's normalised range


class PatchMIL(nn.Module):
    """x: (B,3,S,S) one patch or (B,P,3,S,S) several patches of the same image -> (B,2) logits
    (log of the mean patch probability ~ mean of log-probs; returned as log-probs, valid CE logits)."""

    def __init__(self, timm_name: str, pretrained: bool = True, srm: bool = True, hidden: int = 256,
                 drop: float = 0.3, drop_rate: float = 0.2, **kw):
        super().__init__()
        self.srm = SRM() if srm else None
        self.backbone = _backbone(timm_name, pretrained, in_chans=6 if srm else 3, drop_rate=drop_rate, **kw)
        self.num_features = self.backbone.num_features
        self.pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {})
        self.head = mlp(self.num_features, hidden, drop)

    def get_classifier(self):
        return self.head

    def _one(self, x):
        if self.srm is not None:
            x = torch.cat([x, self.srm(x)], 1)
        return self.head(self.backbone(x))

    def forward(self, x):
        if x.ndim == 4:
            return self._one(x)
        B, P = x.shape[:2]
        logp = F.log_softmax(self._one(x.flatten(0, 1)).float(), -1).view(B, P, -1)
        return logp.mean(1)


class FusionNet(nn.Module):
    """{full: (B,3,S,S), crops: (B,K,3,c,c), present: (B,K)} -> (B,2)."""

    def __init__(self, timm_name: str, n_crops: int, pretrained: bool = True, hidden: int = 512, drop: float = 0.3,
                 drop_rate: float = 0.2, **kw):
        super().__init__()
        self.backbone = _backbone(timm_name, pretrained, drop_rate=drop_rate, **kw)
        d = self.num_features = self.backbone.num_features
        self.pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {})
        self.crop_proj = nn.Linear(d, d // 2)
        self.head = mlp(d + n_crops * (d // 2) + n_crops, hidden, drop)

    def get_classifier(self):
        return nn.ModuleList([self.crop_proj, self.head])

    def forward(self, x):
        f = self.backbone(x["full"])
        c = x["crops"]
        B, K = c.shape[:2]
        fc = self.crop_proj(self.backbone(c.flatten(0, 1))).view(B, K, -1)
        fc = fc * x["present"].to(fc.dtype).unsqueeze(-1)  # a missing part contributes nothing
        return self.head(torch.cat([f, fc.flatten(1), x["present"].to(f.dtype)], 1))


class MLPHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, drop: float = 0.3):
        super().__init__()
        self.head = mlp(d_in, hidden, drop)

    def forward(self, x):
        return self.head(x)


def build(spec: dict, pretrained: bool = True, n_crops: int = 0) -> nn.Module:
    """Model for a phase-3 spec (types cnn | patches | fusion)."""
    kw = dict(spec.get("timm_kwargs", {}) or {})
    common = dict(hidden=int(spec.get("head_hidden", 256)), drop=float(spec.get("head_dropout", 0.3)),
                  drop_rate=float(spec.get("drop_rate", 0.2)))
    t = spec["type"]
    if t == "cnn" and spec.get("head") == "multiscale":
        return TimmMSMLP(spec["timm"], pretrained, stages=tuple(spec.get("stages", (1, 2, 3, 4))),
                         proj=int(spec.get("stage_proj", 128)), **common, **kw)
    if t == "cnn":
        return TimmMLP(spec["timm"], pretrained, **common, **kw)
    if t == "patches":
        return PatchMIL(spec["timm"], pretrained, srm=bool(spec.get("srm", True)), **common, **kw)
    if t == "fusion":
        common["hidden"] = int(spec.get("head_hidden", 512))
        return FusionNet(spec["timm"], n_crops, pretrained, **common, **kw)
    raise ValueError(f"no torch model for type {t!r}")


def norm_stats(model) -> tuple[tuple, tuple]:
    cfg = getattr(model, "pretrained_cfg", None) or {}
    return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))
