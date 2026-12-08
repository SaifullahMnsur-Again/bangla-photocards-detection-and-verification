"""Index of the photocard dataset (classification-detection-dataset-v1).

Layout:
    <root>/metadata.csv            image_id,split,is_fake
    <root>/dataset.yaml            YOLO config (nc=11)
    <root>/{train,val,test}/images/*.jpg
    <root>/{train,val,test}/labels/*.txt   YOLO: cls xc yc w h (normalised)

Shared by every phase. NOTE: ``is_fake`` is the *authenticity* label (real vs fake
photocard), it is NOT "photocard vs non-photocard" — every image here is a photocard.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..paths import find_input

CLASS_NAMES = ["source", "source_logo", "image", "title", "text", "date", "url", "ad", "photocard", "qr_code", "speaker"]
CLS = {n: i for i, n in enumerate(CLASS_NAMES)}
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class Box:
    cls: int
    xc: float
    yc: float
    w: float
    h: float

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.cls]

    def to_xyxy(self, W: int, H: int, pad: float = 0.0) -> tuple[int, int, int, int]:
        """Pixel box, optionally padded by ``pad`` × box size, clipped to the image."""
        bw, bh = self.w * W, self.h * H
        cx, cy = self.xc * W, self.yc * H
        bw, bh = bw * (1 + pad), bh * (1 + pad)
        x1 = max(0, int(round(cx - bw / 2)))
        y1 = max(0, int(round(cy - bh / 2)))
        x2 = min(W, int(round(cx + bw / 2)))
        y2 = min(H, int(round(cy + bh / 2)))
        return x1, y1, x2, y2


def read_yolo_labels(path: str | Path) -> list[Box]:
    p = Path(path)
    if not p.exists():
        return []
    boxes = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        boxes.append(Box(int(float(parts[0])), *map(float, parts[1:5])))
    return boxes


def parse_source(image_id: str) -> str:
    """batch_2_image_10_anwar-tv_anwartvnews2_42_42.jpg -> 'anwar-tv'."""
    parts = Path(image_id).stem.split("_")
    if len(parts) > 4 and parts[0] == "batch" and parts[2] == "image":
        return parts[4]
    return "unknown"


def parse_batch(image_id: str) -> int:
    parts = Path(image_id).stem.split("_")
    try:
        return int(parts[1])
    except (IndexError, ValueError):
        return -1


def resolve_root(hint: str | None = None) -> Path:
    return find_input(["metadata.csv", "train/images"], hint=hint)


def load_index(root: str | Path | None = None, read_sizes: bool = True) -> pd.DataFrame:
    """One row per image: image_id, split, is_fake, source, batch, path, label_path,
    width, height, n_boxes, boxes (list[Box])."""
    root = Path(root) if root else resolve_root()
    meta = pd.read_csv(root / "metadata.csv")
    rows = []
    for r in meta.itertuples(index=False):
        split = str(r.split)
        img = root / split / "images" / r.image_id
        lbl = root / split / "labels" / (Path(r.image_id).stem + ".txt")
        boxes = read_yolo_labels(lbl)
        rows.append(
            dict(
                image_id=r.image_id,
                split=split,
                is_fake=int(r.is_fake),
                source=parse_source(r.image_id),
                batch=parse_batch(r.image_id),
                path=str(img),
                label_path=str(lbl),
                exists=img.exists(),
                n_boxes=len(boxes),
                boxes=boxes,
            )
        )
    df = pd.DataFrame(rows)
    missing = int((~df.exists).sum())
    if missing:
        raise FileNotFoundError(f"{missing} images listed in metadata.csv are missing under {root}")
    if read_sizes:
        from PIL import Image

        sizes = [Image.open(p).size for p in df.path]
        df["width"] = [s[0] for s in sizes]
        df["height"] = [s[1] for s in sizes]
    df.attrs["root"] = str(root)
    return df


def box_table(index: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per box (image_id, split, is_fake, source, cls, name, xc, yc, w, h, area)."""
    recs = []
    for r in index.itertuples(index=False):
        for b in r.boxes:
            recs.append(
                dict(image_id=r.image_id, split=r.split, is_fake=r.is_fake, source=r.source,
                     cls=b.cls, name=b.name, xc=b.xc, yc=b.yc, w=b.w, h=b.h, area=b.w * b.h)
            )
    return pd.DataFrame(recs)


def dataset_summary(index: pd.DataFrame) -> dict:
    """Numbers for the paper's dataset section."""
    bt = box_table(index)
    out = {
        "n_images": int(len(index)),
        "split_counts": index.split.value_counts().to_dict(),
        "split_x_is_fake": {f"{s}|{f}": int(n) for (s, f), n in index.groupby(["split", "is_fake"]).size().items()},
        "source_x_is_fake": {f"{s}|{f}": int(n) for (s, f), n in index.groupby(["source", "is_fake"]).size().items()},
        "box_counts_by_class": bt.name.value_counts().to_dict() if len(bt) else {},
        "boxes_per_image_mean": float(index.n_boxes.mean()),
    }
    if "width" in index:
        out["width_stats"] = index.width.describe().round(1).to_dict()
        out["height_stats"] = index.height.describe().round(1).to_dict()
    # confound check: is the label fully determined by source?
    purity = index.groupby("source").is_fake.agg(lambda s: max(s.mean(), 1 - s.mean()))
    out["label_source_purity"] = purity.round(4).to_dict()
    out["label_fully_determined_by_source"] = bool((purity == 1.0).all())
    return out
