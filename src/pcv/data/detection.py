"""Phase 2 dataset: classification-detection-dataset-v1 with 11 photocard part classes.

    build_det_index  metadata.csv + YOLO labels -> cleaned `images` and `boxes` tables + cleaning report
    export_yolo      cleaned labels + symlinked images -> an Ultralytics dataset (data.yaml)
    load_rgb         the ONE image loader used everywhere in phase 2 (EXIF-aware, alpha flattened on white)

Box cleaning (all counted in the report):
    * class id outside 0..10                       -> dropped
    * non-finite coordinates                        -> dropped
    * coordinates outside the image                 -> clipped to the image
    * width or height < ``min_box_px`` pixels      -> dropped (degenerate / zero-area labels)
    * same class, IoU > ``dup_iou`` in one image   -> duplicates dropped
Image cleaning: byte-identical images (MD5) inside one split keep one copy; an image whose copy is in
an EARLIER split (train < val < test) is dropped from the later split so evaluation never sees a
training image (``cross_split_duplicates: drop``).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .photocards import CLASS_NAMES, SPLITS, parse_source

SPLIT_ORDER = {s: i for i, s in enumerate(SPLITS)}
COCO_SMALL, COCO_MEDIUM = 32 ** 2, 96 ** 2  # COCO pixel-area buckets


# ---------------------------------------------------------------- image io
def image_size(path) -> tuple[tuple[int, int], int]:
    """((width, height) as displayed, i.e. after EXIF orientation, EXIF orientation tag)."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            o = im.getexif().get(0x0112, 1)
        except Exception:
            o = 1
    return ((h, w) if o in (5, 6, 7, 8) else (w, h)), o


def load_rgb(path, max_side: int | None = None):
    """PIL RGB image, EXIF-transposed, transparency flattened on white; optionally downscaled."""
    from PIL import Image, ImageOps

    im = Image.open(path)
    if max_side:
        im.draft("RGB", (max_side, max_side))  # fast JPEG downscale while decoding
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return im


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)


# ---------------------------------------------------------------- index
def resolve_det_root(dcfg: dict) -> Path:
    from ..paths import find_input

    return find_input(["metadata.csv", "train/images"], hint=dcfg.get("root_hint"))


def build_det_index(dcfg: dict, root: Path, seed: int = 42, log=print, cache_dir: Path | None = None):
    """-> (images, boxes, report, dropped_boxes, duplicates).

    images: image_id, split, is_fake, source, path, width, height, exif_orientation, md5, n_boxes
    boxes : image_id, split, cls, name, xc, yc, w, h (normalised) + x1, y1, x2, y2, area_px (pixels), rel_area
    """
    from concurrent.futures import ThreadPoolExecutor

    from .gate import hash_files

    n_cls = len(CLASS_NAMES)
    min_px = float(dcfg.get("min_box_px", 2))
    dup_iou = float(dcfg.get("dup_iou", 0.95))
    meta = pd.read_csv(root / "metadata.csv")
    meta["split"] = meta["split"].astype(str)
    assert meta.image_id.is_unique, "image_id is not unique in metadata.csv"
    meta["path"] = [str(root / s / "images" / i) for s, i in zip(meta.split, meta.image_id)]
    missing = [p for p in meta.path if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images in metadata.csv are missing, e.g. {missing[:3]}")
    with ThreadPoolExecutor(32) as ex:
        sizes = list(ex.map(image_size, meta.path))
    meta["width"] = [s[0][0] for s in sizes]
    meta["height"] = [s[0][1] for s in sizes]
    meta["exif_orientation"] = [s[1] for s in sizes]
    meta["source"] = meta.image_id.map(parse_source)
    meta["is_fake"] = meta.is_fake.astype(int)

    # ---- boxes
    recs, dropped = [], []
    counts = {"boxes_raw": 0, "bad_class": 0, "non_finite": 0, "clipped": 0, "degenerate": 0, "duplicate": 0}
    for r in meta.itertuples(index=False):
        lbl = root / r.split / "labels" / (Path(r.image_id).stem + ".txt")
        lines = lbl.read_text(encoding="utf-8").splitlines() if lbl.exists() else []
        W, H = r.width, r.height
        kept = []
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                continue
            counts["boxes_raw"] += 1
            try:
                c = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                counts["non_finite"] += 1
                dropped.append(dict(image_id=r.image_id, split=r.split, reason="unparsable", line=ln))
                continue
            if not 0 <= c < n_cls:
                counts["bad_class"] += 1
                dropped.append(dict(image_id=r.image_id, split=r.split, reason="bad_class", line=ln))
                continue
            if not np.all(np.isfinite([xc, yc, w, h])):
                counts["non_finite"] += 1
                dropped.append(dict(image_id=r.image_id, split=r.split, reason="non_finite", line=ln))
                continue
            x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
            cx1, cy1, cx2, cy2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
            if max(abs(cx1 - x1), abs(cy1 - y1), abs(cx2 - x2), abs(cy2 - y2)) > 1e-4:
                counts["clipped"] += 1
            if (cx2 - cx1) * W < min_px or (cy2 - cy1) * H < min_px:
                counts["degenerate"] += 1
                dropped.append(dict(image_id=r.image_id, split=r.split, reason="degenerate", line=ln))
                continue
            kept.append((c, cx1, cy1, cx2, cy2))
        # duplicates: same class, near-identical box
        final = []
        for b in kept:
            if any(f[0] == b[0] and _iou_xyxy(np.array([b[1:]]), np.array([f[1:]]))[0, 0] > dup_iou for f in final):
                counts["duplicate"] += 1
                dropped.append(dict(image_id=r.image_id, split=r.split, reason="duplicate",
                                    line=" ".join(f"{v:.6f}" for v in b)))
                continue
            final.append(b)
        for c, x1, y1, x2, y2 in final:
            recs.append(dict(image_id=r.image_id, split=r.split, cls=c, name=CLASS_NAMES[c],
                             xc=(x1 + x2) / 2, yc=(y1 + y2) / 2, w=x2 - x1, h=y2 - y1,
                             x1=x1 * W, y1=y1 * H, x2=x2 * W, y2=y2 * H))
    boxes = pd.DataFrame(recs, columns=["image_id", "split", "cls", "name", "xc", "yc", "w", "h",
                                        "x1", "y1", "x2", "y2"])
    boxes["area_px"] = (boxes.x2 - boxes.x1) * (boxes.y2 - boxes.y1)
    boxes["rel_area"] = boxes.w * boxes.h
    boxes["size"] = np.where(boxes.area_px < COCO_SMALL, "small", np.where(boxes.area_px < COCO_MEDIUM, "medium", "large"))

    # ---- image duplicates (MD5)
    meta["md5"] = hash_files(list(meta.path), cache_dir=cache_dir, log=log)
    meta["_o"] = meta.split.map(SPLIT_ORDER)
    meta = meta.sort_values(["_o", "image_id"]).reset_index(drop=True)
    first = meta.groupby("md5").head(1).set_index("md5")
    dup_rows = []
    keep = np.ones(len(meta), bool)
    policy = dcfg.get("cross_split_duplicates", "drop")
    for i, r in enumerate(meta.itertuples(index=False)):
        f = first.loc[r.md5]
        if f.image_id == r.image_id:
            continue
        kind = "within_split" if f.split == r.split else "cross_split"
        dup_rows.append(dict(image_id=r.image_id, split=r.split, duplicate_of=f.image_id, of_split=f.split, kind=kind))
        if kind == "within_split" or policy == "drop":
            keep[i] = False
    dups = pd.DataFrame(dup_rows, columns=["image_id", "split", "duplicate_of", "of_split", "kind"])
    images = meta[keep].drop(columns="_o").reset_index(drop=True)
    boxes = boxes[boxes.image_id.isin(set(images.image_id))].reset_index(drop=True)
    images["n_boxes"] = images.image_id.map(boxes.groupby("image_id").size()).fillna(0).astype(int)

    rep = {
        "root": str(root),
        "n_images_raw": int(len(meta)),
        "n_images_clean": int(len(images)),
        "images_per_split": images.split.value_counts().reindex(list(SPLITS)).fillna(0).astype(int).to_dict(),
        "duplicates_within_split_removed": int((dups.kind == "within_split").sum()) if len(dups) else 0,
        "duplicates_cross_split": int((dups.kind == "cross_split").sum()) if len(dups) else 0,
        "cross_split_policy": policy,
        "exif_rotated_images": int((images.exif_orientation.isin([5, 6, 7, 8])).sum()),
        "images_without_boxes": int((images.n_boxes == 0).sum()),
        **{f"box_{k}": int(v) for k, v in counts.items()},
        "boxes_clean": int(len(boxes)),
        "min_box_px": min_px,
        "dup_iou": dup_iou,
    }
    log(f"[det] images {rep['n_images_raw']} -> {rep['n_images_clean']} | boxes {counts['boxes_raw']} -> {len(boxes)} "
        f"(degenerate {counts['degenerate']}, duplicate {counts['duplicate']}, clipped {counts['clipped']}) | "
        f"duplicate images: {rep['duplicates_within_split_removed']} within split, "
        f"{rep['duplicates_cross_split']} across splits ({policy})")
    dropped = pd.DataFrame(dropped, columns=["image_id", "split", "reason", "line"])
    return images, boxes, rep, dropped, dups


def debug_subset(images: pd.DataFrame, boxes: pd.DataFrame, frac: float, seed: int):
    parts = [g.sample(max(8, int(round(len(g) * frac))), random_state=seed) if len(g) > 8 else g
             for _, g in images.groupby("split")]
    im = pd.concat(parts).sort_values(["split", "image_id"]).reset_index(drop=True)
    return im, boxes[boxes.image_id.isin(set(im.image_id))].reset_index(drop=True)


# ---------------------------------------------------------------- tables
def class_table(images: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Per class × split: instances and images containing it, + size buckets (all splits)."""
    rows = []
    for c, name in enumerate(CLASS_NAMES):
        b = boxes[boxes.cls == c]
        r = {"cls": c, "class": name}
        for s in SPLITS:
            bs = b[b.split == s]
            r[f"{s}_instances"] = len(bs)
            r[f"{s}_images"] = bs.image_id.nunique()
        r["total_instances"] = len(b)
        r["median_rel_area"] = float(b.rel_area.median()) if len(b) else np.nan
        r["median_aspect_w_h"] = float((b.w * images.set_index("image_id").width.reindex(b.image_id).to_numpy()
                                        / np.maximum(b.h * images.set_index("image_id").height.reindex(b.image_id).to_numpy(), 1e-9)
                                        ).median()) if len(b) else np.nan
        for sz in ("small", "medium", "large"):
            r[f"n_{sz}"] = int((b["size"] == sz).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def cooccurrence(boxes: pd.DataFrame) -> pd.DataFrame:
    """P(column class present | row class present), over images."""
    pres = pd.crosstab(boxes.image_id, boxes.cls).clip(upper=1).reindex(columns=range(len(CLASS_NAMES)), fill_value=0)
    n = pres.sum(0).to_numpy().astype(float)
    co = pres.T.to_numpy() @ pres.to_numpy()
    out = co / np.maximum(n[:, None], 1)
    return pd.DataFrame(out, index=CLASS_NAMES, columns=CLASS_NAMES)


# ---------------------------------------------------------------- yolo export
def export_yolo(images: pd.DataFrame, boxes: pd.DataFrame, root: Path) -> Path:
    """Ultralytics dataset under `root` (images symlinked, cleaned labels written). Returns data.yaml."""
    import yaml

    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    by_img = {k: g for k, g in boxes.groupby("image_id")}
    for s in SPLITS:
        (root / s / "images").mkdir(parents=True, exist_ok=True)
        (root / s / "labels").mkdir(parents=True, exist_ok=True)
    for r in images.itertuples(index=False):
        dst = root / r.split / "images" / r.image_id
        try:
            os.symlink(r.path, dst)
        except OSError:
            shutil.copyfile(r.path, dst)
        g = by_img.get(r.image_id)
        txt = "" if g is None else "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                                             for c, x, y, w, h in zip(g.cls, g.xc, g.yc, g.w, g.h))
        (root / r.split / "labels" / (Path(r.image_id).stem + ".txt")).write_text(txt, encoding="utf-8")
    data = {"path": str(root), "train": "train/images", "val": "val/images", "test": "test/images",
            "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    y = root / "data.yaml"
    y.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return y
