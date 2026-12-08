"""Fast tests (no GPU, no dataset needed except where marked)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pcv.config import _expand_dotted, deep_merge, load_config
from pcv.data.photocards import Box, parse_source, read_yolo_labels
from pcv.eval import metrics as M
from pcv.paths import REPO_ROOT


def test_parse_source():
    assert parse_source("batch_2_image_10_anwar-tv_anwartvnews2_42_42.jpg") == "anwar-tv"
    assert parse_source("batch_13_image_15_daily-star_DailyStarNews_79_366.jpg") == "daily-star"
    assert parse_source("random.jpg") == "unknown"


def test_box_to_xyxy_clips():
    b = Box(2, 0.5, 0.5, 1.2, 0.5)
    assert b.to_xyxy(100, 200) == (0, 50, 100, 150)


def test_read_yolo(tmp_path: Path):
    f = tmp_path / "a.txt"
    f.write_text("8 0.5 0.5 1 1\n2 0.4 0.3 0.2 0.1\n\n")
    boxes = read_yolo_labels(f)
    assert [b.name for b in boxes] == ["photocard", "image"]
    assert read_yolo_labels(tmp_path / "missing.txt") == []


def test_config_overrides():
    assert _expand_dotted({"train.epochs": 3}) == {"train": {"epochs": 3}}
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 5}}) == {"a": {"b": 5, "c": 2}}
    cfg = load_config("phases/phase1_gate/config.yaml", {"train.epochs": 2})
    assert cfg.train.epochs == 2 and cfg.train.lr == 3e-4
    assert len(cfg.tiers.edge.models) >= 3


def test_thresholds():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(200), np.zeros(200)].astype(int)
    p = np.r_[rng.uniform(0.3, 1, 200), rng.uniform(0, 0.7, 200)]
    t = M.threshold_at_recall(y, p, 0.99)
    assert M.binary_metrics(y, p, t)["recall"] >= 0.99
    t2 = M.threshold_at_precision(y, p, 0.95)
    assert M.binary_metrics(y, p, t2)["precision"] >= 0.95
    m = M.binary_metrics(y, p, 0.5)
    assert m["tp"] + m["fn"] == 200 and 0.5 < m["roc_auc"] <= 1


def test_mcnemar_identical():
    y = np.array([0, 1, 1, 0])
    assert M.mcnemar(y, y, y)["p_value"] == 1.0


def test_family_of():
    from pcv.data.gate import family_of

    assert family_of("batch_2_image_10_anwar-tv_anwartvnews2_42_42.jpg") == ("v1-outlets", "anwar-tv")
    assert family_of("facebook-phase-1_not_photocard_1782_groups_1336_02037.jpg") == ("facebook-phase-1", "groups")
    assert family_of("facebook_phase_2_is_photocard_0025_prothomaluu_011_00024.jpg") == ("facebook-phase-2", "prothomaluu")
    assert family_of("x.jpg")[0] == "other"


def test_assign_splits_follows_v1_and_stratifies():
    from pcv.data.gate import assign_splits

    df = pd.DataFrame({"name": [f"f{i}.jpg" for i in range(200)] + ["v1.jpg"],
                       "label": [i % 2 for i in range(200)] + [1], "family": ["a"] * 201})
    out = assign_splits(df, {"v1.jpg": "test"}, (0.7, 0.15, 0.15), seed=0)
    assert out.loc[out.name == "v1.jpg", "split"].item() == "test"
    assert out.split.notna().all()
    assert 0.6 < (out.split == "train").mean() < 0.8


PO = REPO_ROOT / "dataset" / "photocard-or-not-dataset"
V1 = REPO_ROOT / "dataset" / "classification-detection-dataset-v1"


@pytest.mark.skipif(not (PO.exists() and V1.exists()), reason="local datasets not present")
def test_gate_index_real_data():
    from pcv.data.gate import build_gate_index

    cfg = load_config("phases/phase1_gate/config.yaml")
    g, rep, conflicts = build_gate_index(cfg.data, PO, pd.read_csv(V1 / "metadata.csv"), logger=None)
    assert set(g.label) == {0, 1} and g.split.notna().all()
    assert g.group.is_unique  # no duplicate images left
    assert rep["conflicting_images"] == len(set(conflicts.group))
