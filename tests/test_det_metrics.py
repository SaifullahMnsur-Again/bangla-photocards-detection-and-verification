"""Detection evaluator sanity checks (numpy/pandas only)."""
import numpy as np
import pandas as pd

from pcv.eval import det_metrics as DM


def _gt():
    return pd.DataFrame({"image_id": ["a", "a", "b"], "cls": [0, 1, 0],
                         "x1": [10, 100, 20], "y1": [10, 100, 20], "x2": [60, 200, 90], "y2": [60, 150, 80]})


def test_perfect_predictions_give_ap_1():
    gt = _gt()
    pred = gt.assign(score=0.9)
    m = DM.match(gt, pred, ["a", "b"], 2)
    res = DM.evaluate(m, ["c0", "c1"], DM.best_f1_thresholds(m))
    assert abs(res["summary"]["map"] - 1.0) < 1e-9
    assert abs(res["summary"]["f1"] - 1.0) < 1e-9


def test_no_predictions_give_ap_0_and_absent_class_is_nan():
    m = DM.match(_gt(), pd.DataFrame(columns=["image_id", "cls", "score", "x1", "y1", "x2", "y2"]), ["a", "b"], 3)
    ap = DM.ap_table(m)
    assert np.all(ap[:2] == 0) and np.all(np.isnan(ap[2]))


def test_false_positive_ranked_first_lowers_ap():
    gt = _gt()[lambda d: d.cls == 0]
    fp = pd.DataFrame({"image_id": ["a"], "cls": [0], "score": [0.99], "x1": [300], "y1": [300], "x2": [350], "y2": [350]})
    pred = pd.concat([gt.assign(score=0.5), fp])
    m = DM.match(gt, pred, ["a", "b"], 1)
    ap50 = DM.ap_table(m)[0, 0]
    assert 0.5 < ap50 < 1.0  # precision 0.5 then 2/3 at recall 0.5 / 1.0


def test_duplicate_detection_is_a_false_positive():
    gt = _gt()[lambda d: d.image_id == "b"]
    pred = pd.concat([gt.assign(score=0.9), gt.assign(score=0.8)])
    m = DM.match(gt, pred, ["b"], 1)
    assert m.tp[0][:, 0].tolist() == [True, False]


def test_confusion_counts_misses_and_background():
    gt = _gt()
    pred = pd.DataFrame({"image_id": ["a", "b"], "cls": [1, 0], "score": [0.9, 0.9],
                         "x1": [10, 500], "y1": [10, 500], "x2": [60, 550], "y2": [60, 550]})
    M = DM.confusion(gt, pred, ["a", "b"], 2, {0: 0.5, 1: 0.5})
    assert M[0, 1] == 1        # true class 0 predicted as 1
    assert M[1, 2] == 1        # class-1 box missed
    assert M[0, 2] == 1        # image b box missed
    assert M[2, 0] == 1        # background predicted as class 0


def test_bootstrap_is_paired_and_finite():
    gt = _gt()
    ms = {"x": DM.match(gt, gt.assign(score=0.9), ["a", "b"], 2),
          "y": DM.match(gt, gt.assign(score=0.9), ["a", "b"], 2)}
    bs = DM.bootstrap(ms, B=20)
    assert np.allclose(bs["x"]["map"], bs["y"]["map"])
