import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photorepair as P  # noqa: E402

PARAMS = {"hmax": 2, "vmax": 2, "ri": 20, "mx": 20}


def _smooth(h=96, w=320):
    y, x = np.mgrid[0:h, 0:w]
    v = (60 + 0.3 * x + 0.5 * y).astype(np.uint8)
    return np.dstack([v, v, v])


def test_boundary_mismatch_extends_head_only_over_garbage():
    rgb = _smooth()
    k = 2  # interval rows 32..48
    rng = np.random.default_rng(0)
    for c in range(6, 12):  # garbage MCUs 6..11: blocky like wrong DC/AC, not pixel noise
        rgb[32:48, c * 16:(c + 1) * 16] = rng.integers(150, 255, 3)
    bad = [(k, 20, 12, 20)]  # decoder flagged only from MCU 12
    sm = P.mask_from_lost(320, 96, PARAMS, bad, 20, 20)
    m, n = P.mask_boundary_mismatch(Image.fromarray(rgb), bad, sm, PARAMS)
    assert n == 6
    assert m[40, 6 * 16 + 8] and m[40, 11 * 16 + 8]
    assert not m[40, 3 * 16 + 8]  # clean MCU left alone


def test_boundary_mismatch_tail_and_isolated_mcu():
    rgb = _smooth()
    rng = np.random.default_rng(1)
    for c in (10, 11, 17):  # tail garbage right after b=10, isolated garbage at 17
        rgb[32:48, c * 16:(c + 1) * 16] = rng.integers(150, 255, 3)
    bad = [(2, 20, 4, 10)]
    sm = P.mask_from_lost(320, 96, PARAMS, bad, 20, 20)
    m, n = P.mask_boundary_mismatch(Image.fromarray(rgb), bad, sm, PARAMS)
    assert n == 3
    assert all(m[40, c * 16 + 8] for c in (10, 11, 17))
    assert not m[40, 14 * 16 + 8]  # clean gap between walk end and isolated MCU


def test_boundary_mismatch_skips_short_restart_intervals():
    rgb = _smooth()
    rgb[32:48, 0:16] = 220  # head garbage the old guard would have masked
    bad = [(2, 4, 1, 4)]  # ri=4 MCUs: interval 2 is not MCU row 2
    sm = np.zeros((96, 320), np.uint8)
    m, n = P.mask_boundary_mismatch(Image.fromarray(rgb), bad, sm, {**PARAMS, "ri": 4, "mx": 20})
    assert m is None and n == 0


def test_boundary_mismatch_clean_image_is_untouched():
    rgb = _smooth()
    bad = [(2, 20, 12, 20)]
    sm = P.mask_from_lost(320, 96, PARAMS, bad, 20, 20)
    m, n = P.mask_boundary_mismatch(Image.fromarray(rgb), bad, sm, PARAMS)
    assert m is None and n == 0


def test_thin_strip_follows_diagonal_edge():
    h, w = 80, 200
    y, x = np.mgrid[0:h, 0:w]
    truth = np.where(x - 0.5 * y > 80, 200, 40).astype(np.uint8)
    truth = np.dstack([truth] * 3)
    mask = np.zeros((h, w), np.uint8)
    mask[30:50, 20:180] = 255
    flat = truth.copy()
    flat[mask > 0] = 120  # stand-in for a featureless LaMa fill
    out = P.fill_thin_strips(truth.copy(), flat, mask)
    err = np.abs(out.astype(int) - truth.astype(int))[mask > 0].mean()
    assert err < 15, err
