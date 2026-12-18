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


def _saturated_wall():
    rgb = np.empty((256, 320, 3), np.uint8)
    rgb[:] = (250, 170, 20)  # a lit orange wall: saturated, bright, flat
    return rgb


def test_healthy_saturated_wall_is_not_damage():
    assert P.reconstruct_pixels(Image.fromarray(_saturated_wall())) is None


def test_only_lost_pixels_are_rebuilt_even_when_forced():
    rgb, lost = _saturated_wall(), np.zeros((256, 320), np.uint8)
    lost[100:116, 40:200] = 255
    rgb[lost > 0] = (0, 90, 255)
    get_lama, get_gfpgan = P._get_lama, P._get_gfpgan
    P._get_lama = P._get_gfpgan = lambda: None
    try:
        res, share, _engine, mask, _log = P.reconstruct_pixels(Image.fromarray(rgb), lost, force=True)
    finally:
        P._get_lama, P._get_gfpgan = get_lama, get_gfpgan
    assert np.array_equal(mask, lost)
    assert share == (lost > 0).mean()
    assert np.abs(np.asarray(res).astype(int) - (250, 170, 20)).max() < 8


def test_lama_sees_the_whole_photo_without_the_garbage():
    seen = []

    def lama(im, mask):
        seen.append((np.asarray(im), np.asarray(mask)))
        return im

    rgb, mask = np.full((3000, 4000, 3), 200, np.uint8), np.zeros((3000, 4000), np.uint8)
    mask[1000:1400, 500:3500] = 255
    rgb[mask > 0] = (0, 0, 255)
    out = P.lama_inpaint(lama, rgb, mask)
    (im, m), = seen
    assert out.shape == rgb.shape and max(im.shape) == P.LAMA_SIDE
    assert np.abs(im[m == 0].astype(int) - 200).max() <= 1


def test_flat_black_is_damage_only_if_decoding_stopped():
    rgb = np.random.default_rng(1).integers(60, 200, (256, 320, 3), np.uint8)
    rgb[150:] = 0
    assert P.reconstruct_pixels(Image.fromarray(rgb)) is None
    get_lama, get_gfpgan = P._get_lama, P._get_gfpgan
    P._get_lama = P._get_gfpgan = lambda: None
    try:
        share = P.reconstruct_pixels(Image.fromarray(rgb), incomplete=True)[1]
    finally:
        P._get_lama, P._get_gfpgan = get_lama, get_gfpgan
    assert share > 0.35
