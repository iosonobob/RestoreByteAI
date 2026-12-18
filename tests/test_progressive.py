import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photorepair as P  # noqa: E402


def _progressive():
    y, x = np.mgrid[0:512, 0:512]
    rng = np.random.default_rng(3)
    base = np.dstack([60 + 0.2 * x, 90 + 0.2 * y, 140 - 0.1 * x]) + rng.normal(0, 3, (512, 512, 3))
    buf = io.BytesIO()
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=85, progressive=True)
    return buf.getvalue()


def _scans(data):
    return [s for s in P.jpeg_layout(data)[0] if s.marker is None]


def _pixels(data):
    im, complete = P.decode(data)
    assert complete
    return np.asarray(im.convert("RGB"), np.float32)


def test_healthy_progressive_is_untouched():
    good = _progressive()
    segs, _ = P.jpeg_layout(good)
    assert P.strip_fake_markers(good, segs) == good
    assert P.drop_broken_scans(good, segs) == (good, 0)
    assert P.repair_dc_scan(good, segs) is None


def test_fake_markers_do_not_split_or_kill_the_scan():
    good = _progressive()
    last = _scans(good)[-1]
    bad = bytearray(good)
    for k, m in enumerate((0xC5, 0xD3, 0xE1, 0xC4, 0xD9)):  # each one stops or confuses the decoder
        at = last.start + (k + 1) * (last.end - last.start) // 7
        bad[at:at + 2] = bytes([0xFF, m])
    bad = bytes(bad)
    segs, _ = P.jpeg_layout(bad)
    assert len([s for s in segs if s.marker is None]) == len(_scans(good))
    fixed = P.strip_fake_markers(bad, segs)
    assert np.abs(_pixels(fixed) - _pixels(good)).mean() < 5


def test_unreadable_table_drops_only_its_scan():
    good = _progressive()
    segs, _ = P.jpeg_layout(good)
    dht = [s for s in segs if s.marker == 0xC4][-1]
    bad = good[:dht.start + 5] + b"\xff" * 16 + good[dht.start + 21:]
    assert not P.decode(bad)[1]
    fixed, dropped = P.drop_broken_scans(bad, segs)
    assert dropped == 1
    assert np.abs(_pixels(fixed) - _pixels(good)).mean() < 5


def test_lost_bytes_in_dc_scan_cost_only_the_gap():
    good = _progressive()
    dc = _scans(good)[0]
    cut = (dc.start + dc.end) // 2
    while b"\xff" in good[cut - 1:cut + 41]:
        cut += 1
    bad = good[:cut] + good[cut + 40:]
    fixed, params, a, b = P.repair_dc_scan(bad, P.jpeg_layout(bad)[0])
    assert 0 < a < b < params["mcus"]
    err = np.abs(_pixels(fixed) - _pixels(good)).reshape(32, 16, 32, 16, 3).mean(axis=(1, 3, 4)).ravel()
    outside = np.r_[err[:a], err[b:]]
    assert np.percentile(outside, 99) < 6, outside.round()  # right place and right color on both sides
    assert b - a < 0.1 * params["mcus"], (a, b)


def _shapes():
    """Progressive photo with edges everywhere: misplaced detail shows as ghosts."""
    rng = np.random.default_rng(7)
    img = np.full((768, 1024, 3), 120, np.uint8)
    for _ in range(400):
        y, x = rng.integers(0, 720), rng.integers(0, 960)
        img[y:y + rng.integers(8, 90), x:x + rng.integers(8, 120)] = rng.integers(0, 256, 3)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=85, progressive=True)
    return buf.getvalue()


def test_lost_bytes_in_detail_scans_leave_no_ghosts():
    good = _shapes()
    segs, _ = P.jpeg_layout(good)
    assert P.repair_ac_scans(good, segs) is None            # healthy: nothing to do
    want = _pixels(good)
    for number, s in enumerate(_scans(good)):
        if good[s.start - 3] == 0: continue                 # DC scan
        cut = s.start + (s.end - s.start) // 3
        while b"\xff" in good[cut - 1:cut + 41]:
            cut += 1
        bad = good[:cut] + good[cut + 40:]
        fixed, kept = P.repair_ac_scans(bad, P.jpeg_layout(bad)[0])
        before, after = (np.abs(_pixels(d) - want).mean() for d in (bad, fixed))
        assert after < 0.5 * before and after < 0.3, (number, before, after)
        assert kept > 0.95, (number, kept)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
