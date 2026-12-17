import io
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photorepair as P  # noqa: E402


def _jpeg_with_row_restarts():
    y, x = np.mgrid[0:256, 0:512]
    rng = np.random.default_rng(3)
    base = np.dstack([60 + 0.3 * x, 90 + 0.4 * y, 140 - 0.2 * x]) + rng.normal(0, 1, (256, 512, 3))
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90, restart_marker_rows=1)
    return buf.getvalue()


def _repair(data):
    segs, _ = P.jpeg_layout(data)
    params = P.baseline_params(data, segs)
    results = P.check_baseline(data, segs, params, None, strict=True)
    fixed, rec, bad = P.repair_baseline_v3(data, segs, params, results)
    return fixed, rec, bad, params


def test_lost_bytes_tail_is_realigned_to_row_end():
    good = _jpeg_with_row_restarts()
    rst = [m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", good)]
    k = 8  # interval 8 lies between RST markers 7 and 8 (one MCU row each)
    a, b = rst[k - 1] + 2, rst[k]
    cut = a + (b - a) // 3
    while b"\xff" in good[cut - 1:cut + 41]:
        cut += 1
    damaged = good[:cut] + good[cut + 40:]  # 40 bytes vanish mid-row

    fixed, rec, bad, params = _repair(damaged)
    assert params["resync_stats"]["realigned"] >= 1
    row = [e for e in bad if e[0] == k]
    assert row, bad
    _k, n_mcu, head_end, lost_end = row[0]
    assert lost_end < n_mcu  # a tail was placed at the end of the row

    ref = np.asarray(Image.open(io.BytesIO(good)).convert("RGB"), np.float32)
    out = np.asarray(Image.open(io.BytesIO(fixed)).convert("RGB"), np.float32)
    err = np.abs(out[k * 16:(k + 1) * 16] - ref[k * 16:(k + 1) * 16]).reshape(16, n_mcu, 16, 3).mean(axis=(0, 2, 3))
    kept = np.r_[err[:head_end], err[lost_end:]]
    assert kept.max() < 6, err.round()  # every MCU outside the lost range is right, tail DC included
    assert rec > 1 - (n_mcu - head_end) / params["mcus"]  # more than the head alone


def test_clean_file_reports_full_recovery():
    good = _jpeg_with_row_restarts()
    segs, _ = P.jpeg_layout(good)
    params = P.baseline_params(good, segs)
    results = P.check_baseline(good, segs, params, None, strict=True)
    assert all(r[2] is None for r in results)
