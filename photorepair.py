#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
photorepair.py - Advanced photo repair and reconstruction using LaMa inpainting & GFPGAN.
"""
from __future__ import annotations
import ssl

# Fix SSL context for model downloads from HuggingFace / GitHub
ssl._create_default_https_context = ssl._create_unverified_context

import argparse
import gc
import io
import os
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import traceback
import warnings
import zlib
from collections import namedtuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageFile
except ImportError:
    sys.exit("Pillow is missing. Install it with: pip install pillow")

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

# --- GPU & AI ACCELERATION ---
DEBUG = bool(os.environ.get("PHOTOREPAIR_DEBUG"))
TORCH_AVAILABLE = False
try:
    import torch
    TORCH_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None
    DEVICE = "cpu"

DEVICE_OBJ = torch.device(DEVICE) if TORCH_AVAILABLE else None

# --- GFPGAN selective-restore tunables (single source of truth; used by
# reconstruct_pixels -> restore_faces_selective; tweak them here or via UI). ---
FACE_DET_THR = 0.60
FACE_MIN_DAMAGE = 0.05
FACE_MAX_DAMAGE = 0.60
FACE_STRENGTH = 0.7
FACE_KEEP_REAL = 0.3
FACE_GFP_WEIGHT = 0.5

# --- LaMa band-inpainting tunables (single source of truth) ---
# LAMA_CONTEXT: the mask handed to LaMa is dilated by this many pixels. The ring
# (a) removes undetected damaged pixels from LaMa's trusted context (LaMa was
# propagating the very corruption adjacent to the strips), and (b) widens narrow
# strips so LaMa has room to synthesize texture instead of echoing its input.
# The ring's output is discarded by the blend, which uses the precise mask.
LAMA_CONTEXT = 8
# BLEND_FEATHER_STRUCT: blend_masked ramps from original to LaMa INSIDE the
# mask, so a large feather keeps a large fraction of the damaged content. With
# feather=15 a 16-row MCU band kept ~43% of the placeholder; 6 keeps ~14%.
BLEND_FEATHER_STRUCT = 6
# THIN_STRIP_MAX_H: holes up to this height (one or two lost MCU rows plus the
# 9px structural dilation) get the edge-directed fill instead of raw LaMa.
THIN_STRIP_MAX_H = 48
# BOUNDARY_ITERS: max detect+inpaint rounds of the post-inpaint boundary-match.
BOUNDARY_ITERS = 3

# --- FIX9: adaptive refinement tunables (single source of truth) ---
# REFINE_PASSES: max refinement rounds over ALREADY-inpainted regions (pass 2/3
# explicitly exclude those pixels, so residual artifacts inside them were only
# reachable by re-running the whole pipeline, with a JPEG generation loss).
REFINE_PASSES = 2
# REFINE_DEV_THR: per-channel LAB distance from the 21x21 local median above
# which a pixel inside the inpainted zone counts as residual artifact. Auto-
# tightens (+6/+12/+20) when the mask would exceed 35% of the zone.
REFINE_DEV_THR = 10
# REFINE_MIN_PX: below this many residual pixels a refinement pass is a no-op.
REFINE_MIN_PX = 400
print(f"\n{'='*60}")
if DEVICE == "cuda":
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[SYSTEM] ✅ GPU DETECTED: {gpu_name}")
elif TORCH_AVAILABLE:
    print("[WARNING] GPU not found. AI will run on CPU (slower).")
else:
    print("[WARN] PyTorch not installed. AI features disabled.")

# 1. LaMa
_LAMA = None
_LAMA_LOCK = threading.Lock()
def _get_lama():
    global _LAMA
    if not TORCH_AVAILABLE: return None
    with _LAMA_LOCK:
        if _LAMA is None:
            try:
                _orig_jit_load = torch.jit.load
                def _safe_jit_load(p, *args, **kwargs):
                    kwargs.setdefault("map_location", DEVICE_OBJ)
                    return _orig_jit_load(p, *args, **kwargs)
                torch.jit.load = _safe_jit_load
                try:
                    from simple_lama_inpainting import SimpleLama
                    _LAMA = SimpleLama(device=DEVICE_OBJ)
                finally:
                    torch.jit.load = _orig_jit_load
                if hasattr(_LAMA, "model") and hasattr(_LAMA.model, "to"):
                    _LAMA.model.to(DEVICE_OBJ)
                print(f"[INFO] ✅ LaMa loaded successfully.")
            except Exception as e:
                print(f"[ERR] ❌ Error loading LaMa: {e}")
                _LAMA = False
    return _LAMA or None

# 2. GFPGAN
_GFPGAN = None
_GFPGAN_LOCK = threading.Lock()
def _get_gfpgan():
    global _GFPGAN
    if not TORCH_AVAILABLE: return None
    with _GFPGAN_LOCK:
        if _GFPGAN is None:
            try:
                import torchvision.transforms.functional as F
                sys.modules['torchvision.transforms.functional_tensor'] = F
                import gfpgan as _gfpgan_pkg
                from gfpgan import GFPGANer
                _local_candidates = [
                    Path(__file__).resolve().parent / "gfpgan" / "weights" / "GFPGANv1.4.pth",
                    Path(_gfpgan_pkg.__file__).resolve().parent / "weights" / "GFPGANv1.4.pth",
                ]
                _local_gfp = next((str(p) for p in _local_candidates if p.is_file()), None)
                _model_src = _local_gfp or "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
                print(f"[INFO] {'Loading local' if _local_gfp else 'Downloading/Loading'} GFPGAN face restoration model...")
                _GFPGAN = GFPGANer(
                    model_path=_model_src,
                    upscale=1,
                    arch='clean',
                    channel_multiplier=2,
                    bg_upsampler=None
                )
                print(f"[INFO] ✅ GFPGAN loaded successfully.")
            except Exception as e:
                print(f"\n[ERR] ❌ GFPGAN Error: {type(e).__name__}: {e}\n")
                _GFPGAN = False
    return _GFPGAN or None

def _free_vram():
    if TORCH_AVAILABLE:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

warnings.simplefilter("ignore")

PNG_SIG = b"\x89PNG\r\n\x1a\n"
HEIF_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"avif")
EXT_TO_KIND = {".jpg": "jpeg", ".jpeg": "jpeg", ".jpe": "jpeg", ".png": "png", ".gif": "gif",
               ".bmp": "bmp", ".tif": "tiff", ".tiff": "tiff", ".webp": "webp"}
KIND_TO_EXT = {"jpeg": ".jpg", "png": ".png", "gif": ".gif", "bmp": ".bmp",
               "tiff": ".tif", "webp": ".webp"}
LABEL = {
    "ok": "Intact",
    "repaired": "Repaired",
    "reconstructed": "Reconstructed",
    "partial": "Partial",
    "failed": "Unrecoverable",
    "skipped": "Skipped",
}
PLURAL = {
    "ok": "intact",
    "repaired": "repaired",
    "reconstructed": "reconstructed",
    "partial": "partial",
    "failed": "unrecoverable",
    "skipped": "skipped",
}

@dataclass
class Result:
    status: str
    note: str = ""
    out: Path | None = None
    details: list = field(default_factory=list)

@dataclass
class Options:
    repair_binary: bool = True
    reconstruct: bool = True
    force_repair: bool = False
    reference_path: Path | None = None

# --------------------------------------------------------------------------- Utilities

def sniff(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"): return "jpeg"
    if data.startswith(PNG_SIG): return "png"
    if data[:4] == b"GIF8": return "gif"
    if data[:2] == b"BM": return "bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"): return "tiff"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP": return "webp"
    if data[4:8] == b"ftyp" and data[8:12] in HEIF_BRANDS: return "heif"
    return None

def decode(data: bytes) -> tuple[Image.Image | None, bool]:
    for lenient in (False, True):
        ImageFile.LOAD_TRUNCATED_IMAGES = lenient
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            return im, not lenient
        except Exception:
            continue
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = False
    return None, False

def estimate_recovered(im: Image.Image) -> float:
    rgb = im.convert("RGB")
    first_col = rgb.crop((0, 0, 1, rgb.height)).resize(rgb.size)
    varying = ImageChops.difference(rgb, first_col).convert("L").point(lambda v: 255 if v > 6 else 0)
    rows = varying.getprojection()[1]
    top = next((i for i, v in enumerate(rows) if v), len(rows))
    bottom = next((i for i, v in enumerate(reversed(rows)) if v), len(rows))
    return 1 - max(top, bottom) / len(rows)

def save_image(im: Image.Image, out: Path, high_quality=False) -> None:
    extra = {k: im.info[k] for k in ("exif", "icc_profile") if im.info.get(k)}
    if out.suffix.lower() in (".jpg", ".jpeg"):
        if im.mode not in ("L", "RGB"): im = im.convert("RGB")
        q = 98 if high_quality else 95
        sub = 0 if high_quality else 2
        try: im.save(out, "JPEG", quality=q, subsampling=sub, **extra)
        except Exception: im.save(out, "JPEG", quality=q, subsampling=sub)
    else:
        if im.mode not in ("1", "L", "LA", "P", "RGB", "RGBA"): im = im.convert("RGB")
        im.save(out, "PNG")

def write_output(out: Path, payload: bytes | Image.Image, high_quality=False) -> Path:
    if isinstance(payload, Image.Image) and out.suffix.lower() not in (".jpg", ".jpeg"):
        out = out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, Image.Image): save_image(payload, out, high_quality)
    else: out.write_bytes(payload)
    return out

# --------------------------------------------------------------------------- A) Binary Repair: JPEG

def _is_marker(b: int) -> bool:
    return 0xE0 <= b <= 0xEF or b in (0xC0, 0xC1, 0xC2, 0xC4, 0xDB, 0xDA, 0xDD, 0xFE)

def jpeg_heads(data: bytes) -> list[tuple[bytes, str]]:
    if data.startswith(b"\xff\xd8\xff"): return [(data, "")]
    heads = []
    if len(data) > 4 and _is_marker(data[3]):
        heads.append((b"\xff\xd8\xff" + data[3:], "restored header (SOI)"))
    i = data.find(b"\xff\xd8\xff")
    if i > 0: heads.append((data[i:], f"stripped {i} bytes of leading junk"))
    return heads

def jpeg_tail(data: bytes) -> tuple[bytes, bool]:
    data = data.rstrip(b"\x00")
    if data.endswith(b"\xff\xd9"): return data, False
    return data + b"\xff\xd9", True

def carve_jpegs(data: bytes, limit: int = 50) -> Image.Image | None:
    best, area, pos = None, 0, 0
    for _ in range(limit):
        i = data.find(b"\xff\xd8\xff", pos)
        if i < 0: break
        pos = i + 3
        im, _complete = decode(data[i:])
        if im is not None and im.width * im.height > area:
            best, area = im, im.width * im.height
    return best

# --------------------------------------------------------------------------- A) Binary Repair: PNG
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
def _chunk(ctype: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + ctype + body + struct.pack(">I", zlib.crc32(ctype + body))
def _raw_size(w: int, h: int, bits_per_pixel: int, interlaced: bool) -> int:
    if not interlaced: return h * (1 + (w * bits_per_pixel + 7) // 8)
    total = 0
    for x0, y0, dx, dy in _ADAM7:
        pw, ph = (w - x0 + dx - 1) // dx, (h - y0 + dy - 1) // dy
        if pw > 0 and ph > 0: total += ph * (1 + (pw * bits_per_pixel + 7) // 8)
    return total
def _inflate_partial(stream: bytes) -> tuple[bytes, bool]:
    d = zlib.decompressobj()
    out = bytearray()
    for i in range(0, len(stream), 4096):
        piece = stream[i:i + 4096]
        backup = d.copy()
        try: out += d.decompress(piece)
        except zlib.error:
            for byte in piece:
                try: out += backup.decompress(bytes([byte]))
                except zlib.error: break
            return bytes(out), False
    return bytes(out), True
def rebuild_png(data: bytes) -> tuple[bytes, float, bool] | None:
    if not data.startswith(PNG_SIG):
        if data[12:16] == b"IHDR": data = PNG_SIG + data[8:]
        else:
            i = data.find(PNG_SIG)
            if i < 0: return None
            data = data[i:]
    pos, ihdr, idat, others = 8, None, bytearray(), []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        if not ctype.isalpha(): break
        if ctype == b"IHDR": length = 13
        body = data[pos + 8:pos + 8 + length]
        if ctype == b"IDAT": idat += body
        elif ctype == b"IEND": break
        elif ctype == b"IHDR": ihdr = body
        elif len(body) == length: others.append((ctype, body))
        pos += 12 + length
    if ihdr is None or len(ihdr) < 13 or not idat: return None
    w, h, depth, color, _comp, _filt, interlace = struct.unpack(">IIBBBBB", ihdr[:13])
    if color not in _CHANNELS or depth not in (1, 2, 4, 8, 16) or not (0 < w < 2**31 and 0 < h < 2**31): return None
    expected = _raw_size(w, h, _CHANNELS[color] * depth, bool(interlace))
    if expected > 1_500_000_000: return None
    raw, intact = _inflate_partial(bytes(idat))
    frac = min(1.0, len(raw) / expected)
    raw = raw[:expected].ljust(expected, b"\x00")
    png = PNG_SIG + _chunk(b"IHDR", ihdr[:13])
    png += b"".join(_chunk(t, b) for t, b in others)
    png += _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    return png, frac, intact

# --------------------------------------------------------------------------- A2) Binary Repair: JPEG Baseline

Seg = namedtuple("Seg", "marker start end bad")
SOF_MARKERS = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
_MARK = re.compile(rb"\xff[\xc0-\xc7\xc9-\xcf\xd8-\xfe]")
_ECS_END = re.compile(rb"\xff+[\xc4\xd9\xda\xdb\xdc\xdd\xe0-\xef\xfe]")
_RST = re.compile(rb"\xff[\xd0-\xd7]")
_SOF_DIMS = re.compile(rb"\xff[\xc0-\xc2].{2}\x08(.{2})(.{2})[\x01\x03\x04]", re.S)
STD_DHT = bytes.fromhex(
    "ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b510"
    "0002010303020403050504040000017d01020300041105122131410613516107227114328191"
    "a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445"
    "464748494a535455565758595a636465666768696a737475767778797a838485868788898a92"
    "939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4"
    "d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffc4001f0100030101010101"
    "010101010000000000000102030405060708090a0bffc400b511000201020404030407050404"
    "00010277000102031104052131061241510761711322328108144291a1b1c109233352f01562"
    "72d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758"
    "595a636465666768696a737475767778797a82838485868788898a92939495969798999aa2a3"
    "a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5"
    "e6e7e8e9eaf2f3f4f5f6f7f8f9fa"
)
_oracle_lock = threading.Lock()
_oracle_state: dict = {}

def undo_transport_damage(data: bytes) -> tuple[bytes, list[str]]:
    notes: list[str] = []
    if sniff(data) is None:
        body = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
        for enc in ("latin-1", "cp1252"):
            try: fixed = body.decode("utf-8").encode(enc)
            except (UnicodeDecodeError, UnicodeEncodeError): continue
            if any(sniff(c) in EXT_TO_KIND.values() for c in (fixed, fixed.replace(b"\r\n", b"\n"))):
                data = fixed
                notes.append("reversed UTF-8 text re-encoding")
                break
    lf, crlf = data.count(b"\n"), data.count(b"\r\n")
    if lf >= 8 and crlf >= 0.9 * lf:
        fixed = data.replace(b"\r\n", b"\n")
        if sniff(fixed) in EXT_TO_KIND.values() and decode(fixed)[0] is not None:
            data = fixed
            notes.append("reversed LF->CRLF newline conversion")
    return data, notes

def _libjpeg_check(data: bytes) -> tuple[bool, str]:
    sys.stderr.flush()
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile()
    try:
        os.dup2(tmp.fileno(), 2)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    finally:
        os.dup2(saved, 2)
        os.close(saved)
    tmp.seek(0)
    text = tmp.read().decode("latin-1", "replace").strip()
    tmp.close()
    return img is not None, text

def _oracle_works() -> bool:
    if "ok" not in _oracle_state:
        ok = False
        try:
            buf = io.BytesIO()
            Image.effect_noise((96, 96), 60).convert("RGB").save(buf, "JPEG", quality=85)
            good = buf.getvalue()
            mid = len(good) // 2
            damaged = [good[:mid] + bytes(200) + good[mid + 200:], good[:mid] + good[mid + 1:],
                       good[:mid] + bytes(600) + good[mid + 600:]]
            with _oracle_lock:
                clean_ok, clean_msg = _libjpeg_check(good)
                ok = clean_ok and not clean_msg and any(_libjpeg_check(d)[1] for d in damaged)
        except Exception:
            ok = False
        _oracle_state["ok"] = ok
    return _oracle_state["ok"]

def jpeg_damaged(data: bytes) -> bool | None:
    if cv2 is None or not _oracle_works(): return None
    try:
        with _oracle_lock: decoded, text = _libjpeg_check(data)
    except Exception: return None
    low = text.lower()
    return (not decoded) or any(k in low for k in ("corrupt", "premature", "invalid", "bogus", "bad "))

def _declared_area(data: bytes) -> int:
    best = 0
    for m in _SOF_DIMS.finditer(data):
        best = max(best, int.from_bytes(m.group(1), "big") * int.from_bytes(m.group(2), "big"))
    return best

def _scan_end(data: bytes, start: int, baseline: bool) -> int:
    n = len(data)
    if not baseline:
        e = _ECS_END.search(data, start)
        return e.end() - 2 if e else n
    last, pos = -1, start
    while True:
        p = data.find(b"\xff\xd9", pos)
        if p < 0: return last if last >= 0 else n
        after = data[p + 2:p + 18]
        if not after.strip(b"\x00\xff") or after[:2] == b"\xff\xd8": return p
        last, pos = p, p + 1

def jpeg_layout(data: bytes, forced: dict | None = None):
    n = len(data)
    forced = forced or {}
    start = data.find(b"\xff\xd8")
    if start < 0: return None, ["missing start of file (SOI)"]
    problems = [f"{start} bytes of junk before SOI"] if start else []
    segs: list[Seg] = []
    i, ended = start + 2, False
    while i < n - 1:
        if data[i] != 0xFF:
            nxt = _MARK.search(data, i)
            if nxt is None:
                problems.append("unreadable data at end of file")
                i = n
                break
            problems.append(f"{nxt.start() - i} bytes of junk between segments")
            i = nxt.start()
            continue
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0xD9:
            segs.append(Seg(0xD9, i, i + 2, False))
            i += 2
            ended = True
            break
        if m == 0xD8:
            problems.append("repeated start of file (SOI)")
            i += 2
            continue
        if m in (0x00, 0x01, 0xC8) or 0xD0 <= m <= 0xD7:
            problems.append("misplaced marker")
            i += 2
            continue
        if i + 5 > n:
            problems.append("truncated last segment")
            i = n
            break
        length = (data[i + 2] << 8) | data[i + 3]
        end = resume = i + 2 + length
        if m == 0xDA:
            bad = not (1 <= data[i + 4] <= 4 and length == 6 + 2 * data[i + 4] and end <= n)
        else:
            bad = not (length >= 2 and end <= n and (end == n or data[end] == 0xFF))
            if bad and length >= 2 and end < n and i not in forced:
                pad = _MARK.search(data, end, min(n, end + 8))
                if pad: bad, resume = False, pad.start()
        if bad:
            if i in forced: end = forced[i]
            elif m == 0xDA and 1 <= data[i + 4] <= 4 and i + 10 + 2 * data[i + 4] <= n:
                end = i + 8 + 2 * data[i + 4]
            else:
                nxt = _MARK.search(data, i + 4)
                end = nxt.start() if nxt else n
            resume = end
            problems.append(f"invalid length in segment FF{m:02X}")
        segs.append(Seg(m, i, end, bad))
        i = resume
        if m == 0xDA:
            j = _scan_end(data, i, any(sg.marker in (0xC0, 0xC1) for sg in segs))
            segs.append(Seg(None, i, j, False))
            i = j
    if not ended: problems.append("missing end of file (EOI)")
    return segs, problems

def jpeg_rebuild(data: bytes, segs, inject_dht: bool = False) -> bytes:
    out = bytearray(b"\xff\xd8")
    seen_dht, end_of_image = False, None
    for s in segs:
        if s.marker == 0xD9:
            end_of_image = s.end
            continue
        if s.marker == 0xC4: seen_dht = True
        if s.marker == 0xDA and inject_dht and not seen_dht:
            out += STD_DHT
            seen_dht = True
        chunk = data[s.start:s.end]
        if s.marker is not None and s.bad:
            body = len(chunk) - 2
            if body > 65535:
                if 0xE0 <= s.marker <= 0xEF or s.marker == 0xFE: continue
                raise ValueError(f"segment FF{s.marker:02X} is too long")
            chunk = chunk[:2] + struct.pack(">H", body) + chunk[4:]
        out += chunk
    out += b"\xff\xd9"
    if end_of_image is not None: out += data[end_of_image:]
    return bytes(out)

def _build_lookup(bits, vals):
    table = [0] * 65536
    code = k = 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            base, span = code << (16 - length), 1 << (16 - length)
            if k >= len(vals) or base + span > 65536: return None
            table[base:base + span] = [(length << 8) | vals[k]] * span
            code += 1
            k += 1
        code <<= 1
    return table

def _enc_tables(dht):
    enc = {}
    for key, (bits, vals) in dht.items():
        code, k, t = 0, 0, {}
        for ln in range(1, 17):
            for _ in range(bits[ln - 1]):
                t[vals[k]] = (code, ln); code += 1; k += 1
            code <<= 1
        enc[key] = t
    return enc

class _BitW:
    def __init__(self): self.buf = bytearray(); self.acc = 0; self.n = 0
    def put(self, val, n):
        self.acc = (self.acc << n) | (val & ((1 << n) - 1)); self.n += n
        while self.n >= 8:
            self.n -= 8; b = (self.acc >> self.n) & 0xFF
            self.buf.append(b)
            if b == 0xFF: self.buf.append(0)
    def flush(self):
        if self.n: self.put((1 << (8 - self.n)) - 1, 8 - self.n)
        return bytes(self.buf)

def _encode_interval(mcus, blocks, enc, dc_shift=None):
    bw = _BitW()
    for mi, mcu in enumerate(mcus):
        for (ci, diff, ac, eob), (_d, _a, _c, _q, _l, td, ta) in zip(mcu, blocks):
            if mi == 0 and dc_shift is not None and ci < len(dc_shift):
                diff += dc_shift[ci]
            s = abs(diff).bit_length()
            if s > 11: return None
            if (0, td) not in enc or s not in enc[(0, td)]: return None
            c, ln = enc[(0, td)][s]; bw.put(c, ln)
            if s: bw.put(diff if diff > 0 else diff + (1 << s) - 1, s)
            for r, s2, val in ac:
                sym = (r << 4) | s2
                if (1, ta) not in enc or sym not in enc[(1, ta)]: return None
                c, ln = enc[(1, ta)][sym]; bw.put(c, ln)
                if s2: bw.put(val if val > 0 else val + (1 << s2) - 1, s2)
            if eob:
                if (1, ta) not in enc or 0 not in enc[(1, ta)]: return None
                c, ln = enc[(1, ta)][0]; bw.put(c, ln)
    return bw.flush()

# 24-bit rolling word table used by the Huffman decoders (indexed by byte
# position, 300 zero words of padding). Vectorized with numpy: building words
# from a 4 KB slice is far faster than the pure-Python list comprehension it
# replaces, and the old version made every resync probe pay for the WHOLE
# interval buffer, which dominated repair time on large files.
def _bit_words(buf: bytes) -> list:
    padded = buf + bytes(3)
    a = np.frombuffer(padded, np.uint8).astype(np.uint32)
    w = (a[:-2] << 16) | (a[1:-1] << 8) | a[2:]
    return np.concatenate([w, np.zeros(300, np.uint32)]).tolist()

def _decode_coeffs(buf: bytes, n_mcus: int, blocks):
    nbits = len(buf) * 8
    padded = buf + bytes(3)
    words = _bit_words(buf)
    pos, pred = 0, [0, 0, 0]
    mcus = []
    for m in range(n_mcus):
        mcu_data = []
        for b in blocks:
            dct, act, ci, q, lim = b[:5]
            v = dct[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
            if not v: return mcus, "invalid Huffman code"
            pos += v >> 8
            s = v & 255
            if s > 11: return mcus, "invalid DC category"
            diff = 0
            if s:
                bits = (words[pos >> 3] >> (24 - (pos & 7) - s)) & ((1 << s) - 1)
                pos += s
                if bits < (1 << (s - 1)): bits -= (1 << s) - 1
                diff = bits
                pred[ci] += bits
                if not -lim <= pred[ci] <= lim: return mcus, "DC value out of bounds"
            k = 1
            ac = []
            eob = False
            while k < 64:
                v = act[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
                if not v: return mcus, "invalid Huffman code"
                pos += v >> 8
                rs = v & 255
                s2 = rs & 15
                if s2:
                    r = rs >> 4
                    k += r
                    if k > 63 or s2 > 10: return mcus, "misplaced AC coefficient"
                    bits2 = (words[pos >> 3] >> (24 - (pos & 7) - s2)) & ((1 << s2) - 1)
                    pos += s2
                    if bits2 < (1 << (s2 - 1)): bits2 -= (1 << s2) - 1
                    if (1 << (s2 - 1)) * q[k] > 2600: return mcus, "implausible AC coefficient"
                    ac.append((r, s2, bits2))
                    k += 1
                elif rs == 0xF0:
                    k += 16
                    ac.append((15, 0, 0))
                elif rs == 0:
                    eob = True
                    break
                else:
                    return mcus, "invalid AC symbol"
            if pos > nbits: return mcus, "insufficient data"
            mcu_data.append((ci, diff, ac, eob))
        mcus.append(mcu_data)
    return mcus, None

def baseline_params(data: bytes, segs):
    sof = sos = None
    dht, qt, dri = {}, {}, 0
    for s in segs:
        if s.marker is None or s.marker == 0xD9: continue
        p, m = data[s.start + 4:s.end], s.marker
        if m in (0xC0, 0xC1):
            if sof is not None: return None
            sof = p
        elif m in SOF_MARKERS: return None
        elif m == 0xC4:
            i = 0
            while i + 17 <= len(p):
                bits = list(p[i + 1:i + 17])
                dht[(p[i] >> 4, p[i] & 15)] = (bits, p[i + 17:i + 17 + sum(bits)])
                i += 17 + sum(bits)
        elif m == 0xDB:
            i = 0
            while i < len(p):
                step = 2 if p[i] >> 4 else 1
                if i + 1 + 64 * step > len(p): break
                qt[p[i] & 15] = [int.from_bytes(p[i + 1 + j * step:i + 1 + (j + 1) * step], "big") for j in range(64)]
                i += 1 + 64 * step
        elif m == 0xDD and len(p) >= 2: dri = (p[0] << 8) | p[1]
        elif m == 0xDA:
            if sos is not None: return None
            sos = p
    if sof is None or sos is None or len(sof) < 6 or sof[0] != 8: return None
    h, w, nc = (sof[1] << 8) | sof[2], (sof[3] << 8) | sof[4], sof[5]
    if not (h and w and nc in (1, 3)) or len(sof) < 6 + 3 * nc: return None
    comps = {sof[6 + 3 * k]: (sof[7 + 3 * k] >> 4, sof[7 + 3 * k] & 15, sof[8 + 3 * k]) for k in range(nc)}
    ns = sos[0]
    if ns != nc or len(sos) < 4 + 2 * ns or tuple(sos[1 + 2 * ns:4 + 2 * ns]) != (0, 63, 0): return None
    luts, blocks = {}, []
    for key in dht: luts[key] = _build_lookup(*dht[key])
    for ci in range(ns):
        cid, tdta = sos[1 + 2 * ci], sos[2 + 2 * ci]
        if cid not in comps or 0 in comps[cid][:2]: return None
        dct, act = luts.get((0, tdta >> 4)), luts.get((1, tdta & 15))
        if dct is None or act is None: return None
        q = qt.get(comps[cid][2]) or [1] * 64
        td, ta = tdta >> 4, tdta & 15
        blocks += [(dct, act, ci, q, 1024 // max(q[0], 1) + 2, td, ta)] * (comps[cid][0] * comps[cid][1] if ns > 1 else 1)
    
    hmax = max(c[0] for c in comps.values())
    vmax = max(c[1] for c in comps.values())
    if ns > 1:
        mx = -(-w // (8 * hmax))
        my = -(-h // (8 * vmax))
    else:
        mx, my = -(-w // 8), -(-h // 8)
    return {"mcus": mx * my, "blocks": blocks, "ri": dri, "w": w, "h": h, "nc": nc, "mx": mx, "my": my, "hmax": hmax, "vmax": vmax, "dht": dht, "enc": _enc_tables(dht)}

def _decode_interval(buf: bytes, n_mcus: int, blocks, dc_jump_luma: int = 700, dc_jump_chroma: int = 350):
    nbits = len(buf) * 8
    padded = buf + bytes(3)
    words = _bit_words(buf)
    pos, pred, starts = 0, [0, 0, 0], []
    prev_pred = None
    first_dc = None
    for m in range(n_mcus):
        starts.append(pos)
        prev_pred = tuple(pred)
        for b in blocks:
            dct, act, ci, q, lim = b[:5]
            v = dct[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
            if not v: return m, starts, "invalid Huffman code", pos, first_dc, tuple(pred)
            pos += v >> 8
            s = v & 255
            if s > 11: return m, starts, "invalid DC category", pos, first_dc, tuple(pred)
            if s:
                bits = (words[pos >> 3] >> (24 - (pos & 7) - s)) & ((1 << s) - 1)
                pos += s
                if bits < (1 << (s - 1)): bits -= (1 << s) - 1
                pred[ci] += bits
                if not -lim <= pred[ci] <= lim: return m, starts, "DC value out of bounds", pos, first_dc, tuple(pred)
            k = 1
            while k < 64:
                v = act[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
                if not v: return m, starts, "invalid Huffman code", pos, first_dc, tuple(pred)
                pos += v >> 8
                rs = v & 255
                s = rs & 15
                if s:
                    k += rs >> 4
                    if k > 63 or s > 10: return m, starts, "misplaced AC coefficient", pos, first_dc, tuple(pred)
                    if (1 << (s - 1)) * q[k] > 2600: return m, starts, "implausible AC coefficient", pos, first_dc, tuple(pred)
                    pos += s
                    k += 1
                elif rs == 0xF0: k += 16
                elif rs == 0: break
                else: return m, starts, "invalid AC symbol", pos, first_dc, tuple(pred)
            if pos > nbits: return m, starts, "insufficient data", pos, first_dc, tuple(pred)
        if m == 0: first_dc = tuple(pred)
        else:
            for ci in range(3):
                limit = dc_jump_luma if ci == 0 else dc_jump_chroma
                if abs(pred[ci] - prev_pred[ci]) > limit:
                    return m, starts, "suspicious DC jump", pos, first_dc, tuple(pred)
    left = nbits - pos
    if left > 7 and not (left <= 15 and buf[-1] == 0xFF): return n_mcus, starts, "excess data", pos, first_dc, tuple(pred)
    return n_mcus, starts, None, pos, first_dc, tuple(pred)

def _split_intervals(raw: bytes):
    marks = [(m.start(), m.end(), raw[m.start() + 1] - 0xD0) for m in _RST.finditer(raw)]
    parts, merged = {}, set()
    k, start = 0, 0
    for i, (a, b, num) in enumerate(marks):
        nxt = marks[i + 1][2] if i + 1 < len(marks) else None
        if num == k % 8: step = 1
        elif nxt == k % 8: continue
        elif num == (k + 1) % 8 and (nxt is None or nxt == (num + 1) % 8):
            step = 2
            merged.add(k)
        else: continue
        parts[k] = raw[start:a]
        k, start = k + step, b
    parts[k] = raw[start:]
    return parts, merged

def _dc_jump_limits(blocks) -> tuple[int, int]:
    """Physically possible DC-jump bound between adjacent blocks, in quantized units.

    The 8x8 DCT DC covers a mean-pixel range of 255 levels, so the widest content-driven
    jump is ~255*8/q0 quantized units. Anything above is decoder garbage. Fixed
    thresholds (400/700) sit below this bound on high-quality files (low q0) and
    discard valid content on high-contrast photos.
    """
    q0_l = blocks[0][3][0] if blocks else 2
    q0_c = next((b[3][0] for b in reversed(blocks) if b[2] != 0), q0_l)
    def _bound(q0: int) -> int:
        return int(255.0 * 8 / max(1, q0)) + 64
    return _bound(q0_l), _bound(q0_c)

def check_baseline(data: bytes, segs, params, report=None, strict: bool = False):
    ecs = next(s for s in segs if s.marker is None)
    ri, total = params["ri"], params["mcus"]
    raw = data[ecs.start:ecs.end]
    parts, merged = _split_intervals(raw) if ri else ({0: raw}, set())
    expected = -(-total // ri) if ri else 1

    def mcus_in(k): return (ri if k < expected - 1 else total - ri * (expected - 1)) if ri else total

    dc_luma, dc_chroma = _dc_jump_limits(params["blocks"])

    results, carry = [], None
    for k in range(expected):
        n_mcu = mcus_in(k)
        if carry is not None: buf, carry = carry, None
        else: buf = parts.get(k, b"").replace(b"\xff\x00", b"\xff")
        res = _decode_interval(buf, n_mcu, params["blocks"], dc_jump_luma=dc_luma, dc_jump_chroma=dc_chroma)
        if k in merged and k + 1 < expected and res[2] in (None, "excess data"):
            cut = (res[3] + 7) // 8
            rest = buf[cut:]
            scored = [(_decode_interval(rest[skip:], mcus_in(k + 1), params["blocks"], dc_jump_luma=dc_luma, dc_jump_chroma=dc_chroma)[0], rest[skip:]) for skip in (2, 0, 1)]
            carry, buf = max(scored, key=lambda t: t[0])[1], buf[:cut]
            res = _decode_interval(buf, n_mcu, params["blocks"], dc_jump_luma=dc_luma, dc_jump_chroma=dc_chroma)
        results.append((*res, buf, n_mcu))
        if report and k % 4 == 0: report(k / expected, "verifying image scan data")
    return results

def _cut_bits(buf: bytes, end_bit: int) -> bytes:
    nbytes, rem = divmod(end_bit, 8)
    if rem == 0: return buf[:nbytes]
    return buf[:nbytes] + bytes([buf[nbytes] | (0xFF >> rem)])

def _shift_bits(buf: bytes, k: int) -> bytes:
    n, r = k >> 3, k & 7
    a = np.frombuffer(buf, np.uint8)
    if n >= len(a): return b""
    if r == 0: return a[n:].tobytes()
    if n + 1 >= len(a): return b""
    return (((a[n:-1].astype(np.uint16) << r) | (a[n+1:] >> (8 - r))) & 0xFF).astype(np.uint8).tobytes()

def _ac_energy(mcu):
    if mcu is None: return None
    e = [0.0, 0.0, 0.0]
    for ci, diff, ac, eob in mcu:
        if ci < 3:
            e[ci] += sum(abs(v) for _, _, v in ac)
    return e

def _resync_interval(buf, n_mcu, n_ok, pos, pred_fail, blocks, window=4096, max_lost=None, probe=4, ref_mcu_above=None,
                     dc_bounds=None, relax=False):
    rem = n_mcu - n_ok
    if rem <= probe: return None, "too_few_remaining"
    best = None
    rel_costs = []   # costs of every valid candidate (for the relative criterion)
    e_ref = _ac_energy(ref_mcu_above) if ref_mcu_above is not None else None
    max_lost_val = min(max_lost if max_lost is not None else rem - probe, rem - probe, 16)
    for lost in range(0, max_lost_val + 1):
        target = rem - lost
        thresh = 150.0 + 25.0 * lost + 1.0 * target
        for skip in range(window):
            bpos = pos + skip
            nb = bpos >> 3
            # Probe on a bounded slice: _decode_interval with 4 MCUs never needs
            # more than a few KB; scanning the whole buffer per skip was the
            # dominant cost (O(window * len(buf)) bit-shifts).
            b2 = _shift_bits(buf[nb:nb + 4096], bpos & 7)
            if len(b2) < 8: break
            m1probe, _s, _r1, _p, f1dc, _l = _decode_interval(b2, 1, blocks, 10**6, 10**6)
            if m1probe < 1 or f1dc is None: continue
            if probe > 1:
                m, _s, _r, _p, fdc, _l = _decode_interval(b2, probe, blocks, 10**6, 10**6)
            else:
                m, fdc = m1probe, f1dc
            if m < probe or fdc is None: continue
            d = [pred_fail[ci] - fdc[ci] for ci in range(min(3, len(pred_fail), len(fdc)))]
            cost = abs(d[0]) + 0.5 * (abs(d[1]) + abs(d[2])) + 0.20 * skip + 25.0 * lost
            if e_ref is not None:
                probe_c, _ = _decode_coeffs(b2, 1, blocks)
                if probe_c:
                    e_new = _ac_energy(probe_c[0])
                    if e_new is not None:
                        cost += 0.15 * sum(abs(a - b) for a, b in zip(e_ref, e_new))
            if best is None or cost < best[0]:
                best = (cost, lost, skip, d, target, thresh)
            rel_costs.append(cost)
        if best is not None and best[0] < thresh: break
    if best is None:
        return None, "probe_not_found"
    if best[0] >= best[5]:
        if not relax:
            return None, "cost_above_threshold"
        # Relative acceptance: the absolute threshold is calibrated for smooth
        # content; on busy photos the true resync point can exceed it. A
        # candidate is accepted only if ALL evidence checks agree (calibrated
        # on real files where pixel-level ground truth was available):
        #  (a) physically plausible: DC jumps within the q-table bounds,
        #  (b) close to the absolute threshold (<= 1.5x): correct-but-busy
        #      resyncs landed at 1.0-1.4x, wrong ones at 1.8x and beyond,
        #  (c) a clear cost outlier vs the other candidates (<= 0.7x median):
        #      misaligned bitstreams produce uniformly high costs,
        #  (d) a substantial part of the tail decodes (>= 40%): garbage dies
        #      within a few MCUs with invalid Huffman codes; whatever does not
        #      decode is placeholdered and masked by the caller anyway.
        _cost, lost, skip, d, target, thresh = best
        if dc_bounds is not None and d:
            dl, dcb = dc_bounds
            if abs(d[0]) > dl or any(abs(x) > dcb for x in d[1:]):
                return None, "cost_above_threshold"
        if best[0] > 1.5 * thresh:
            return None, "cost_above_threshold"
        if rel_costs and best[0] > 0.7 * float(np.median(rel_costs)):
            return None, "cost_above_threshold"
        b2 = _shift_bits(buf, pos + skip)
        tail_c, _e = _decode_coeffs(b2, target, blocks)
        if target <= 0 or len(tail_c) < 0.4 * target:
            return None, "cost_above_threshold"
        return (best[0], lost, skip, d, b2, target), "accepted_relative"
    _cost, lost, skip, d, target, thresh = best
    # Recompute the full shifted buffer for the winner only (used by the
    # caller to decode up to `target` MCUs, which a bounded slice cannot hold).
    return (best[0], lost, skip, d, _shift_bits(buf, pos + skip), target), None

def _degrade_ac(mcus_coeffs, idx_start, n_mcu, bad, k):
    for m in range(len(mcus_coeffs)):
        mcus_coeffs[m] = [(ci, diff, [], True) for (ci, diff, _ac, _eob) in mcus_coeffs[m]]
        bad.append((k, n_mcu, idx_start + m, idx_start + m + 1))
    return mcus_coeffs

def _parse_run(words, nbits, start, blocks, jumps, max_mcus, collect=False):
    """Decode MCUs from bit `start` with fresh DC predictors until the data ends.

    No absolute DC bound (a run starting mid-interval carries an unknown DC
    offset); the MCU-to-MCU DC jump bound and AC checks of _decode_interval
    stay. Returns (mcus, starts, end, exact): mcus is the count, or the
    coefficient list with collect=True; exact means the run stopped on an MCU
    boundary with only 1-bit padding left, i.e. exactly at the RST marker."""
    jl, jc = jumps
    pos, pred, starts, out = start, [0, 0, 0], [], []
    while True:
        left = nbits - pos
        if left <= 7:
            pad = (words[pos >> 3] >> (24 - (pos & 7) - left)) & ((1 << left) - 1)
            return (out if collect else len(starts)), starts, pos, pad == (1 << left) - 1
        if len(starts) >= max_mcus:
            break
        starts.append(pos)
        prev = tuple(pred)
        mcu = []
        for b in blocks:
            dct, act, ci, q = b[:4]
            v = dct[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
            if not v: return (out if collect else len(starts) - 1), starts, pos, False
            pos += v >> 8
            s = v & 255
            if s > 11: return (out if collect else len(starts) - 1), starts, pos, False
            diff = 0
            if s:
                diff = (words[pos >> 3] >> (24 - (pos & 7) - s)) & ((1 << s) - 1)
                pos += s
                if diff < (1 << (s - 1)): diff -= (1 << s) - 1
                pred[ci] += diff
            k, ac, eob = 1, [], False
            while k < 64:
                v = act[(words[pos >> 3] >> (8 - (pos & 7))) & 0xFFFF]
                if not v: return (out if collect else len(starts) - 1), starts, pos, False
                pos += v >> 8
                rs = v & 255
                s2 = rs & 15
                if s2:
                    k += rs >> 4
                    if k > 63 or s2 > 10 or (1 << (s2 - 1)) * q[k] > 2600:
                        return (out if collect else len(starts) - 1), starts, pos, False
                    val = (words[pos >> 3] >> (24 - (pos & 7) - s2)) & ((1 << s2) - 1)
                    pos += s2
                    if val < (1 << (s2 - 1)): val -= (1 << s2) - 1
                    ac.append((rs >> 4, s2, val))
                    k += 1
                elif rs == 0xF0:
                    k += 16
                    ac.append((15, 0, 0))
                elif rs == 0:
                    eob = True
                    break
                else:
                    return (out if collect else len(starts) - 1), starts, pos, False
            if pos > nbits: return (out if collect else len(starts) - 1), starts, pos, False
            mcu.append((ci, diff, ac, eob))
        if len(starts) > 1 and any(abs(pred[ci] - prev[ci]) > (jl if ci == 0 else jc) for ci in range(3)):
            return (out if collect else len(starts) - 1), starts, pos, False
        if collect: out.append(mcu)
    return (out if collect else len(starts)), starts, pos, False

def _mcu_dc(mcus) -> np.ndarray:
    """Absolute DC per MCU and component (mean over the component's blocks), quantized units."""
    out = np.full((len(mcus), 3), np.nan)
    pred = [0, 0, 0]
    for m, mcu in enumerate(mcus):
        acc, cnt = [0.0, 0.0, 0.0], [0, 0, 0]
        for ci, diff, _ac, _e in mcu:
            pred[ci] += diff; acc[ci] += pred[ci]; cnt[ci] += 1
        for ci in range(3):
            if cnt[ci]: out[m, ci] = acc[ci] / cnt[ci]
    return out

def _rebase(mcus, base):
    """Shift a DC chain: add base[ci] to the first block of each component of mcus[0]."""
    if not mcus:
        return mcus
    seen, first = set(), []
    for ci, d, ac, e in mcus[0]:
        if ci not in seen:
            d += int(base[ci]); seen.add(ci)
        first.append((ci, d, ac, e))
    return [first] + mcus[1:]

def _chain_end(mcus) -> list:
    """DC predictors after a run of MCUs decoded from fresh predictors."""
    p = [0, 0, 0]
    for mcu in mcus:
        for ci, d, _a, _e in mcu: p[ci] += d
    return p

def _realign_interval(buf, n_mcu, keep, blocks, jumps, nb, min_tail: int = 4,
                      tau: float = 20.0, max_med: float = 12.0):
    """End-anchored recovery of a damaged restart interval that is one MCU row.

    Measured on the 3 damaged files: bytes are lost or garbled INSIDE an
    interval, but the Huffman stream self-synchronizes and the data after the
    damage decodes exactly up to the RST marker. Those last MCUs belong at the
    END of the row (the old resync searched only 768 bits / 16 lost MCUs and
    placed tails wrongly or not at all).
      - one run decodes from the marker to the next one: the loss sits inside
        it (sometimes before MCU 0, which shifted whole rows sideways). Split
        it where left- vs right-aligned placement best matches the DC of the
        neighbor rows `nb` (n_mcu x 3, NaN = unknown).
      - otherwise: keep the strict head, scan forward for the first bit from
        which >= min_tail MCUs decode exactly to the marker.
    Each part gets its own DC offset (a corrupted DC diff shifts the rest of
    the chain): median DC difference against the neighbor rows. Junk MCUs at
    the junction are trimmed (dropping one costs `tau` pixel levels, keeping
    one costs its DC mismatch). Clean rows of IMG_3325 mismatch their
    neighbors by 2.9 levels per MCU (median, p99 14); a tail still above
    `max_med` is rejected. Returns (head, tail) as DC chains with absolute
    values from fresh predictors, head at [0, len(head)) and tail at
    [n_mcu - len(tail), n_mcu), or None."""
    nbits = len(buf) * 8
    if nbits < 64 or not np.isfinite(nb).any():
        return None
    w = np.array([1.0, 0.5, 0.5])
    qs = np.array([next((b[3][0] for b in blocks if b[2] == ci), 1) for ci in range(3)])

    def _offset(rel, ref):   # NaN where no reference for that component
        d = ref - rel
        return np.array([float(np.nanmedian(d[:, ci])) if np.isfinite(d[:, ci]).any() else np.nan
                         for ci in range(3)])

    def _cost(a, ref):   # per-MCU DC mismatch in pixel levels, unknown -> 0
        return np.nansum(np.abs(a - ref) * w * qs / 8.0, axis=1)

    words = _bit_words(buf)
    run, starts, end, exact = _parse_run(words, nbits, 0, blocks, jumps, n_mcu, collect=True)
    if exact and min_tail <= len(run) <= n_mcu:
        rel = _mcu_dc(run)
        X, shift = len(run), n_mcu - len(run)
        off_l = np.nan_to_num(_offset(rel[:32], nb[:min(X, 32)]))
        off_r = _offset(rel[-32:], nb[n_mcu - min(X, 32):])
        off_r = np.where(np.isnan(off_r), _offset(rel, nb[shift:]), off_r)
        if np.isnan(off_r[0]):
            return None
        off_r = np.nan_to_num(off_r)
        for _ in range(2):   # offsets from the last/first 32 MCUs, then from each side of the split
            lc, rc = _cost(rel + off_l, nb[:X]), _cost(rel + off_r, nb[shift:])
            tot = np.concatenate([[0.0], np.cumsum(lc)]) + rc.sum() - np.concatenate([[0.0], np.cumsum(rc)])
            g = int(np.argmin(tot))
            if g < X:
                o = _offset(rel[g:], nb[shift + g:])
                off_r = np.where(np.isnan(o), off_r, o)
            if g > 0:
                off_l = np.nan_to_num(_offset(rel[:g], nb[:g]))
        head, tail = run[:g], run[g:]
        tail = _rebase(tail, _chain_end(head))   # tail values relative to fresh predictors
    else:
        head = run[:keep]
        p = starts[keep] if keep < len(starts) else end
        while p < nbits - 8:
            n, st, _e, ex = _parse_run(words, nbits, p, blocks, jumps, n_mcu - len(head))
            if ex and n >= min_tail:
                break
            # converged into real data, then hit more damage: resume near that point
            p = st[n - 2] if n >= 8 else p + 1
        else:
            return None
        tail = _parse_run(words, nbits, p, blocks, jumps, n_mcu - len(head), collect=True)[0]
        off_l = np.nan_to_num(_offset(_mcu_dc(head)[:32], nb[:min(len(head), 32)])) if head else np.zeros(3)
        rel = _mcu_dc(tail)
        off_r = _offset(rel, nb[n_mcu - len(tail):])
        if np.isnan(off_r).any():   # no vertical reference: assume continuity with the head
            if not head:
                return None
            off_r = np.where(np.isnan(off_r), _mcu_dc(head)[-1] + off_l - rel[0], off_r)
    if not tail:
        return None
    oh, ot = np.round(off_l), np.round(off_r)
    ch = _cost(_mcu_dc(head) + oh, nb[:len(head)]) if head else np.zeros(0)
    ct = _cost(_mcu_dc(tail) + ot, nb[n_mcu - len(tail):])
    gh = int(np.argmin(np.concatenate([[0.0], np.cumsum(ch)]) + tau * (len(head) - np.arange(len(head) + 1))))
    gt = int(np.argmin(tau * np.arange(len(tail) + 1) + ct.sum() - np.concatenate([[0.0], np.cumsum(ct)])))
    # the loss cuts through an MCU: the one on each side of the junction is junk
    gh, gt = max(0, gh - 1), gt + 1
    if len(tail) - gt < min_tail or np.median(ct[gt:]) > max_med:
        return None
    return _rebase(head[:gh], oh), _rebase(tail[gt:], np.array(_chain_end(tail[:gt])) + ot)

def repair_baseline_v3(data: bytes, segs, params, results, margin: int = 2):
    ecs_i = next(i for i, s in enumerate(segs) if s.marker is None)
    out = bytearray(b"\xff\xd8")
    for s in segs[:ecs_i]: out += data[s.start:s.end]
    kept = 0
    prev_last_dc = None
    bad: list[tuple[int, int, int, int]] = []
    enc = params.get("enc") or _enc_tables(params.get("dht", {}))
    blocks = params["blocks"]
    ri = params.get("ri", 0)
    mx = params.get("mx", 1)
    all_mcus = {}
    resync_stats = {
        "attempted": 0,
        "success": 0,
        "cut": 0,
        "reasons": {
            "head_decode_failed": 0,
            "probe_not_found": 0,
            "cost_above_threshold": 0,
            "accepted_relative": 0,
            "tail_decode_failed": 0,
            "encode_failed": 0,
            "no_enc_or_bounds": 0,
            "too_few_remaining": 0,
        },
        "realigned": 0,
    }

    dc_lim_l, dc_lim_c = _dc_jump_limits(blocks)
    # End-anchored realignment needs interval k == MCU row k. Pre-decode the
    # clean rows once: their DCs are the vertical reference for damaged rows.
    realign = bool(ri) and ri == mx and bool(enc)
    row_dc: dict[int, np.ndarray] = {}
    med_len = float(np.median([len(r[6]) for r in results if r[2] is None] or [0]))
    if realign:
        for k, r in enumerate(results):
            if r[2] in (None, "excess data"):
                c, _ = _decode_coeffs(r[6], r[7], blocks)
                for m_idx, m_c in enumerate(c):
                    all_mcus[k * ri + m_idx] = m_c
                if len(c) == r[7]:
                    row_dc[k] = _mcu_dc(c)

    def _realigned_piece(k, n_mcu, head, tail):
        """Encode head + DC-ramp placeholders + offset-corrected tail."""
        idx_base = k * ri
        n_lost = n_mcu - len(head) - len(tail)
        p_head = [0, 0, 0]
        for mr in head:
            for ci2, d2, _a, _e in mr: p_head[ci2] += d2
        first = {}
        for ci2, d2, _a, _e in tail[0]:
            first.setdefault(ci2, d2)
        target = [first.get(ci, 0) for ci in range(3)]
        cur, ph = p_head[:], []
        for i in range(n_lost):
            ref_m = all_mcus.get(idx_base + len(head) + i - mx)
            mr_ph = []
            for j, bb in enumerate(blocks):
                ci2 = bb[2]
                # DC ramp from the head tone to the tail tone (placeholders are masked)
                want = p_head[ci2] + round((target[ci2] - p_head[ci2]) * (i + 1) / (n_lost + 1))
                d = want - cur[ci2] if ci2 not in [b[2] for b in blocks[:j]] else 0
                cur[ci2] += d
                ac2, e2 = ([], True)
                if ref_m is not None and j < len(ref_m) and ref_m[j][0] == ci2:
                    ac2, e2 = ref_m[j][2], ref_m[j][3]
                mr_ph.append((ci2, d, ac2, e2))
            ph.append(mr_ph)
        seen, t0 = set(), []
        for ci2, d2, ac2, e2 in tail[0]:
            if ci2 not in seen:
                d2 = d2 - cur[ci2]; seen.add(ci2)
            t0.append((ci2, d2, ac2, e2))
        rec = _encode_interval(head + ph + [t0] + tail[1:], blocks, enc)
        if rec is None:
            return None
        for m_idx, m_c in enumerate(head):
            all_mcus[idx_base + m_idx] = m_c
        for m_idx, m_c in enumerate(tail):
            all_mcus[idx_base + n_mcu - len(tail) + m_idx] = m_c
        return rec.replace(b"\xff\x00", b"\xff"), n_lost
    for k, (n_ok, starts, reason, pos, first_dc, last_dc, buf, n_mcu) in enumerate(results):
        if k: out += bytes([0xFF, 0xD0 + (k - 1) % 8])
        idx_base = k * ri if ri else 0
        dc_incoherent = False
        # With restart intervals the DC predictors reset at every RST: the boundary
        # jump between rows is image content, there is no drift to correct.
        if ri == 0 and reason is not None and prev_last_dc is not None and first_dc is not None and n_ok > 0:
            for ci in range(min(len(prev_last_dc), len(first_dc))):
                if abs(prev_last_dc[ci] - first_dc[ci]) > (dc_lim_l if ci == 0 else dc_lim_c):
                    dc_incoherent = True
                    break
        
        recoded = None
        if dc_incoherent and enc:
            delta = [prev_last_dc[ci] - first_dc[ci] for ci in range(min(len(prev_last_dc), len(first_dc)))]
            n_target = n_mcu if reason is None else max(0, n_ok - margin)
            if n_target > 0:
                coeffs, _ = _decode_coeffs(buf, n_target, blocks)
                if len(coeffs) == n_target:
                    recoded = _encode_interval(coeffs, blocks, enc, dc_shift=delta)
                    for m_idx, m_c in enumerate(coeffs):
                        all_mcus[idx_base + m_idx] = m_c
            if recoded is not None:
                # FIX1: _BitW già fa stuffing → normalizza prima di re-stuffare
                piece = recoded.replace(b"\xff\x00", b"\xff")
                kept += n_target
                if n_target < n_mcu:
                    bad.append((k, n_mcu, n_target, n_mcu))
                if last_dc is not None:
                    prev_last_dc = tuple(last_dc[ci] + delta[ci] for ci in range(len(delta)))
        
        if recoded is None:
            if reason is None:
                kept += n_mcu; piece = buf; prev_last_dc = last_dc
                if not realign:   # realign pre-decoded clean rows already
                    coeffs_ok, _ = _decode_coeffs(buf, n_mcu, blocks)
                    for m_idx, m_c in enumerate(coeffs_ok):
                        all_mcus[idx_base + m_idx] = m_c
            elif reason == "excess data":
                kept += n_mcu; piece = _cut_bits(buf, pos); prev_last_dc = last_dc
                if not realign:
                    coeffs_ok, _ = _decode_coeffs(buf, n_mcu, blocks)
                    for m_idx, m_c in enumerate(coeffs_ok):
                        all_mcus[idx_base + m_idx] = m_c
            elif dc_incoherent:
                # Passo 3: degrado AC dei blocchi sospetti invece di scartare l'intero intervallo
                degraded = False
                if enc:
                    coeffs_dec, _ = _decode_coeffs(buf, n_mcu, blocks)
                    if len(coeffs_dec) > 0:
                        degraded_coeffs = _degrade_ac(coeffs_dec, 0, n_mcu, bad, k)
                        rec = _encode_interval(degraded_coeffs, blocks, enc)
                        if rec is not None:
                            piece = rec.replace(b"\xff\x00", b"\xff")
                            kept += len(degraded_coeffs)
                            degraded = True
                if not degraded:
                    piece = b""; bad.append((k, n_mcu, 0, n_mcu))
                prev_last_dc = None
            else:
                keep = max(0, n_ok - margin)
                sync_done = False
                # buffers far longer than their neighbors hold two intervals
                # (corrupted RST marker): their end is not this row's end
                if realign and buf and len(buf) <= 1.6 * med_len:
                    # mean DC of the clean rows above/below, else 2 rows away. Never a
                    # repaired row: one wrong tail would become the next row's reference
                    # (IMG_3325 rows 112-114 and 154-158 cascaded into streaks).
                    refs = [row_dc[j] for j in (k - 1, k + 1) if j in row_dc] or \
                           [row_dc[j] for j in (k - 2, k + 2) if j in row_dc]
                    refs = [r[:n_mcu] for r in refs if len(r) >= n_mcu]
                    nb = np.mean(refs, axis=0) if refs else np.full((n_mcu, 3), np.nan)
                    ra = _realign_interval(buf, n_mcu, keep, blocks, (dc_lim_l, dc_lim_c), nb)
                    if ra is not None:
                        done_ra = _realigned_piece(k, n_mcu, *ra)
                        if done_ra is not None:
                            piece, n_lost = done_ra
                            head, tail = ra[0], ra[1]
                            kept += len(head) + len(tail)
                            bad.append((k, n_mcu, len(head), len(head) + n_lost))
                            resync_stats["realigned"] += 1
                            sync_done = True
                if sync_done:
                    pass
                elif enc and 0 < keep < n_mcu - 1 and len(starts) > keep:
                    resync_stats["attempted"] += 1
                    head_m, _, head_r, _, _, _ = _decode_interval(buf, keep, blocks, dc_jump_luma=dc_lim_l, dc_jump_chroma=dc_lim_c)
                    if head_r in (None, "excess data") and head_m == keep:
                        head_coeffs, _ = _decode_coeffs(buf, keep, blocks)
                        if len(head_coeffs) == keep:
                            for m_idx, m_c in enumerate(head_coeffs):
                                all_mcus[idx_base + m_idx] = m_c
                            # Passo 4: cerca MCU verticalmente adiacente sopra
                            cand_raster = idx_base + n_ok + 1
                            ref_above = all_mcus.get(cand_raster - mx) if cand_raster >= mx else None
                            sync, fail_reason = _resync_interval(buf, n_mcu, n_ok, pos,
                                                                 last_dc or (0, 0, 0), blocks, window=768,
                                                                 probe=4, ref_mcu_above=ref_above,
                                                                 dc_bounds=(dc_lim_l, dc_lim_c), relax=True)
                            if sync is not None:
                                if fail_reason == "accepted_relative":
                                    resync_stats["reasons"]["accepted_relative"] += 1
                                _c, lost, _s, delta_s, b2, target = sync
                                tail_c, _ = _decode_coeffs(b2, target, blocks)
                                # Partial tail: keep what decoded before the next error,
                                # cover only the remainder with placeholder blocks.
                                if tail_c and len(tail_c) <= target:
                                    actual = len(tail_c)
                                    seen, fixed = set(), []
                                    for (ci2, d2, ac2, eob2) in tail_c[0]:
                                        if ci2 not in seen: d2 += delta_s[ci2]; seen.add(ci2)
                                        fixed.append((ci2, d2, ac2, eob2))
                                    tail_c[0] = fixed
                                    total_lost = n_mcu - keep - actual
                                    # DC-ramp placeholders: interpolate the flat band from
                                    # the head tone to the first tail tone instead of a
                                    # hard flat band (visible banding artifact).
                                    p_head = [0, 0, 0]
                                    for mr in head_coeffs:
                                        for (ci2, d2, _a, _e) in mr: p_head[ci2] += d2
                                    step = [(-delta_s[ci2]) / (total_lost + 1)
                                            for ci2 in range(min(3, len(p_head), len(delta_s)))]
                                    cur = p_head[:len(step)]
                                    ph = []
                                    for _i in range(total_lost):
                                        ref_m = all_mcus.get(idx_base + keep + _i - mx)
                                        mr_ph = []
                                        for j, bb in enumerate(blocks):
                                            ci2 = bb[2]
                                            d = int(round(step[ci2])) if ci2 < len(step) else 0
                                            if ci2 < len(cur): cur[ci2] += d
                                            ac2, e2 = [], True
                                            if ref_m is not None and j < len(ref_m) and ref_m[j][0] == ci2:
                                                ac2, e2 = ref_m[j][2], ref_m[j][3]
                                            mr_ph.append((ci2, d, ac2, e2))
                                        ph.append(mr_ph)
                                    rec = _encode_interval(head_coeffs + ph + tail_c, blocks, enc)
                                    if rec is not None:
                                        piece = rec.replace(b"\xff\x00", b"\xff")
                                        kept += keep + actual
                                        bad.append((k, n_mcu, keep, keep + total_lost))
                                        p = [0, 0, 0]
                                        for mr in head_coeffs + ph + tail_c:
                                            for (ci2, d2, _a, _e) in mr: p[ci2] += d2
                                        prev_last_dc = tuple(p); sync_done = True
                                        resync_stats["success"] += 1
                                        for m_idx, m_c in enumerate(tail_c):
                                            all_mcus[idx_base + keep + total_lost + m_idx] = m_c
                                    else:
                                        resync_stats["reasons"]["encode_failed"] += 1
                                else:
                                    resync_stats["reasons"]["tail_decode_failed"] += 1
                            else:
                                if fail_reason in resync_stats["reasons"]:
                                    resync_stats["reasons"][fail_reason] += 1
                        else:
                            resync_stats["reasons"]["head_decode_failed"] += 1
                    else:
                        resync_stats["reasons"]["head_decode_failed"] += 1
                else:
                    resync_stats["reasons"]["no_enc_or_bounds"] += 1
                if not sync_done:
                    resync_stats["cut"] += 1
                    kept += keep
                    piece = _cut_bits(buf, starts[keep] if keep < len(starts) else pos)
                    prev_last_dc = None if dc_incoherent else last_dc
                    if keep and enc:
                        head_c, _ = _decode_coeffs(buf, keep, blocks)
                        if head_c and len(head_c) == keep:
                            ph2 = []
                            for _i in range(n_mcu - keep):
                                ref_m = all_mcus.get(idx_base + keep + _i - mx)
                                mr_ph = []
                                for j, bb in enumerate(blocks):
                                    ac2, e2 = [], True
                                    if ref_m is not None and j < len(ref_m) and ref_m[j][0] == bb[2]:
                                        ac2, e2 = ref_m[j][2], ref_m[j][3]
                                    mr_ph.append((bb[2], 0, ac2, e2))
                                ph2.append(mr_ph)
                            rec2 = _encode_interval(head_c + ph2, blocks, enc)
                            if rec2 is not None:
                                # placeholders are not recovered data: kept stays at keep
                                piece = rec2.replace(b"\xff\x00", b"\xff")
                    bad.append((k, n_mcu, keep, n_mcu))
        out += piece.replace(b"\xff", b"\xff\x00")
    params["resync_stats"] = resync_stats
    out += b"\xff\xd9"
    return bytes(out), kept / params["mcus"], bad

def repair_baseline_v2(data: bytes, segs, params, results, margin: int = 2):
    return repair_baseline_v3(data, segs, params, results, margin)

def repair_baseline(data: bytes, segs, params, results, margin: int = 2):
    return repair_baseline_v3(data, segs, params, results, margin)

# --------------------------------------------------------------------------- B) Pixel Reconstruction & Inpainting

def _find_visual_glitches_safe(a: np.ndarray, force: bool = False, strict: bool = False) -> np.ndarray:
    """Accurately detects visual defects (corrupted flat areas, decoder fills, neon glitches).

    With strict=True (used when the file shows no binary evidence of damage) the
    thresholds tighten further: flat 128/0 fills have local variance near 0, while
    any real photo texture keeps local variance well above 5.
    """
    h, w, _ = a.shape
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)

    # Local variance using a 15x15 window
    blur = cv2.blur(gray, (15, 15))
    sq_blur = cv2.blur(gray**2, (15, 15))
    variance = np.maximum(0, sq_blur - blur**2)

    # 1. Indicator colors typical of decoder fills or stream corruption
    gray_tol, black_max, fill_var, neon_s, neon_v, neon_var = (
        (3, 2, 0.5, 220, 200, 10.0) if strict else (4, 3, 2.0, 200, 180, 40.0))
    is_gray = (np.abs(a[:, :, 0].astype(int) - 128) < gray_tol) & \
              (np.abs(a[:, :, 1].astype(int) - 128) < gray_tol) & \
              (np.abs(a[:, :, 2].astype(int) - 128) < gray_tol)
    is_black = (a[:, :, 0] < black_max) & (a[:, :, 1] < black_max) & (a[:, :, 2] < black_max)
    is_neon = (hsv[:, :, 1] > neon_s) & (hsv[:, :, 2] > neon_v)

    # Defect: flat fills OR noisy saturated desync spikes
    damage = (((is_gray | is_black) & (variance < fill_var)) | (is_neon & (variance < neon_var))).astype(np.uint8) * 255
    if force:
        is_white = (a[:, :, 0] > 248) & (a[:, :, 1] > 248) & (a[:, :, 2] > 248)
        damage = np.maximum(damage, (is_white & (variance < 5.0)).astype(np.uint8) * 255)

    # 2. Morphological cleanup: 3x3 kernel preserves thin structures
    damage = cv2.morphologyEx(damage, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(damage, connectivity=8)
    filtered = np.zeros_like(damage)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if area > 40 or (max(bw, bh) > 30 and min(bw, bh) <= 8):
            filtered[labels == i] = 255

    # 3. Generous dilation (19x19 ellipse, ~9px radius)
    dilated = cv2.dilate(filtered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    return dilated

def mask_row_bands(rgb: np.ndarray, thr: int = 12, min_frac: float = 0.10,
                   max_band: int = 40, grow: float = 0.03,
                   roi: np.ndarray | None = None, grid: int = 16,
                   budget: float = 0.06) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.int16)
    h, w = lab.shape[:2]
    sh = (8, 16, 20, 24, 28)
    up = np.median(np.stack([np.roll(lab, s, 0) for s in sh]), 0)
    dn = np.median(np.stack([np.roll(lab, -s, 0) for s in sh]), 0)
    dev = np.minimum(np.abs(lab - up).max(2), np.abs(lab - dn).max(2))
    cand = (dev > thr).astype(np.uint8)
    if roi is not None:
        # ROI gates at band level (not per pixel): damaged rows keep their
        # out-of-ROI streak columns detectable, e.g. the unmasked head part of
        # a partially resynced interval.
        row_hit = (roi > 0).any(axis=1)
        cand = cand * row_hit[:, None].astype(np.uint8)
    frac = cand.mean(1)
    core, edge = frac > min_frac, frac > grow
    mask = np.zeros((h, w), np.uint8)
    extra = np.zeros((h, w), np.uint8)
    y = 0
    while y < h:
        if not core[y]:
            y += 1; continue
        y1 = y
        while y1 > 0 and edge[y1 - 1] and y - y1 < 4: y1 -= 1
        y2 = y
        while y2 + 1 < h and core[y2 + 1]: y2 += 1
        while y2 + 1 < h and edge[y2 + 1] and y2 - y < 4: y2 += 1
        band_h = y2 - y1 + 1
        # allineamento griglia MCU: bordo entro 3 px da multiplo di grid
        aligned = ((y1 % grid <= 3) or (grid - y1 % grid <= 3) or
                   (y2 % grid <= 3) or (grid - y2 % grid <= 3))
        # FIX10: the cumulative MCU-row deficit shifts damage bands off the
        # 16-px grid (measured on IMG_3325: every rejected band starts at
        # y1%16==4, peak frac up to 0.95). Inside damaged neighborhoods (ROI
        # derived from the structural mask) a misaligned band with strong row
        # evidence (peak frac > 0.25) is masked anyway; without a ROI the
        # alignment rule is unchanged, so intact images are unaffected. The
        # extras are kept OUT of the budget recursion: letting them inflate
        # the pass-1 mask would raise thr globally and erase the fix.
        strong = (roi is not None and roi[y1:y2 + 1].any()
                  and frac[y1:y2 + 1].max() > 0.25)
        if band_h <= max_band:
            if aligned:
                mask[y1:y2 + 1] = cand[y1:y2 + 1] * 255   # niente fill first→last
            elif strong:
                band = cand[y1:y2 + 1]
                # FIX11: a speckled extras mask leaves damaged-but-subthreshold
                # pixels inside the band as trusted LaMa context. Measured on
                # IMG_3325 band 2868-2940 (v9): 68% of the band was unmasked and
                # LaMa re-synthesized stripes into 76% of its own fill there.
                # Solidify horizontally: full band rows over columns with band
                # evidence (>=2 px), closing gaps up to one MCU width, so LaMa
                # synthesizes from healthy rows above/below instead of from the
                # striped band itself. The aligned path is deliberately left
                # speckled: solidifying it would inflate the budgeted mask and
                # trigger the global thr auto-tightening (the fix10 lesson).
                colsup = (band.sum(axis=0) >= 2).astype(np.uint8)[None, :]
                colsup = cv2.morphologyEx(
                    colsup, cv2.MORPH_CLOSE,
                    np.ones((1, 2 * grid + 1), np.uint8))
                solid = np.repeat(colsup, band.shape[0], axis=0)
                extra[y1:y2 + 1] = np.maximum(band, solid) * 255
        # bande alte (>max_band) scartate: sono texture, non glitch
        y = y2 + 1
    mask[:20] = 0; mask[-20:] = 0
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    extra = cv2.dilate(extra, np.ones((5, 5), np.uint8))
    extra[:20] = 0; extra[-20:] = 0
    # auto-tightening se supera il budget (sulla parte strict)
    if mask.mean() / 255 > budget and thr < 40:
        base = mask_row_bands(rgb, thr + 6, min_frac * 1.6, max_band, grow, roi, grid, budget)
        return np.maximum(base, extra)
    return np.maximum(mask, extra)

def mask_bad_blocks(rgb, mcu=16, k=7.5, roi=None, budget=0.06):
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    H, W = ycc.shape[:2]
    ny, nx = (H + mcu - 1) // mcu, (W + mcu - 1) // mcu
    pad = np.pad(ycc, ((0, ny*mcu-H), (0, nx*mcu-W), (0, 0)), mode='edge')
    blk = pad.reshape(ny, mcu, nx, mcu, 3).mean(axis=(1, 3))
    med = cv2.medianBlur(blk, 5)
    dev = np.abs(blk - med)
    scale = np.median(dev, axis=(0, 1)) * 1.4826 + 1e-3
    z = dev / scale
    score = np.maximum(np.maximum(z[..., 1], z[..., 2]), z[..., 0] / 1.5)
    rp_max = None
    if roi is not None:
        rp = np.pad(roi, ((0, ny*mcu-H), (0, nx*mcu-W)), mode='edge')
        rp_max = rp.reshape(ny, mcu, nx, mcu).max(axis=(1, 3)) > 0
        score = np.where(rp_max, score, 0.0)
    bad = score > k
    if bad.mean() > budget:
        # Keep only the most anomalous blocks within budget instead of dropping all
        flat = score[bad]
        if flat.size == 0:
            return np.zeros((H, W), np.uint8)
        thr_b = float(np.quantile(score.ravel(), max(0.0, 1.0 - budget)))
        bad = score >= max(k, thr_b)
    m = np.repeat(np.repeat(bad, mcu, 0), mcu, 1)[:H, :W].astype(np.uint8) * 255
    return cv2.dilate(m, np.ones((5, 5), np.uint8))

def mask_chroma_spots(rgb: np.ndarray, thr: int = 45, sat_min: int = 150,
                      max_area: int = 60, max_total: float = 0.0005) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    med = cv2.medianBlur(lab, 9)
    dev = np.abs(lab.astype(np.int16) - med.astype(np.int16)).max(2)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    cand = ((dev > thr) & (sat > sat_min)).astype(np.uint8) * 255
    n, cc, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    out = np.zeros_like(cand); tot = 0
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a <= max_area:
            out[cc == i] = 255; tot += a
    if tot > max_total * rgb.shape[0] * rgb.shape[1]:
        return np.zeros_like(cand)   # troppi "spots" = texture reale: skip
    return cv2.dilate(out, np.ones((3, 3), np.uint8))

def neon_score(rgb: np.ndarray) -> int:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return int(((hsv[:, :, 1] > 190) & (hsv[:, :, 2] > 190)).sum())

def detail_score(rgb, healthy=None) -> float:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    if healthy is not None and healthy.any():
        return float(np.mean(np.abs(lap[healthy])))
    return float(np.mean(np.abs(lap)))

def _guarded(fn_rgb, name: str, log: list,
             neon_thr: float = 1.05, neon_margin: int = 200,
             detail_thr: float = 0.95, healthy: np.ndarray | None = None) -> np.ndarray:
    rgb_in, fn = fn_rgb
    n_before = neon_score(rgb_in)
    d_before = detail_score(rgb_in, healthy)
    rgb_out = fn(rgb_in)
    n_after = neon_score(rgb_out)
    d_after = detail_score(rgb_out, healthy)
    if n_after > n_before * neon_thr + neon_margin:
        log.append(f"{name}: SCARTATO neon ({n_before}->{n_after})")
        return rgb_in
    if d_before > 0 and d_after < d_before * detail_thr:
        log.append(f"{name}: SCARTATO detail ({d_before:.1f}->{d_after:.1f})")
        return rgb_in
    log.append(f"{name}: neon {n_before}->{n_after} detail {d_before:.1f}->{d_after:.1f}")
    return rgb_out

def _dc_offsets(lab, mcu_h=16, thr=5.0, max_off=30.0, min_agree=0.55,
                min_corr=0.60, valid=None, rows_per_interval=1, roi_rows=None):
    H, W = lab.shape[:2]
    valid = np.ones((H, W), bool) if valid is None else valid.astype(bool)
    n_rows = (H + mcu_h - 1) // mcu_h            # ceil: 3480 non è multiplo di 16
    k = max(2, min(8, mcu_h // 2))
    jumps = np.zeros((n_rows, 3), np.float32)
    for j in range(1, n_rows):
        y = j * mcu_h
        if y + k > H: break
        if roi_rows is not None and not roi_rows[j]: continue
        m = valid[y] & valid[y - 1]
        if m.sum() < 0.25 * W: continue
        d = lab[y][m] - lab[y - 1][m]
        med = np.median(d, axis=0)
        if np.max(np.abs(med)) <= thr: continue
        if np.max(np.abs(med)) > max_off: continue        # bordo reale, non drift
        mad = float(np.median(np.abs(d[:, 0] - med[0])) * 1.4826)
        if np.mean(np.abs(d[:, 0] - med[0]) <= max(3.0, 2.0 * mad)) < min_agree:
            continue                                      # salto non uniforme
        a = lab[y-k:y, :, 0].mean(0); b = lab[y:y+k, :, 0].mean(0)
        a = a - a.mean(); b = b - b.mean()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        noise_prof = mad / np.sqrt(2.0 * k) * np.sqrt(W)
        if max(na, nb) > 2.5 * noise_prof:                # c'è struttura: verifica che continui
            c = 0.0 if min(na, nb) < 1e-6 else float(np.dot(a, b) / (na * nb))
            if c < min_corr: continue
        jumps[j] = med
    off_row = np.zeros((n_rows, 3), np.float32); acc = np.zeros(3, np.float32)
    for j in range(n_rows):
        if rows_per_interval and j % rows_per_interval == 0: acc[:] = 0   # reset a inizio intervallo
        acc = np.clip(acc + jumps[j], -max_off, max_off)
        off_row[j] = acc
    if not np.any(off_row): return None
    return np.repeat(off_row, mcu_h, axis=0)[:H][:, None, :]   # (H,1,3) broadcastabile

def fix_interval_dc(rgb, mcu_h=16, damage_mask=None, rows_per_interval=1, use_roi=True):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    H = lab.shape[0]
    valid = None if damage_mask is None else (damage_mask == 0)
    roi_rows = None
    if use_roi and damage_mask is not None and damage_mask.any():
        rd = damage_mask.any(axis=1)
        n = (H + mcu_h - 1) // mcu_h
        roi_rows = np.array([rd[max(0, j*mcu_h-mcu_h):min(H, (j+1)*mcu_h+mcu_h)].any()
                             for j in range(n)])
    off = _dc_offsets(lab, mcu_h=mcu_h, valid=valid,
                      rows_per_interval=rows_per_interval, roi_rows=roi_rows)
    if off is None: return rgb                      # ← no-op: foto sane intatte
    return cv2.cvtColor(np.clip(lab - off, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

def fix_head_dc_drift(im: Image.Image, bad, structural_mask, params: dict,
                      rows_per_interval: int = 1):
    """Rescue or quarantine resynced restart-interval segments.

    A corrupted DC coefficient right after a restart marker shifts the DC
    prediction for the rest of that interval: the segment decodes exactly one
    MCU row tall (the RST reset contains the damage) with wrong brightness.
    Two distinct sub-cases, measured on the 3 real damaged files:

      - SHIFTED REAL CONTENT: the AC texture continues from the row above
        (vertical-profile correlation >= 0.75) but sits at a constant offset
        (e.g. interval 35 of IMG_3325: +141 luma flat band). Fix: subtract the
        offset -> real texture is recovered for free.

      - DC GARBAGE: bit flips also destroyed the ACs; the segment texture does
        NOT continue from above (correlation < 0.75) and its brightness is
        inconsistent with BOTH neighbors with the SAME sign (e.g. interval 113:
        -110/-113, correlation 0.51, visibly noise). Fix: mask the segment so
        LaMa re-synthesizes it from the surrounding scene.

    A segment is acted on only with converging evidence: it belongs to a
    bitstream-repaired interval (bad list, keep > 0), its median luma offset
    vs the row above is >= 35 AND vs the row below is >= 25 with the same
    sign (a genuine scene edge matches one neighbor, so the signs differ),
    and the offset is uniform (>= 50% of valid columns within 3*MAD).
    Intervals are re-evaluated in a fixed-point loop (max 3 passes) so that
    runs of consecutive damaged intervals are resolved once a neighbor is
    corrected; corrections are idempotent (corrected segments measure ~0).
    """
    # interval k == MCU row k only when the restart interval is exactly one row
    if cv2 is None or not bad or params.get("ri") != params.get("mx"):
        return im, [], None
    rgb = np.asarray(im.convert("RGB"))
    H, W = rgb.shape[:2]
    if structural_mask is not None and structural_mask.shape[:2] != (H, W):
        structural_mask = None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mcu_w = 8 * params.get("hmax", 2)
    mcu_h = 8 * params.get("vmax", 2)
    badmap = {k: (n_mcu, keep, end) for k, n_mcu, keep, end in bad}
    extra_mask = np.zeros((H, W), np.uint8)
    corrected_bands = set()
    log = []

    def _corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0

    def _usable(j):
        """An interval is a usable reference if it is intact or resynced with
        kept head content; only fully-placeholdered intervals are skipped."""
        info = badmap.get(j)
        return info is None or info[1] > 0

    def _ref_rows(y_first, upward):
        """Walk over fully-placeholdered intervals (synthetic DC ramps, not
        scene content) to find usable reference rows."""
        if upward:
            r1, r2 = y_first - mcu_h, y_first
            while r1 >= 0 and not _usable(r1 // mcu_h):
                r2, r1 = r1, r1 - mcu_h
            return (r1, r2) if r1 >= 0 else None
        r1, r2 = y_first, y_first + mcu_h
        while r2 <= H and not _usable(r1 // mcu_h):
            r1, r2 = r2, r2 + mcu_h
        return (r1, r2) if r2 <= H else None

    # Fixed-point iteration: in a run of consecutive damaged intervals the
    # neighbors are unreliable references until they are corrected.
    acted = set()
    for _pass in range(3):
        changed = False
        for k in sorted(badmap):
            n_mcu_t, keep, end = badmap[k]
            if keep <= 0:
                continue
            y1, y2 = k * mcu_h, min(H, (k + 1) * mcu_h)
            if y1 - mcu_h < 0 or y2 + mcu_h > H:
                continue
            up_ref = _ref_rows(y1, True)
            dn_ref = _ref_rows(y2, False)
            if up_ref is None or dn_ref is None:
                continue
            ry1, ry2 = up_ref
            dy1, dy2 = dn_ref
            segs = []
            if keep > 0: segs.append((0, keep * mcu_w))
            if end < n_mcu_t: segs.append((end * mcu_w, W))
            for (x1, x2) in segs:
                if x2 - x1 < 2 * mcu_w:
                    continue
                vm = np.ones(W, bool)
                if structural_mask is not None:
                    vm = ((structural_mask[ry1:ry2].max(axis=0) == 0)
                          & (structural_mask[y1:y2].max(axis=0) == 0)
                          & (structural_mask[dy1:dy2].max(axis=0) == 0))
                vm[:x1] = False; vm[x2:] = False
                if vm.sum() < 32:
                    continue
                curL = lab[y1:y2, :, 0][:, vm]
                dUp = curL - lab[ry1:ry2, :, 0][:, vm]
                dDn = curL - lab[dy1:dy2, :, 0][:, vm]
                oU = float(np.median(dUp)); oD = float(np.median(dDn))
                mad = float(np.median(np.abs(dUp - oU)) * 1.4826)
                agree = float((np.abs(dUp - oU) <= max(8.0, 3.0 * mad)).mean())
                min_agree = 0.60 if abs(oU) < 30.0 else 0.50
                if abs(oU) < 16.0 or abs(oD) < 12.0 or (oU > 0) != (oD > 0) or agree < min_agree:
                    continue
                if (k, x1) in acted:
                    continue
                c_up = _corr(curL.mean(axis=1), lab[ry1:ry2, :, 0][:, vm].mean(axis=1))
                ca_mad = float(np.median(np.abs(
                    (lab[y1:y2, :, 1][:, vm] - lab[ry1:ry2, :, 1][:, vm])
                    - np.median(lab[y1:y2, :, 1][:, vm] - lab[ry1:ry2, :, 1][:, vm])
                )) * 1.4826)
                cb_mad = float(np.median(np.abs(
                    (lab[y1:y2, :, 2][:, vm] - lab[ry1:ry2, :, 2][:, vm])
                    - np.median(lab[y1:y2, :, 2][:, vm] - lab[ry1:ry2, :, 2][:, vm])
                )) * 1.4826)
                chroma_noisy = max(ca_mad, cb_mad) > 12.0
                c_thr = 0.85 if abs(oU) < 50.0 else 0.75
                seg_desc = f"interval {k} mcus[{x1 // mcu_w}:{x2 // mcu_w}]"
                if c_up >= c_thr and not chroma_noisy:
                    # shifted real content: subtract the offset, keep the texture
                    sL = float(np.clip(0.5 * (oU + oD), -255.0, 255.0))
                    for ch in range(3):
                        region = lab[y1:y2, :, ch]
                        if ch == 0:
                            off = sL
                        else:
                            off = float(np.median(region[:, vm] - lab[ry1:ry2, :, ch][:, vm]))
                            off = float(np.clip(off, -60.0, 60.0))
                        region[:, vm] -= off
                    log.append(f"head DC drift: {seg_desc} shift {sL:+.0f} corrected "
                               f"(corr {c_up:.2f}, up {oU:+.0f} / down {oD:+.0f})")
                else:
                    # texture does not continue: DC garbage -> mask for LaMa
                    extra_mask[y1:y2, x1:x2] = 255
                    log.append(f"head DC garbage: {seg_desc} masked for AI "
                               f"(corr {c_up:.2f}, up {oU:+.0f} / down {oD:+.0f})")
                acted.add((k, x1))
                if c_up >= c_thr and not chroma_noisy:
                    corrected_bands.add((y1, y2))
                changed = True
        if not changed:
            break
    if not log:
        return im, log, None
    # Paste only the corrected bands back into the original RGB: a full-image
    # LAB round-trip would shift every pixel by +/-1.
    out = rgb.copy()
    for (y1b, y2b) in sorted(corrected_bands):
        out[y1b:y2b] = cv2.cvtColor(np.clip(lab[y1b:y2b], 0, 255).astype(np.uint8),
                                    cv2.COLOR_LAB2RGB)
    fixed = Image.fromarray(out)
    for key in ("exif", "icc_profile"):
        try:
            if im.info.get(key): fixed.info[key] = im.info[key]
        except Exception:
            pass
    return fixed, log, (extra_mask if extra_mask.any() else None)

def mask_boundary_mismatch(im: Image.Image, bad, structural_mask, params: dict,
                           rows_per_interval: int = 1, thr: float = 10.0, gap: int = 3):
    """Extend the structural mask over MCUs the decoder accepted but that are garbage.

    A bit flip is detected by the Huffman decoder tens of MCUs after it happens
    (keep = n_ok - margin is too optimistic), and a resynced tail can land at a
    wrong offset. Measured on IMG_3325: 814 unmasked garbage MCUs in 49/66
    damaged intervals. Classic JPEG boundary matching: an MCU whose top AND
    bottom edges both jump against the neighboring rows, more than its own
    inner vertical gradient, is not scene content (a real edge crosses at most
    one boundary). 0 false positives on 17767 healthy MCUs of IMG_3325 at
    thr=8. Starting from the damaged range [a, b), walk outward while MCUs are
    flagged, tolerating `gap` clean MCUs.
    Returns (mask, n_mcus) or (None, 0)."""
    if cv2 is None or not bad or params.get("ri") != params.get("mx"):  # interval k == MCU row k
        return None, 0
    rgb = np.asarray(im.convert("RGB"))
    H, W = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    mw, mh = 8 * params.get("hmax", 2), 8 * params.get("vmax", 2)
    nx = W // mw
    sm = structural_mask if structural_mask is not None and structural_mask.shape == (H, W) \
        else np.zeros((H, W), np.uint8)
    out = np.zeros((H, W), np.uint8)
    n_ext = 0
    for k, n_mcu, a, b in bad:
        y1, y2 = k * mh, (k + 1) * mh
        if y1 < 1 or y2 >= H:
            continue
        cur = lab[y1:y2]
        top = np.abs(cur[0] - lab[y1 - 1]).max(1)
        bot = np.abs(cur[-1] - lab[y2]).max(1)
        inner = np.abs(np.diff(cur, axis=0)).max(2).mean(0)
        okT, okB = sm[y1 - 1] == 0, sm[y2] == 0
        # Masked neighbor row (placeholder) is no reference: use the other side
        # alone with a doubled threshold; no usable side -> never flagged.
        s = np.where(okT & okB, np.minimum(top, bot) - inner,
                     np.where(okT, top - inner - thr, np.where(okB, bot - inner - thr, -1e3)))
        flag = s[:nx * mw].reshape(nx, mw).mean(1) > thr
        both = (okT & okB)[:nx * mw].reshape(nx, mw).all(1)
        n_cols = min(n_mcu, nx)

        def _walk(start, step):
            last, miss, c = None, 0, start
            while 0 <= c < n_cols:
                if flag[c]:
                    last, miss = c, 0
                else:
                    miss += 1
                    if miss > gap: break
                c += step
            return last

        spans = []
        h0 = _walk(a - 1, -1) if a > 0 else None
        if h0 is not None: spans.append((h0, a))
        t1 = _walk(b, 1) if b < n_cols else None
        if t1 is not None: spans.append((b, t1 + 1))
        # isolated flagged MCUs beyond the walk: mask them alone, not the clean
        # gaps in between (gap=200 masked +933 MCUs for +273 hits). Two-sided
        # only: 0 FP was measured for that test; one side can be a real edge.
        covered = np.zeros(n_cols, bool)
        for c1, c2 in spans: covered[c1:c2] = True
        covered[a:b] = True
        spans += [(int(c), int(c) + 1) for c in np.flatnonzero(flag[:n_cols] & both[:n_cols] & ~covered)]
        for c1, c2 in spans:
            out[y1:y2, c1 * mw:min(W, c2 * mw)] = 255
            n_ext += c2 - c1
    if not n_ext:
        return None, 0
    return cv2.dilate(out, np.ones((9, 9), np.uint8)), n_ext

def mask_thin_row_glitches(rgb: np.ndarray, thr: int = 14, min_len: int = 40) -> np.ndarray:
    return mask_row_bands(rgb, thr=thr)

def mask_from_lost(w, h, params, bad, ri, mx):
    hmax, vmax = params["hmax"], params["vmax"]
    mcu_w, mcu_h = 8 * hmax, 8 * vmax
    mask = np.zeros((h, w), np.uint8)
    for k, n_mcu, a, b in bad:
        for m in range(a, b):
            idx = k * ri + m
            r, c = idx // mx, idx % mx
            y1, x1 = r * mcu_h, c * mcu_w
            mask[y1:min(h, y1 + mcu_h), x1:min(w, x1 + mcu_w)] = 255
    return cv2.dilate(mask, np.ones((9, 9), np.uint8))

def _structural_mask_from_intervals(im: Image.Image, bad, params: dict) -> np.ndarray:
    if not bad: return np.zeros((im.size[1], im.size[0]), dtype=np.uint8)
    ri = params.get("ri", 0)
    mx = params.get("mx", (im.size[0] + 8 * params.get("hmax", 2) - 1) // (8 * params.get("hmax", 2)))
    return mask_from_lost(im.size[0], im.size[1], params, bad, ri, mx)

def lama_inpaint_tiled(lama, rgb: np.ndarray, mask: np.ndarray, tile_size: int = 1024, overlap: int = 256,
                       context: int = LAMA_CONTEXT) -> np.ndarray:
    if lama is None or mask.max() == 0:
        return rgb.copy()
    h, w = rgb.shape[:2]
    # Context dilation: LaMa must not treat undetected damaged pixels as
    # trusted context, and narrow strips give it no room to synthesize.
    if context > 0:
        mask_in = cv2.dilate(mask, np.ones((2 * context + 1, 2 * context + 1), np.uint8))
    else:
        mask_in = mask
    if h <= tile_size and w <= tile_size:
        rec = lama(Image.fromarray(rgb), Image.fromarray(mask_in))
        return np.array(rec)

    def _slices(length: int, tlen: int, ov: int) -> list[tuple[int, int]]:
        if length <= tlen: return [(0, length)]
        step = max(32, tlen - ov)
        out = []
        pos = 0
        while pos + tlen < length:
            out.append((pos, pos + tlen))
            pos += step
        out.append((length - tlen, length))
        return out

    y_slices = _slices(h, tile_size, overlap)
    x_slices = _slices(w, tile_size, overlap)

    accum_img = np.zeros((h, w, 3), dtype=np.float32)
    accum_weight = np.zeros((h, w), dtype=np.float32)

    for y1, y2 in y_slices:
        for x1, x2 in x_slices:
            tile_mask = mask_in[y1:y2, x1:x2]
            if tile_mask.max() == 0:
                continue

            th, tw = y2 - y1, x2 - x1
            wy = np.ones(th, dtype=np.float32)
            wx = np.ones(tw, dtype=np.float32)
            ry = min(overlap // 2, th // 4)
            rx = min(overlap // 2, tw // 4)
            if y1 > 0 and ry > 0: wy[:ry] = np.linspace(0.01, 1.0, ry)
            if y2 < h and ry > 0: wy[-ry:] = np.linspace(1.0, 0.01, ry)
            if x1 > 0 and rx > 0: wx[:rx] = np.linspace(0.01, 1.0, rx)
            if x2 < w and rx > 0: wx[-rx:] = np.linspace(1.0, 0.01, rx)
            weight = wy[:, None] * wx[None, :]

            tile_rgb = rgb[y1:y2, x1:x2]
            rec_tile = lama(Image.fromarray(tile_rgb), Image.fromarray(tile_mask))
            rec_np = np.array(rec_tile, dtype=np.float32)
            if rec_np.shape[:2] != (th, tw):
                rec_np = cv2.resize(rec_np, (tw, th), interpolation=cv2.INTER_LANCZOS4)

            accum_img[y1:y2, x1:x2] += rec_np * weight[..., None]
            accum_weight[y1:y2, x1:x2] += weight

    inpainted = rgb.copy().astype(np.float32)
    has_w = accum_weight > 0
    inpainted[has_w] = accum_img[has_w] / accum_weight[has_w, None]
    return np.clip(inpainted, 0, 255).astype(np.uint8)

def lama_inpaint_hybrid(lama, rgb: np.ndarray, mask: np.ndarray, tile: int = 1024, overlap: int = 256, gmax: int = 1536,
                        context: int = LAMA_CONTEXT) -> np.ndarray:
    return lama_inpaint_tiled(lama, rgb, mask, tile, overlap, context)

from photorepair_extras import restore_faces_selective

def fill_thin_strips(rgb: np.ndarray, inpainted: np.ndarray, mask: np.ndarray,
                     max_h: int = THIN_STRIP_MAX_H, max_shift: int = 16,
                     sigma: float = 3.0, hf_gain: float = 0.6) -> np.ndarray:
    """Edge-directed fill for thin horizontal holes (lost MCU rows).

    On 16-25 px tall, full-width strips LaMa propagates texture sideways
    (hair and knit turn into horizontal streaks on IMG_3325). With healthy
    rows right above and below, the structure is better taken from them: per
    column, pick the displacement d that best matches the top boundary row at
    x - d/2 with the bottom one at x + d/2 (edge direction), and interpolate
    along that line. LaMa contributes only its high frequencies (texture).
    Holes taller than max_h (several consecutive lost rows) keep LaMa as is."""
    if cv2 is None or not mask.any():
        return inpainted
    H, W = mask.shape
    lam = inpainted.astype(np.float32)
    # boundary rows may cross other holes: never read placeholder garbage there
    src = np.where((mask > 0)[..., None], lam, rgb.astype(np.float32))
    hf = lam - cv2.GaussianBlur(lam, (0, 0), sigma)
    out = lam.copy()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x0, y0, w, h = (int(v) for v in stats[i, :4])
        if h > max_h or y0 < 1 or y0 + h >= H:
            continue
        xa, xb = max(0, x0 - max_shift), min(W, x0 + w + max_shift)
        T, B = src[y0 - 1, xa:xb], src[y0 + h, xa:xb]
        xs = np.arange(xb - xa, dtype=np.float32)
        best = np.full(xs.size, np.inf, np.float32)
        disp = np.zeros(xs.size, np.float32)
        for d in range(-max_shift, max_shift + 1):
            t_ = np.stack([np.interp(xs - d / 2, xs, T[:, c]) for c in range(3)], 1)
            b_ = np.stack([np.interp(xs + d / 2, xs, B[:, c]) for c in range(3)], 1)
            cost = cv2.blur(np.abs(t_ - b_).sum(1)[None, :], (9, 1))[0] + 0.8 * abs(d)
            upd = cost < best
            best[upd], disp[upd] = cost[upd], d
        disp = cv2.medianBlur(disp[None, :], 5)[0]
        sub = cc[y0:y0 + h, xa:xb] == i
        for r in range(h):
            t = (r + 1) / (h + 1)
            row_m = sub[r]
            if not row_m.any():
                continue
            xt, xb_ = xs - t * disp, xs + (1 - t) * disp
            low = np.stack([(1 - t) * np.interp(xt, xs, T[:, c]) + t * np.interp(xb_, xs, B[:, c])
                            for c in range(3)], 1)
            y = y0 + r
            out[y, xa:xb][row_m] = low[row_m] + hf_gain * hf[y, xa:xb][row_m]
    return np.clip(out, 0, 255).astype(np.uint8)

def blend_masked(orig: Image.Image, new: Image.Image, mask_np: np.ndarray, feather: int = 15) -> Image.Image:
    """Seamlessly blends new content over the original: 100% inside mask, short outward feather."""
    binm = (mask_np > 0).astype(np.uint8)
    if feather <= 1:
        m = binm.astype(np.float32)[..., None]
    else:
        ramp = min(3.0, feather * 0.5)
        dist_out = cv2.distanceTransform(1 - binm, cv2.DIST_L2, 3)
        m = np.clip(1.0 - dist_out / ramp, 0.0, 1.0)[..., None]
    o = np.asarray(orig.convert("RGB"), np.float32)
    n = np.asarray(new.convert("RGB").resize(orig.size, Image.LANCZOS), np.float32)
    res = o * (1.0 - m) + n * m
    return Image.fromarray(np.clip(res, 0, 255).astype(np.uint8))

def _residual_anomaly_mask(rgb: np.ndarray, zone: np.ndarray, thr: int = REFINE_DEV_THR,
                           min_area: int = 60, budget: float = 0.35) -> np.ndarray:
    """FIX9: adaptive residual mask for the refinement pass.

    Flags pixels inside `zone` (already inpainted) whose per-channel LAB
    distance from the local expected distribution (21x21 median) exceeds
    `thr`. Components smaller than `min_area` px are texture/noise and are
    dropped; if the mask would cover more than `budget` of the zone the
    threshold tightens adaptively (mirrors mask_row_bands). The mask is
    clipped to `zone`: healthy pixels can never enter it by construction."""
    zone = zone.astype(bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    med = cv2.medianBlur(lab, 21)
    dev = np.abs(lab.astype(np.int16) - med.astype(np.int16)).max(2)
    zm = zone.mean()
    for t in (thr, thr + 6, thr + 12, thr + 20):
        m = ((dev > t) & zone).astype(np.uint8)
        if zm <= 0 or m.mean() / zm <= budget:
            break
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[cc == i] = 255
    return cv2.dilate(out, np.ones((5, 5), np.uint8)) * zone.astype(np.uint8)

def _zone_quality(rgb: np.ndarray, zone: np.ndarray) -> float:
    """FIX9: robust quality index for the refinement loop.

    Median |Laplacian| over the zone. Median (not mean: artifacts are sparse
    and high-contrast, so they inflate the mean and their legitimate removal
    would look like a quality DROP) is insensitive to localized artifacts as
    long as they cover less than half the zone; the mask budget (35%) keeps
    that invariant."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    vals = lap[zone]
    return float(np.median(vals)) if vals.size else 0.0

def refine_residuals(lama, rgb: np.ndarray, zone: np.ndarray, error_log: list,
                     max_passes: int = REFINE_PASSES) -> np.ndarray:
    """FIX9: light adaptive refinement over already-inpainted regions only.

    Pass 2/3 exclude pixels that were already inpainted, so residual artifacts
    inside those regions were only reachable by re-running the whole pipeline
    (with a JPEG generation loss). This pass re-detects them in place with an
    adaptive statistical mask (_residual_anomaly_mask) and re-runs LaMa on
    those pixels only, with a tight 3px blend. Stop criteria (automatic):
      - a pass is rejected by the neon/detail guard (_guarded),
      - the robust zone quality index (_zone_quality) worsens by >30%,
      - the residual count does not decrease vs the previous pass (no gain),
      - a pass changes less than 0.1% of the image,
      - fewer than REFINE_MIN_PX residual pixels remain, or max_passes.
    Healthy pixels outside `zone` are never modified (mask clipped to zone)."""
    if lama is None or zone is None or not zone.any():
        return rgb
    zone = cv2.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out = np.asarray(rgb).copy()
    done = np.zeros(out.shape[:2], bool)
    prev_px = None
    for p in range(max_passes):
        m = _residual_anomaly_mask(out, zone & ~done)
        n_px = int((m > 0).sum())
        if n_px < REFINE_MIN_PX:
            error_log.append(f"rifinitura {p + 1}: residui {n_px} px sotto soglia "
                             f"({REFINE_MIN_PX}) - skip")
            break
        if prev_px is not None and n_px >= prev_px:
            error_log.append(f"rifinitura {p + 1}: stop, nessun guadagno "
                             f"(residui {n_px} >= {prev_px} della passata precedente)")
            break
        prev_px = n_px
        q_before = _zone_quality(out, zone)

        def _do(r, _m=m):
            inp = lama_inpaint_tiled(lama, r, _m)
            return np.array(blend_masked(Image.fromarray(r), Image.fromarray(inp),
                                         _m, feather=3).convert("RGB"))

        hc = (zone & (m == 0)).astype(np.uint8)
        hc = cv2.erode(hc, np.ones((9, 9), np.uint8)).astype(bool)
        nxt = _guarded((out, _do), f"rifinitura {p + 1}", error_log,
                       healthy=hc if hc.any() else None)
        q_after = _zone_quality(nxt, zone)
        changed = float((np.abs(nxt.astype(np.int16) - out.astype(np.int16)).max(2) > 2).mean())
        error_log.append(f"rifinitura {p + 1}: {n_px} px residui, changed {changed:.2%}, "
                         f"quality zona {q_before:.2f}->{q_after:.2f}")
        if np.array_equal(nxt, out):
            break
        if q_before > 0 and q_after < 0.7 * q_before:
            error_log.append(f"rifinitura {p + 1}: SCARTATO over-smoothing "
                             f"(quality zona {q_before:.2f}->{q_after:.2f})")
            break
        out = nxt
        done |= (m > 0)
        if changed < 0.001:
            break
    return out

def reconstruct_pixels(im: Image.Image, structural_mask: np.ndarray | None = None,
                       report=None, force=False, visual=True, ref_path=None,
                       mcu_grid: int = 16, rows_per_interval: int = 1, evidence: bool = False,
                       bad=None, params: dict | None = None):
    if cv2 is None: return None
    rep = report or (lambda frac, msg: None)
    
    # Without binary evidence or force the visual detection runs in strict mode:
    # decoder fills have local variance near 0, healthy photo texture stays above 5.
    strict_visual = visual and not (force or evidence or
                                    (structural_mask is not None and structural_mask.any()))
    
    alpha = im.getchannel("A") if "A" in im.getbands() else None
    im = im.convert("RGB")
    rgb = np.array(im)
    h, w = rgb.shape[:2]
    
    rep(0.10, "analyzing image for visual and structural defects")

    # FIX4: DC drift pixel-domain — rimuove bande velate alla fonte, solo se c'è danno strutturale accertato
    if visual and structural_mask is not None and structural_mask.any():
        rgb = fix_interval_dc(rgb, mcu_h=mcu_grid, damage_mask=structural_mask,
                              rows_per_interval=rows_per_interval)
        im = Image.fromarray(rgb)

    mask_combined = np.zeros((h, w), dtype=np.uint8)
    if structural_mask is not None:
        mask_combined = np.maximum(mask_combined, structural_mask)
        
    vis_mask = None
    if visual:
        vis_mask = _find_visual_glitches_safe(rgb, force=force, strict=strict_visual)
        mask_combined = np.maximum(mask_combined, vis_mask)

    error_log = []

    # FIX2: ROI = dilazione della maschera strutturale; grid MCU dal bitstream
    roi = None
    if structural_mask is not None and structural_mask.any():
        roi = cv2.dilate(structural_mask, np.ones((33, 33), np.uint8))

    glitch = mask_row_bands(rgb, roi=roi, grid=mcu_grid) if visual else np.zeros((h, w), dtype=np.uint8)
    if glitch.any():
        mask_combined = np.maximum(mask_combined, glitch)
        error_log.append(f"maschera righe: {int((glitch > 0).sum())} pixel")

    blocks_m = mask_bad_blocks(rgb, mcu=mcu_grid, roi=roi) if visual else np.zeros((h, w), dtype=np.uint8)
    if blocks_m.any():
        mask_combined = np.maximum(mask_combined, blocks_m)
        error_log.append(f"maschera blocchi: {int((blocks_m > 0).sum())} pixel")

    if mask_combined.max() == 0:
        return None

    total_hole_ratio = np.count_nonzero(mask_combined) / mask_combined.size
    healthy = mask_combined == 0   # zone sane per detail_score

    engine = "OpenCV"
    res = None

    rep(0.30, "running tiled AI reconstruction (LaMa)...")
    lama = _get_lama()
    
    if lama is not None:
        try:
            rep(0.40, "running LaMa hybrid inpainting at native resolution...")
            error_log.append(f"LaMa: mask context +{LAMA_CONTEXT}px, structural blend feather {BLEND_FEATHER_STRUCT}px")
            inpainted_np = lama_inpaint_hybrid(lama, rgb, mask_combined)
            inpainted_np = fill_thin_strips(rgb, inpainted_np, mask_combined)
            inpainted_img = Image.fromarray(inpainted_np)
            mask_base = np.maximum(structural_mask if structural_mask is not None else 0,
                                   vis_mask if vis_mask is not None else 0)
            if blocks_m is not None and blocks_m.any():
                mask_base = np.maximum(mask_base, blocks_m)
            if mask_base.any():
                res = blend_masked(im, inpainted_img, mask_base, feather=BLEND_FEATHER_STRUCT)
            else:
                res = im
            if glitch.any():
                res = blend_masked(res, inpainted_img, glitch, feather=3)

            already_inpainted = (mask_combined > 0).copy()
            # Pass 2/3: re-detect stripes (guarded on neon + detail con insieme dinamico)
            if visual:
                before_pass = None   # frame state before the previous pass
                for pass_idx in range(2):
                    rgb_cur = np.array(res.convert("RGB"))
                    if before_pass is not None:
                        _da = np.abs(rgb_cur.astype(np.int16) - before_pass.astype(np.int16))
                        _changed = float((_da.max(axis=2) > 2).mean())
                        before_pass = None
                        if _changed < 0.05:
                            # Previous pass changed almost nothing: further passes
                            # would burn a full LaMa run for no visible gain.
                            error_log.append(
                                f"pass {pass_idx + 2} skipped: previous pass changed "
                                f"only {_changed:.2%} of pixels")
                            break
                    again = mask_row_bands(rgb_cur, roi=roi, grid=mcu_grid)
                    again[already_inpainted] = 0
                    if (again > 0).mean() < 0.0005:
                        break
                    error_log.append(f"pass {pass_idx+2} righe residue: {int((again > 0).sum())} pixel")
                    before_pass = rgb_cur
                    def _do_pass(r, _again=again, _lama=lama):
                        return np.array(blend_masked(Image.fromarray(r),
                                        Image.fromarray(lama_inpaint_tiled(_lama, r, _again)),
                                        _again, feather=3).convert("RGB"))
                    hc = ((mask_combined == 0) & (again == 0)).astype(np.uint8)
                    hc = cv2.erode(hc, np.ones((9, 9), np.uint8)).astype(bool)
                    rgb_cur = _guarded((rgb_cur, _do_pass), f"pass{pass_idx+2}", error_log,
                                       healthy=hc)
                    already_inpainted |= (again > 0)
                    res = Image.fromarray(rgb_cur)

            engine = f"LaMa (GPU {DEVICE.upper()})"
        except Exception as e:
            error_log.append(f"LaMa failed: {e}")
            traceback.print_exc()

    if res is None:
        rep(0.60, "OpenCV inpainting fallback...")
        repaired = cv2.inpaint(rgb, mask_combined, 5, cv2.INPAINT_TELEA)
        repaired_img = Image.fromarray(repaired)
        mask_base = np.maximum(structural_mask if structural_mask is not None else 0,
                               vis_mask if vis_mask is not None else 0)
        if blocks_m is not None and blocks_m.any():
            mask_base = np.maximum(mask_base, blocks_m)
        if mask_base.any():
            res = blend_masked(im, repaired_img, mask_base, feather=BLEND_FEATHER_STRUCT)
        else:
            res = im
        if glitch.any():
            res = blend_masked(res, repaired_img, glitch, feather=3)
        engine = "OpenCV (fallback)"

    # FIX5: cleanup bande PRIMA di GFPGAN (non sovrascrivere volti restaurati)
    if visual:
        rgb_out = np.array(res.convert("RGB"))
        bands = mask_row_bands(rgb_out, roi=roi, grid=mcu_grid)
        if 'already_inpainted' in locals():
            bands[already_inpainted] = 0
        if bands.any():
            def _do_bands(r, _b=bands):
                inp = (lama_inpaint_tiled(lama, r, _b, 768, 192)
                       if lama is not None else cv2.inpaint(r, _b, 3, cv2.INPAINT_TELEA))
                return np.array(blend_masked(Image.fromarray(r), Image.fromarray(inp),
                                             _b, feather=3).convert("RGB"))
            hc_b = ((mask_combined == 0) & (bands == 0)).astype(np.uint8)
            hc_b = cv2.erode(hc_b, np.ones((9, 9), np.uint8)).astype(bool)
            rgb_out = _guarded((rgb_out, _do_bands), "cleanup-bande", error_log, healthy=hc_b)
            if 'already_inpainted' in locals():
                already_inpainted |= (bands > 0)
            res = Image.fromarray(rgb_out)

    # Iterated boundary-match: before inpainting, an MCU next to a lost row can
    # only be checked against one side (2x threshold, no isolated hits), so
    # garbage there survived (IMG_3325 rows 85/186: grey and teal streaks).
    # Once LaMa filled the lost rows both sides exist: re-check the damaged
    # intervals on the reconstructed image, inpaint new hits, repeat until
    # nothing new is found. Never re-flags already inpainted pixels.
    if (visual and lama is not None and bad and params is not None
            and 'already_inpainted' in locals()):
        for it in range(BOUNDARY_ITERS):
            rgb_out = np.array(res.convert("RGB"))
            m_new, _n = mask_boundary_mismatch(Image.fromarray(rgb_out), bad, None, params)
            if m_new is None:
                break
            m_new[already_inpainted] = 0
            if int((m_new > 0).sum()) < REFINE_MIN_PX:
                break
            def _do_bm(r, _m=m_new):
                return np.array(blend_masked(Image.fromarray(r), Image.fromarray(lama_inpaint_tiled(lama, r, _m)),
                                             _m, feather=3).convert("RGB"))
            hc_m = cv2.erode(((mask_combined == 0) & (m_new == 0)).astype(np.uint8),
                             np.ones((9, 9), np.uint8)).astype(bool)
            nxt = _guarded((rgb_out, _do_bm), f"boundary-match {it + 1} ({int((m_new > 0).sum())} px)",
                           error_log, healthy=hc_m)
            if nxt is rgb_out:
                break
            already_inpainted |= m_new > 0
            mask_combined = np.maximum(mask_combined, m_new)
            res = Image.fromarray(nxt)

    # FIX9: adaptive refinement over ALREADY-inpainted regions only (pass 2/3
    # never revisit those pixels; residuals inside them were previously only
    # reachable by re-running the whole pipeline with a JPEG generation loss).
    if visual and lama is not None and 'already_inpainted' in locals() and already_inpainted.any():
        rgb_out = np.array(res.convert("RGB"))
        rgb_out = refine_residuals(lama, rgb_out, already_inpainted, error_log)
        res = Image.fromarray(rgb_out)

    # FIX5: GFPGAN con soglie più alte per evitare falsi positivi
    from photorepair_extras import restore_faces_selective
    face_info = []
    gfpgan = _get_gfpgan()
    if gfpgan is not None and mask_combined.any():
        rgb_out = np.array(res.convert("RGB"))
        rgb_out, face_info = restore_faces_selective(
            rgb_out, mask_combined, gfpgan,
            det_thr=FACE_DET_THR,         # alzata: evita split di volti parziali
            min_damage=FACE_MIN_DAMAGE,   # almeno N% del box deve essere danneggiato
            max_damage=FACE_MAX_DAMAGE,   # skip se troppo rovinato (pochi pixel affidabili)
            strength=FACE_STRENGTH,
            keep_real=FACE_KEEP_REAL,
            gfp_weight=FACE_GFP_WEIGHT,
            logger=error_log.append,
        )
        res = Image.fromarray(rgb_out)
        engine += " + GFPGAN(selettivo)"
        for f in face_info:
            error_log.append(f"volto {f.get('box')}: {f['azione']}")

    # Spots cleanup dopo GFPGAN (con budget totale, esclude facce)
    if visual:
        rgb_out = np.array(res.convert("RGB"))
        spots = mask_chroma_spots(rgb_out)
        if face_info:
            for f in face_info:
                fx1, fy1, fx2, fy2 = f.get("box", (0, 0, 0, 0))
                spots[max(0, fy1):min(h, fy2), max(0, fx1):min(w, fx2)] = 0
        if spots.any():
            def _do_spots(r, _s=spots): return cv2.inpaint(r, _s, 3, cv2.INPAINT_TELEA)
            rgb_out = _guarded((rgb_out, _do_spots), "cleanup-spots", error_log, healthy=healthy)
            error_log.append(f"cleanup finale: spots {int((spots>0).sum())} px")
        else:
            error_log.append("cleanup finale: spots 0 px (skip)")
        res = Image.fromarray(rgb_out)
    
    if alpha is not None: res.putalpha(alpha)
    
    return res, float(total_hole_ratio), engine, mask_combined, error_log

# --------------------------------------------------------------------------- Orchestration

def repair_structure(data: bytes, kind: str | None, im0: Image.Image | None, complete0: bool):
    if complete0: return "ok", data, im0, []
    if kind == "jpeg":
        readable = None
        for head, head_note in jpeg_heads(data):
            fixed, truncated = jpeg_tail(head)
            steps = [s for s in (head_note, "missing end of file (EOI)" if truncated else "") if s]
            im, complete = decode(fixed)
            if im is None: continue
            if complete:
                frac = estimate_recovered(im) if truncated else 1.0
                if frac < 0.99: return "partial", fixed, im, steps + [f"truncated file: recovered approximately {frac:.0%}"]
                return "repaired", fixed, im, steps
            readable = readable or (im, steps)
        if readable:
            im, steps = readable
            return "partial", im, im, steps + ["re-encoded readable portion"]
    elif kind == "png":
        rebuilt = rebuild_png(data)
        if rebuilt:
            blob, frac, intact = rebuilt
            im, _ = decode(blob)
            if im is not None:
                if frac >= 0.999 and intact: return "repaired", blob, im, ["rebuilt PNG chunks"]
                if frac >= 0.999: return "partial", blob, im, ["corrupted compressed data"]
                return "partial", blob, im, [f"recovered approximately {frac:.0%}"]
    elif im0 is not None:
        return "partial", im0, im0, [f"partially decoded: approximately {estimate_recovered(im0):.0%}"]
    im = carve_jpegs(data)
    if im is not None: return "partial", im, im, [f"recovered embedded JPEG ({im.width}x{im.height})"]
    return None

def process(path: Path, outdir: Path, opts: Options | None = None, report=None) -> Result:
    opts = opts or Options()
    rep = report or (lambda frac, msg: None)
    rep(0.03, "reading file")
    data = path.read_bytes()
    if not data: return Result("failed", "empty file")
    
    original = data
    details = [f"{path.name}: {len(data)} bytes"]
    notes: list[str] = []

    rep(0.05, "checking binary structure")
    structural_mask = None
    mcu_grid = 16
    rows_per_interval = 1
    params = None
    bad = []
    
    if opts.repair_binary:
        try:
            data, transport_notes = undo_transport_damage(data)
            notes.extend(transport_notes)
            kind = sniff(data)
            if kind == "jpeg":
                segs, problems = jpeg_layout(data)
                if segs:
                    sof = next((s.marker for s in segs if s.marker in SOF_MARKERS), None)
                    if sof in (0xC0, 0xC1):
                        params = baseline_params(data, segs)
                        if params:
                            mcu_grid = 8 * params.get("vmax", 2)
                            ri, mx = params.get("ri", 0), params.get("mx", 1)
                            rows_per_interval = max(1, ri // mx) if (ri and mx and ri % mx == 0) else 1
                            suspect = jpeg_damaged(data)
                            results = check_baseline(data, segs, params, lambda f, m: rep(0.05 + 0.15 * f, m), strict=bool(suspect))
                            if any(r[2] for r in results):
                                data, binary_recovered, bad = repair_baseline_v3(data, segs, params, results)
                                im_temp, _ = decode(data)
                                if im_temp:
                                    ri = params.get("ri", 0)
                                    mx = params["mx"]
                                    structural_mask = mask_from_lost(im_temp.width, im_temp.height, params, bad, ri, mx)
                                rs = params.get("resync_stats")
                                rs_note = ""
                                if rs and rs.get("attempted", 0) > 0:
                                    active_reasons = {k: v for k, v in rs["reasons"].items() if v > 0}
                                    rs_note = f", resync: {rs['success']}/{rs['attempted']} ok (cut {rs['cut']}, {active_reasons})"
                                if rs and rs.get("realigned"):
                                    rs_note += f", end-anchored realign: {rs['realigned']} intervals"
                                notes.append(f"repaired binary: {binary_recovered:.0%} recovered, {len(bad)} damaged intervals corrected{rs_note}")
        except Exception as e:
            details.append(f"binary check failed: {e}")

    def done(status: str, note: str, out: Path | None = None) -> Result:
        return Result(status, note, out, details)

    real = sniff(data)
    if real == "heif": return done("skipped", "HEIC/HEIF/AVIF format")
    declared = EXT_TO_KIND.get(path.suffix.lower())
    kind = real or declared
    out = outdir / f"{path.stem}_repaired{KIND_TO_EXT.get(kind, path.suffix)}"

    rep(0.2, "analyzing file structure")
    im0, complete0 = decode(data)
    rep(0.25, "checking image integrity")
    fixed = repair_structure(data, kind, im0, complete0)
    if fixed is None: return done("failed", "no recoverable image data")
    status, payload, image, step_notes = fixed
    notes.extend(step_notes)

    if status == "ok" and data != original:
        status = "repaired"
        payload = data
        notes.append("repaired binary structure")

    structural_any = structural_mask is not None and structural_mask.any()
    evidence = structural_any or data != original or status != "ok" or opts.force_repair

    # Fix8: a corrupted DC coefficient after a restart marker shifts the whole
    # resynced segment by a constant. Shifted-real segments are corrected;
    # garbage segments are masked so LaMa re-synthesizes them. Runs BEFORE mask
    # computation so detection and LaMa see consistent tones.
    if bad and params is not None and structural_any and image is not None:
        try:
            image, dc_log, extra_m = fix_head_dc_drift(image, bad, structural_mask, params, rows_per_interval)
            notes.extend(dc_log)
            if extra_m is not None:
                structural_mask = np.maximum(structural_mask, extra_m)
        except Exception as e:
            details.append(f"head DC correction failed: {e}")
        try:
            ext_m, n_ext = mask_boundary_mismatch(image, bad, structural_mask, params, rows_per_interval)
            if ext_m is not None:
                structural_mask = np.maximum(structural_mask, ext_m)
                details.append(f"boundary-match: {n_ext} MCU garbage accettati dal decoder mascherati")
        except Exception as e:
            details.append(f"boundary-match failed: {e}")

    if opts.reconstruct and cv2 is not None and image is not None:
        rec = reconstruct_pixels(image, structural_mask, lambda frac, msg: rep(0.3 + 0.6 * frac, msg), 
                                 force=opts.force_repair, visual=True, ref_path=opts.reference_path,
                                 mcu_grid=mcu_grid, rows_per_interval=rows_per_interval, evidence=bool(evidence),
                                 bad=bad, params=params)
        if rec is not None:
            res, share, engine, mask_combined, error_log = rec
            details.extend(error_log)

            # Debug: save damage mask and 50% red overlay for visual validation (when PHOTOREPAIR_DEBUG=1)
            if DEBUG:
                try:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out.with_name(out.stem + "_mask.png")), mask_combined)
                    ov = np.array(image.convert("RGB")).copy()
                    ov[mask_combined > 0] = (ov[mask_combined > 0] * 0.5 + np.array([255, 0, 0]) * 0.5).astype(np.uint8)
                    cv2.imwrite(str(out.with_name(out.stem + "_overlay.jpg")), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
                except Exception as e:
                    details.append(f"overlay save failed: {e}")
            
            for key in ("exif", "icc_profile"):
                if image.info.get(key): res.info[key] = image.info[key]
            
            notes.append(f"reconstructed approximately {share:.0%} of image (engine: {engine})")
            details.append(f"reconstruction: {share:.1%}, engine: {engine}, GPU: {DEVICE}")
            rep(0.95, "saving output")
            return done("reconstructed", "; ".join(notes), write_output(out, res, high_quality=True))

    if status == "ok":
        if not opts.repair_binary and not opts.reconstruct: return done("ok", "intact structure")
        hint = ""
        if not opts.reconstruct: hint = " (reconstruction disabled)"
        elif cv2 is None: hint = " (OpenCV not installed)"
        elif opts.force_repair: hint = " (force scan active, but image clean)"
        return done("ok", ("; ".join(notes) if notes else "no defects detected") + hint)
    
    rep(0.95, "saving output")
    return done(status, "; ".join(notes), write_output(out, payload))

def run_batch(files, opts: Options, emit, cancel: threading.Event | None = None):
    counts: dict[str, int] = {}
    n = len(files)
    for i, (key, path, outdir) in enumerate(files):
        if cancel is not None and cancel.is_set(): return counts, True
        def report(frac, msg, i=i, name=path.name):
            emit(("progress", (i + frac) / n, f"{i + 1}/{n} · {name} — {msg}"))
        report(0.0, "starting")
        try: res = process(path, outdir, opts, report)
        except Exception as e:
            res = Result("failed", f"unexpected error: {type(e).__name__}: {e}", None, traceback.format_exc().splitlines()[-8:])
        counts[res.status] = counts.get(res.status, 0) + 1
        emit(("file", key, res))
        emit(("progress", (i + 1) / n, f"{i + 1}/{n} completed"))
    
    _free_vram()
    return counts, False

def repaired_dir(chosen: str) -> Path:
    """Sottocartella 'repaired' dentro la cartella scelta (senza duplicarla)."""
    base = Path(chosen).expanduser()
    return base if base.name.lower() == "repaired" else base / "repaired"

def write_report(outdir: Path, items) -> Path | None:
    try:
        lines = [f"PhotoRepair - Technical Report - {datetime.now():%Y-%m-%d %H:%M}", ""]
        for path, res in items:
            lines += [str(path), f"  Result: {res.status} - {res.note}"] + [f"  {d}" for d in res.details] + [""]
        outdir.mkdir(parents=True, exist_ok=True)
        target = outdir / "repair_report.txt"
        target.write_text("\n".join(lines), encoding="utf-8")
        return target
    except Exception: return None

def iter_files(target: Path, recursive: bool, skip: Path):
    if target.is_file():
        yield target, Path()
        return
    for p in sorted(target.glob("**/*" if recursive else "*")):
        if p.is_file() and p.suffix.lower() in EXT_TO_KIND and skip not in p.resolve().parents:
            yield p, p.parent.relative_to(target)

# --------------------------------------------------------------------------- CLI & GUI

def run_gui() -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError: sys.exit("Tkinter is not installed.")

    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception: pass

    filetypes = [("Image files", " ".join(f"*{e} *{e.upper()}" for e in EXT_TO_KIND)), ("All files", "*.*")]

    class App:
        def __init__(self, root):
            self.root = root
            root.title("PhotoRepair (LaMa + GFPGAN)")
            root.geometry("860x700")
            root.minsize(700, 620)
            self.items: dict[str, Path] = {}
            self.counter = 0
            self.running = False
            self.written = 0
            self.reports: list = []
            self.results: dict = {}
            self.cancel = threading.Event()
            self.q: queue.Queue = queue.Queue()
            self.dest = tk.StringVar()
            self.binary = tk.BooleanVar(value=True)
            self.recon = tk.BooleanVar(value=cv2 is not None)
            self.force = tk.BooleanVar(value=False)
            self.status = tk.StringVar(value=f"Ready. AI Engine: {DEVICE.upper()}. Add photos to begin.")
            self._build()
            self.dest.trace_add("write", lambda *_: self._update_buttons())
            self._update_buttons()

        def _build(self):
            main = ttk.Frame(self.root, padding=12)
            main.pack(fill="both", expand=True)
            box1 = ttk.LabelFrame(main, text=" 1. Photos to repair ", padding=8)
            box1.pack(fill="both", expand=True)
            bar = ttk.Frame(box1)
            bar.pack(fill="x", pady=(0, 6))
            self.edit_buttons = [
                ttk.Button(bar, text="Add photos…", command=self.add_files),
                ttk.Button(bar, text="Add folder…", command=self.add_folder),
                ttk.Button(bar, text="Remove selected", command=self.remove_selected),
                ttk.Button(bar, text="Clear list", command=self.clear),
            ]
            for b in self.edit_buttons: b.pack(side="left", padx=(0, 6))

            table = ttk.Frame(box1)
            table.pack(fill="both", expand=True)
            self.tree = ttk.Treeview(table, columns=("file", "status"), show="headings", selectmode="extended", height=9)
            self.tree.heading("file", text="Photo")
            self.tree.heading("status", text="Status")
            self.tree.column("file", width=430, anchor="w")
            self.tree.column("status", width=330, anchor="w")
            scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
            self.tree.configure(yscrollcommand=scroll.set)
            self.tree.pack(side="left", fill="both", expand=True)
            scroll.pack(side="left", fill="y")
            self.tree.bind("<Delete>", lambda _e: self.remove_selected())
            self.tree.bind("<Double-1>", self.show_details)

            box2 = ttk.LabelFrame(main, text=" 2. Destination folder for repaired photos ", padding=8)
            box2.pack(fill="x", pady=(10, 0))
            self.dest_entry = ttk.Entry(box2, textvariable=self.dest)
            self.dest_entry.pack(side="left", fill="x", expand=True)
            browse = ttk.Button(box2, text="Browse…", command=self.choose_dest)
            browse.pack(side="left", padx=(6, 0))
            self.edit_buttons.append(browse)

            self.chk_bin = ttk.Checkbutton(main, variable=self.binary, text="Check and repair binary file structure")
            self.chk_bin.pack(anchor="w", pady=(10, 0))
            self.chk = ttk.Checkbutton(main, variable=self.recon, text="Reconstruct missing stripes and damaged areas (AI inpainting)")
            self.chk.pack(anchor="w", pady=(2, 0))
            self.chk_force = ttk.Checkbutton(main, variable=self.force, text="Force deep visual scan (inspect all pixels)")
            self.chk_force.pack(anchor="w", pady=(2, 0))
            if cv2 is None:
                self.chk.state(["disabled"])
                self.chk_force.state(["disabled"])

            box3 = ttk.Frame(main)
            box3.pack(fill="x", pady=(12, 0))
            self.pbar = ttk.Progressbar(box3, maximum=1000, mode="determinate")
            self.pbar.pack(fill="x")
            ttk.Label(box3, textvariable=self.status, wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

            row = ttk.Frame(main)
            row.pack(fill="x", pady=(10, 0))
            self.btn_start = ttk.Button(row, text="Repair Photos", command=self.start)
            self.btn_start.pack(side="left")
            self.btn_cancel = ttk.Button(row, text="Cancel", command=self.cancel_run)
            self.btn_cancel.pack(side="left", padx=6)
            self.btn_open = ttk.Button(row, text="Open folder", command=self.open_dest)
            self.btn_open.pack(side="right")

        def _update_buttons(self):
            idle = not self.running
            for b in self.edit_buttons: b.config(state="normal" if idle else "disabled")
            self.dest_entry.config(state="normal" if idle else "disabled")
            self.chk_bin.state(["!disabled"] if idle else ["disabled"])
            if cv2 is not None: 
                self.chk.state(["!disabled"] if idle else ["disabled"])
                self.chk_force.state(["!disabled"] if idle else ["disabled"])
            self.btn_start.config(state="normal" if idle and self.items else "disabled")
            self.btn_cancel.config(state="disabled" if idle else "normal")
            d = self.dest.get().strip()
            self.btn_open.config(state="normal" if idle and d and Path(d).is_dir() else "disabled")

        def _add(self, paths):
            known = set(self.items.values())
            for p in paths:
                p = Path(p)
                if p in known: continue
                known.add(p)
                iid = f"f{self.counter}"
                self.counter += 1
                self.items[iid] = p
                self.tree.insert("", "end", iid=iid, values=(str(p), "Queued"))
            if self.items and not self.dest.get().strip():
                self.dest.set(str(next(iter(self.items.values())).parent / "repaired"))
            self._update_buttons()

        def add_files(self):
            paths = filedialog.askopenfilenames(title="Select photos", filetypes=filetypes)
            self._add(self.root.tk.splitlist(paths))

        def add_folder(self):
            d = filedialog.askdirectory(title="Select a folder")
            if not d: return
            found = [p for p in sorted(Path(d).iterdir()) if p.is_file() and p.suffix.lower() in EXT_TO_KIND]
            if not found:
                messagebox.showinfo("PhotoRepair", "No supported images found in this folder.")
                return
            self._add(found)

        def remove_selected(self):
            if self.running: return
            for iid in self.tree.selection():
                self.items.pop(iid, None)
                self.tree.delete(iid)
            self._update_buttons()

        def clear(self):
            if self.running: return
            self.tree.delete(*self.tree.get_children())
            self.items.clear()
            self._update_buttons()

        def choose_dest(self):
            d = filedialog.askdirectory(title="Select destination directory")
            if d: self.dest.set(d)

        def start(self):
            if self.running or not self.items: return
            dest = self.dest.get().strip()
            if not dest:
                messagebox.showinfo("PhotoRepair", "Please choose a destination folder.")
                return
            outdir = self.outdir = repaired_dir(dest)
            try: outdir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                messagebox.showerror("PhotoRepair", f"Folder error:\n{e}")
                return
            files = [(iid, p, outdir) for iid, p in self.items.items()]
            for iid, _p, _o in files: self.tree.set(iid, "status", "Queued")
            self.cancel.clear()
            self.written = 0
            self.reports = []
            self.results = {}
            self.running = True
            self.pbar["value"] = 0
            self.status.set("Starting…")
            self._update_buttons()
            opts = Options(repair_binary=bool(self.binary.get()), reconstruct=bool(self.recon.get()) and cv2 is not None, force_repair=bool(self.force.get()))
            threading.Thread(target=self._work, args=(files, opts), daemon=True).start()
            self.root.after(100, self._poll)

        def show_details(self, event):
            iid = self.tree.identify_row(event.y)
            res = self.results.get(iid)
            if res is None: return
            body = f"{self.items.get(iid, '')}\n\n{LABEL.get(res.status, res.status)}\n{res.note}"
            if res.details: body += "\n\nDetails:\n" + "\n".join(res.details[-14:])
            messagebox.showinfo("Details", body)

        def cancel_run(self):
            self.cancel.set()
            self.status.set("Cancelling…")

        def _work(self, files, opts):
            try: counts, cancelled = run_batch(files, opts, self.q.put, self.cancel)
            except Exception as e:
                self.q.put(("error", str(e)))
                return
            self.q.put(("done", counts, cancelled))

        def _poll(self):
            finished = False
            try:
                while True:
                    ev = self.q.get_nowait()
                    tag = ev[0]
                    if tag == "progress":
                        self.pbar["value"] = ev[1] * 1000
                        if not self.cancel.is_set(): self.status.set(ev[2])
                    elif tag == "file":
                        _tag, iid, res = ev
                        self.reports.append((self.items.get(iid), res))
                        if res.out: self.written += 1
                        self.results[iid] = res
                        if self.tree.exists(iid):
                            status_label = LABEL.get(res.status, res.status)
                            txt = status_label + (f" — {res.note}" if res.note else "")
                            self.tree.set(iid, "status", txt if len(txt) <= 170 else txt[:167] + "… (double-click)")
                    elif tag == "done":
                        self._finish(ev[1], ev[2])
                        finished = True
                    elif tag == "error":
                        self._finish({}, False, error=ev[1])
                        finished = True
            except queue.Empty: pass
            if not finished: self.root.after(100, self._poll)

        def _finish(self, counts, cancelled, error=None):
            self.running = False
            self._update_buttons()
            if error:
                self.status.set("Error: " + error)
                messagebox.showerror("PhotoRepair", "Error:\n" + error)
                return
            summary = ", ".join(f"{n} {PLURAL.get(s, s)}" for s, n in counts.items()) or "no files"
            if not cancelled: self.pbar["value"] = 1000
            self.status.set(("Cancelled. " if cancelled else "Completed: ") + summary + ".")
            lines = [("Cancelled: " if cancelled else "Completed: ") + summary + "."]
            if self.written: lines.append(f"Saved {self.written} file(s) to:\n{self.outdir}")
            else: lines.append("No files saved.")
            if counts.get("reconstructed"):
                lines.append("Reconstructed photos are approximated: please review them.")
            report_file = write_report(self.outdir, [(p, r) for p, r in self.reports if p is not None])
            if report_file: lines.append(f"Technical report:\n{report_file}")
            messagebox.showinfo("PhotoRepair", "\n\n".join(lines))

        def open_dest(self):
            d = self.dest.get().strip()
            if not d or not Path(d).is_dir(): return
            if repaired_dir(d).is_dir(): d = str(repaired_dir(d))
            try:
                if sys.platform.startswith("win"): os.startfile(d)
                elif sys.platform == "darwin": subprocess.Popen(["open", d])
                else: subprocess.Popen(["xdg-open", d])
            except Exception as e: messagebox.showerror("PhotoRepair", f"Error:\n{e}")

        def on_close(self):
            if self.running and not messagebox.askyesno("PhotoRepair", "Repair in progress. Exit anyway?"): return
            self.cancel.set()
            self.root.destroy()

    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()

def main() -> None:
    try: sys.stdout.reconfigure(errors="replace")
    except Exception: pass
    ap = argparse.ArgumentParser(description="PhotoRepair - Advanced photo recovery and inpainting tool.")
    ap.add_argument("path", type=Path, nargs="?", help="image file or folder to process")
    ap.add_argument("-o", "--output", type=Path, default=Path("repaired"), help="destination output directory")
    ap.add_argument("-r", "--recursive", action="store_true", help="scan subfolders recursively")
    ap.add_argument("--no-reconstruct", "--senza-ricostruzione", dest="no_reconstruct", action="store_true", help="skip AI pixel reconstruction")
    ap.add_argument("--no-binary", "--senza-binario", dest="no_binary", action="store_true", help="skip binary structure repair")
    ap.add_argument("--force", "--forza", action="store_true", help="force deep visual scan even on intact headers")
    ap.add_argument("--reference", "--riferimento", type=Path, help="path to healthy reference copy")
    ap.add_argument("--gui", action="store_true", help="launch graphical user interface")
    args = ap.parse_args()

    if args.gui or args.path is None:
        run_gui()
        return
    if not args.path.exists():
        sys.exit(f"Path not found: {args.path}")

    opts = Options(
        repair_binary=not args.no_binary,
        reconstruct=not args.no_reconstruct,
        force_repair=args.force,
        reference_path=args.reference
    )
    files = [(f, f, args.output / rel) for f, rel in iter_files(args.path, args.recursive, args.output.resolve())]
    items = []

    def emit(ev):
        if ev[0] == "file":
            _tag, f, res = ev
            items.append((f, res))
            dest = f" -> {res.out}" if res.out else ""
            status_text = LABEL.get(res.status, res.status).upper()
            print(f"[{status_text}] {f.name}: {res.note}{dest}")

    counts, _cancelled = run_batch(files, opts, emit)
    summary = ", ".join(f"{n} {PLURAL.get(s, s)}" for s, n in counts.items())
    print(f"\nDone: {summary or 'no files processed'}.")
    if any(res.status != "ok" for _f, res in items):
        report_path = write_report(args.output, items)
        if report_path: print(f"Technical report: {report_path}")

if __name__ == "__main__":
    main()
