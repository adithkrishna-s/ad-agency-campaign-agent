"""Creative inspection with a vision model.

Images are sent as-is (downscaled). Videos are sampled at 1 frame per second
with OpenCV and sent as time-stamped frames, so the model can cite moments
like 00:03-00:04. Each media file is described once and cached on disk; every
case that uses the creative reuses the description (cheap: Haiku tier).
"""
from __future__ import annotations

import base64
import json
import os
import threading
from pathlib import Path

import cv2

from . import llm
from .config import ROUTES

CACHE_LOCK = threading.Lock()
FILE_LOCKS: dict[str, threading.Lock] = {}

PROMPT_IMAGE = """You are auditing an ad creative for a media buyer. Describe what a viewer actually sees.
Return only JSON with keys:
"summary" (1-2 sentences), "people" (list), "objects_and_product" (list, include product details such as colour, model, packaging),
"background_setting", "text_in_image" (exact visible text, list), "offer_or_price" (string or null),
"cta_visible" (string or null), "brand_visibility" (string), "notable_details" (list of specific details that could change a funding or testing decision)."""

PROMPT_VIDEO = """You are auditing a video ad for a media buyer. The frames below are sampled once per second; each is labelled with its timestamp from the start of the original video (mm:ss).
Return only JSON with keys:
"summary" (1-2 sentences), "duration_s" (number),
"timeline" (list of {"start":"mm:ss","end":"mm:ss","scene":"what is shown","on_screen_text":"exact text or null"}),
"opening_scene" (what the first 3 seconds show), "product_first_shown" ("mm:ss" or null),
"demo_or_key_action" ({"at":"mm:ss","what":"..."} or null), "cta_or_end_card" ({"at":"mm:ss","text":"..."} or null),
"people" (list), "notable_details" (list of specific, time-stamped details that could change a funding or testing decision)."""


def _b64_jpeg(img, max_w: int) -> str:
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.standard_b64encode(buf.tobytes()).decode()


def _video_frames(path: Path, max_frames: int = 30) -> tuple[list[tuple[str, str]], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if n else 0
    step = max(1.0, dur / max_frames) if dur else 1.0
    frames, t = [], 0.0
    while t < max(dur, 0.1):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            break
        frames.append((f"{int(t)//60:02d}:{int(t)%60:02d}", _b64_jpeg(img, 480)))
        t += step
    cap.release()
    return frames, round(dur, 2)


def _parse_json(text: str) -> dict:
    s, e = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[s:e + 1])
    except Exception:
        return {"raw": text.strip()}


class MediaInspector:
    def __init__(self, data_root: Path, cache_path: Path):
        self.data_root = Path(data_root)
        self.cache_path = Path(cache_path)
        self.cache = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}

    def _save(self):
        if os.environ.get("OFFLINE") == "1":
            return
        with CACHE_LOCK:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False), encoding="utf-8")

    def usage_by_model(self) -> dict:
        out: dict = {}
        for d in self.cache.values():
            u = d.get("_usage")
            if not u:
                continue
            m = out.setdefault(d.get("_model", "?"), {"calls": 0})
            m["calls"] += 1
            for k, v in u.items():
                m[k] = m.get(k, 0) + v
        return out

    def describe(self, rel_path: str, ad_copy: str | None = None) -> dict:
        if rel_path in self.cache:
            return self.cache[rel_path]
        with CACHE_LOCK:
            lock = FILE_LOCKS.setdefault(rel_path, threading.Lock())
        with lock:
            if rel_path in self.cache:
                return self.cache[rel_path]
            path = self.data_root / rel_path
            if not path.exists():
                return {"error": f"media file not found: {rel_path}"}
            content = []
            if path.suffix.lower() == ".mp4":
                frames, dur = _video_frames(path)
                for ts, b64 in frames:
                    content.append({"type": "text", "text": f"[{ts}]"})
                    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
                content.append({"type": "text", "text": f"Video duration: {dur}s.\n" + PROMPT_VIDEO})
            else:
                img = cv2.imread(str(path))
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                            "data": _b64_jpeg(img, 1024)}})
                content.append({"type": "text", "text": PROMPT_IMAGE})
            model = ROUTES["media"][0]
            resp = llm.call(model, "media", system="You describe ad creatives precisely and never invent details.",
                            messages=[{"role": "user", "content": content}], max_tokens=4000)
            text = "".join(b.text for b in resp.content if b.type == "text")
            desc = _parse_json(text)
            desc["_model"] = model
            u = resp.usage
            desc["_usage"] = {"input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0,
                              "cache_read_input_tokens": u.cache_read_input_tokens or 0,
                              "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
            desc["_file"] = rel_path
            self.cache[rel_path] = desc
            self._save()
            return desc
