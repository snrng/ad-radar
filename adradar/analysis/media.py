"""Creative format routing and media preparation.

Workflow step: Creative Format -> (Static image | Video -> frames + audio | Carousel)
-> Multimodal AI Agent.

* Static image: the image itself.
* Video: timestamped screenshots captured by the collector
  (``<ad_id>_0.0s.png``, ``<ad_id>_0.5s.png`` ...), or, if an mp4 is available,
  keyframes extracted with ffmpeg on the same schedule (0, 0.5, 1, 1.5, 2, 3 s
  for the hook, then 3 frames spread over the rest), plus an audio transcript. Claude does not take
  audio input, so audio is transcribed first: a sidecar transcript file
  (``<video>.txt`` / ``.srt`` / ``.vtt``), the ``transcript`` column, or a
  local Whisper model if ``faster-whisper`` is installed. If none exists the
  audio is reported as not analysed.
* Carousel: every card image, in order.

If no media file is available for an ad, the ad falls back to the text path
(copy + human observation notes). The fallback is recorded per ad.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from adradar.textio import read_text
from adradar.schemas import AdRecord

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
MAX_SIDE = 1024           # downscale before sending to the model
HOOK_FRAMES_S = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
MAX_EXTRA_FRAMES = 3
FRAME_NAME_RE = re.compile(r"_(\d+(?:\.\d+)?)s\.(png|jpe?g|webp)$", re.I)
EVIDENCE_SIDE = 240
MAX_CAROUSEL_CARDS = 10


@dataclass
class Frame:
    label: str            # e.g. "frame at 1.0s", "carousel card 2", "image"
    jpeg: bytes
    t: Optional[float] = None
    _dhash: Optional[int] = None

    def b64(self) -> str:
        return base64.standard_b64encode(self.jpeg).decode()

    def content(self):
        """The picture without uniform padding (letterbox bars or the grey box
        around a vertical video), and with the centre play-button area masked.
        Hashing the raw screenshot compared mostly padding, so different
        videos looked identical."""
        from PIL import Image, ImageDraw
        im = Image.open(io.BytesIO(self.jpeg)).convert("RGB")
        g0 = im.convert("L")
        w0, h0 = g0.size
        px = list(g0.getdata())

        def busy(vals):  # a column / row that is not flat padding
            m = sum(vals) / len(vals)
            return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 > 6

        cols = [busy(px[x::w0]) for x in range(w0)]
        rows = [busy(px[y * w0:(y + 1) * w0]) for y in range(h0)]

        def span(flags):  # longest run of busy lines
            best, cur, start = (0, len(flags)), 0, 0
            blen = 0
            for k, f in enumerate(flags + [False]):
                if f:
                    if cur == 0:
                        start = k
                    cur += 1
                else:
                    if cur > blen:
                        blen, best = cur, (start, start + cur)
                    cur = 0
            return best if blen else (0, len(flags))

        x0, x1 = span(cols)
        y0, y1 = span(rows)
        if (x1 - x0) * (y1 - y0) >= 0.05 * w0 * h0:
            from PIL import ImageStat
            cropped = im.crop((x0, y0, x1, y1))
            if ImageStat.Stat(cropped.convert("L")).stddev[0] >= 12.0:  # never crop down to a flat patch
                im = cropped
        g = im.convert("L")
        w, h = g.size
        r = int(min(w, h) * 0.16)  # paused-video play icon sits in the middle of every frame
        ImageDraw.Draw(g).ellipse([w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r], fill=int(sum(g.getdata()) / max(w * h, 1)))
        return g

    @property
    def informative(self) -> bool:
        """False for near-uniform frames (black loading screens, blank
        posters): they look alike for every ad and must not drive dedupe."""
        if getattr(self, "_informative", None) is None:
            from PIL import Image, ImageStat
            im = self.content().resize((32, 32))
            self._informative = ImageStat.Stat(im).stddev[0] >= 12.0
        return self._informative

    @property
    def dhash(self) -> int:
        """64-bit difference hash, used to spot the same video re-used across ads."""
        if self._dhash is None:
            from PIL import Image
            im = self.content().resize((9, 8))
            px = list(im.getdata())
            bits = 0
            for r in range(8):
                for c in range(8):
                    bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
            self._dhash = bits
        return self._dhash

    def thumbnail_b64(self, side: int = EVIDENCE_SIDE) -> str:
        from PIL import Image
        im = Image.open(io.BytesIO(self.jpeg)).convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return base64.standard_b64encode(buf.getvalue()).decode()


@dataclass
class MediaBundle:
    ad_id: str
    route: str                         # static_image | video | carousel | text_only
    frames: list[Frame] = field(default_factory=list)
    audio_transcript: Optional[str] = None
    audio_source: Optional[str] = None  # sidecar | column | whisper | none
    duration_s: Optional[float] = None
    notes: list[str] = field(default_factory=list)  # what could not be processed

    @property
    def has_visuals(self) -> bool:
        return bool(self.frames)

    @property
    def covers_hook(self) -> bool:
        """True if frames from the first 3 seconds (or the static image) were seen."""
        if self.route in ("static_image", "carousel"):
            return bool(self.frames)
        return any(f.label.startswith("frame at") and float(re.findall(r"[\d.]+", f.label)[0]) <= 3.0 for f in self.frames)

    def evidence_frames(self, n: int = 4) -> list[Frame]:
        """A few frames for the report: hook start, 1 s, 3 s and the last frame."""
        if len(self.frames) <= n:
            return list(self.frames)
        if self.route != "video":
            return self.frames[:n]
        want = [0.0, 1.0, 3.0]
        picked = []
        for w in want:
            f = min(self.frames, key=lambda fr: abs((fr.t or 0) - w))
            if f not in picked:
                picked.append(f)
        if self.frames[-1] not in picked:
            picked.append(self.frames[-1])
        return picked[:n]

    def inputs(self) -> list[str]:
        out = []
        if self.route == "static_image" and self.frames:
            out.append("image")
        if self.route == "carousel" and self.frames:
            out.append(f"carousel_cards({len(self.frames)})")
        if self.route == "video" and self.frames:
            out.append(f"video_frames({len(self.frames)})")
        if self.audio_transcript:
            out.append(f"audio_transcript[{self.audio_source}]")
        return out


def ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _to_jpeg(data: bytes) -> bytes:
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im = im.convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def resolve_media(ad: AdRecord, media_dir: Optional[Path]) -> list[Path]:
    paths = []
    for ref in ad.media_refs:
        p = Path(ref)
        if not p.is_absolute() and media_dir:
            p = Path(media_dir) / ref
        if p.exists() and p.is_file():
            paths.append(p)
    return paths


def timestamped_frames(files: list[Path]) -> list[tuple[float, Path]]:
    out = []
    for f in files:
        m = FRAME_NAME_RE.search(f.name)
        if m:
            out.append((float(m.group(1)), f))
    return sorted(out)


def detect_route(ad: AdRecord, files: list[Path]) -> str:
    vids = [f for f in files if f.suffix.lower() in VIDEO_EXT]
    imgs = [f for f in files if f.suffix.lower() in IMAGE_EXT]
    fmt = (ad.ad_format or "").lower()
    if vids or (len(timestamped_frames(imgs)) >= 2):
        return "video"
    if len(imgs) > 1 or ("carousel" in fmt and imgs):
        return "carousel"
    if imgs:
        return "static_image"
    return "text_only"


def probe_duration(path: Path) -> Optional[float]:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return float(json.loads(out)["format"]["duration"])
    except Exception:  # noqa: BLE001
        return None


def frame_timestamps(duration: Optional[float]) -> list[float]:
    if not duration:
        return list(HOOK_FRAMES_S)
    ts = [t for t in HOOK_FRAMES_S if t < duration]
    if duration > 4:
        step = (duration - 3.0) / (MAX_EXTRA_FRAMES + 1)
        ts += [round(3.0 + step * (i + 1), 1) for i in range(MAX_EXTRA_FRAMES)]
    return ts


def extract_frames(path: Path, duration: Optional[float]) -> list[Frame]:
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for t in frame_timestamps(duration):
            out = Path(tmp) / f"f_{t:.1f}.jpg"
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(path), "-frames:v", "1",
                                "-vf", f"scale='min({MAX_SIDE},iw)':-2", "-q:v", "4", "-y", str(out)],
                               capture_output=True, timeout=60)
            if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
                frames.append(Frame(label=f"frame at {t:.1f}s", jpeg=out.read_bytes(), t=t))
    return frames


def has_audio(path: Path) -> bool:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=30).stdout
        return bool(out.strip())
    except Exception:  # noqa: BLE001
        return False


def _read_sidecar(path: Path) -> Optional[str]:
    for ext in (".txt", ".srt", ".vtt"):
        p = path.with_suffix(ext)
        if p.exists():
            txt = read_text(p)
            if ext != ".txt":  # strip cue numbers / timestamps
                txt = "\n".join(l for l in txt.splitlines()
                                if l.strip() and not l.strip().isdigit() and "-->" not in l and l.strip() != "WEBVTT")
            return txt.strip() or None
    return None


def transcribe_audio(path: Path) -> Optional[str]:
    """Local Whisper transcription if faster-whisper is installed (optional)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(path))
    text = " ".join(s.text.strip() for s in segments).strip()
    return text or None


def prepare_media(ad: AdRecord, media_dir: Optional[Path], transcribe: bool = True) -> MediaBundle:
    files = resolve_media(ad, media_dir)
    route = detect_route(ad, files)
    b = MediaBundle(ad_id=ad.ad_id, route=route)
    if ad.media_refs and not files:
        b.notes.append(f"media file(s) not found: {', '.join(ad.media_refs[:3])}")
    if route == "static_image":
        b.frames = [Frame("image", _to_jpeg(files[0].read_bytes()))]
    elif route == "carousel":
        imgs = [f for f in files if f.suffix.lower() in IMAGE_EXT][:MAX_CAROUSEL_CARDS]
        b.frames = [Frame(f"carousel card {i}", _to_jpeg(f.read_bytes())) for i, f in enumerate(imgs, 1)]
    elif route == "video" and not any(f.suffix.lower() in VIDEO_EXT for f in files):
        # screenshots captured by the collector at known timestamps
        b.frames = [Frame(f"frame at {t:.1f}s", _to_jpeg(f.read_bytes()), t=t) for t, f in timestamped_frames(files)]
        b.duration_s = ad.video_duration_s
        if ad.transcript:
            b.audio_transcript, b.audio_source = ad.transcript, "column"
        else:
            b.audio_source = "not_captured"  # screenshots only: expected, reported once in limitations
    elif route == "video":
        vid = next(f for f in files if f.suffix.lower() in VIDEO_EXT)
        if not ffmpeg_available():
            b.notes.append("ffmpeg not installed: video frames not extracted")
        else:
            b.duration_s = probe_duration(vid)
            b.frames = extract_frames(vid, b.duration_s)
            if not b.frames:
                b.notes.append("no frames could be extracted from the video")
        # audio: sidecar > column > whisper
        side = _read_sidecar(vid)
        if side:
            b.audio_transcript, b.audio_source = side, "sidecar"
        elif ad.transcript:
            b.audio_transcript, b.audio_source = ad.transcript, "column"
        elif transcribe and ffmpeg_available() and has_audio(vid):
            t = transcribe_audio(vid)
            if t:
                b.audio_transcript, b.audio_source = t, "whisper"
            else:
                b.notes.append("audio present but not transcribed (install faster-whisper or add a transcript file)")
        if b.audio_transcript is None:
            b.audio_source = "none"
    return b


def content_blocks(bundle: MediaBundle) -> list[dict]:
    """Anthropic message content blocks: a caption before each image."""
    blocks: list[dict] = []
    for f in bundle.frames:
        blocks.append({"type": "text", "text": f"[{f.label}]"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": f.b64()}})
    return blocks
