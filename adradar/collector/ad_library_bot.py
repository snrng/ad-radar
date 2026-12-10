"""Optional Ad Library screenshot collector (Playwright).

Opens the public Meta Ad Library for one advertiser and country, scrolls the
results, and for each ad card saves:

* metadata it can read on the card (Library ID, start date, copy, CTA, format)
* screenshots: for a video, the video element at 0, 0.5, 1, 1.5, 2, 3 s plus a
  few later frames, named ``<library_id>_<t>s.png`` (the pipeline routes
  these as video); for an image ad, ``<library_id>_image.png``; for a
  carousel, ``<library_id>_card<k>.png``.

No video files are downloaded. Output is an AdRadar-ready CSV plus a
``frames/`` folder, inside ``data/raw/<run_id>/``.

Run on your own machine (facebook.com is not reachable from the cloud sandbox):

  pip install playwright && playwright install chromium
  python -m adradar.collector.ad_library_bot \
      --advertiser "Royal Match" "Toon Blast" "Match Factory!" --country DE \
      --start 2026-11-01 --end 2026-11-30 --max 15 --headed

All advertisers go into one dataset, ``data/raw/<YYYYMM>_<country>/`` by default
(``ads.csv`` + ``frames/``). Use ``--page-id`` (one per advertiser, ``-`` to
skip) when you know the page ids. The run is resumable: re-run the same
command and finished ads are skipped; ads already saved count toward
``--max``.

Meta's terms restrict automated collection. Keep volume low (the defaults
are 15 ads and several seconds between actions), run it rarely, and say so
in the report's limitations.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import yaml

from adradar.textio import CSV_WRITE_ENCODING, ensure_utf8_csv, text_buffer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "collector.yaml"
CSV_FIELDS = ["ad_id", "advertiser", "brand", "platform", "ad_url", "launch_date", "end_date", "status", "observation_date",
              "market", "ad_format", "media_type", "video_duration_s", "ad_text", "headline", "cta", "landing_page_url",
              "media_refs", "visual_notes", "source", "collected_at", "is_synthetic", "card_text"]

# Marks every ad card on the page with data-adradar-card="<library id>".
# Cards are found by the visible "Library ID" text (robust to class-name
# changes): walk up from that text to the smallest ancestor holding media.
MARK_CARDS_JS = r"""
([cardSelector, idPattern]) => {
  const re = new RegExp(idPattern);
  const out = [];
  const seen = new Set();
  const tag = (el, id) => { if (!seen.has(id)) { seen.add(id); el.setAttribute('data-adradar-card', id); out.push(id); } };
  if (cardSelector) {
    for (const el of document.querySelectorAll(cardSelector)) {
      const m = (el.innerText || '').match(re); if (m) tag(el, m[1]);
    }
    return out;
  }
  const root = document.body || document.documentElement;
  if (!root) return out;   // page is between navigations; caller retries
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const hits = [];
  while (walker.nextNode()) { if (/Library ID/.test(walker.currentNode.nodeValue)) hits.push(walker.currentNode.parentElement); }
  for (const h of hits) {
    let el = h, m = null;
    for (let i = 0; i < 6 && el && !m; i++) { m = (el.innerText || '').match(re); if (!m) el = el.parentElement; }
    if (!m) continue;
    // climb to the largest ancestor that still holds only this one Library ID
    const count = (e) => ((e.innerText || '').match(new RegExp(idPattern, 'g')) || []).length;
    let card = el;
    for (let i = 0; i < 16 && card.parentElement && card.parentElement !== document.body && count(card.parentElement) <= 1; i++) card = card.parentElement;
    tag(card, m[1]);
  }
  return out;
}
"""

# Reads the card: text, largest images, video duration.
READ_CARD_JS = r"""
(card) => {
  const imgs = [...card.querySelectorAll('img')].filter(i => i.naturalWidth >= 120 && i.naturalHeight >= 120);
  const v = card.querySelector('video');
  // Text blocks: the smallest elements that hold no nested div. Emoji are <img alt="🥳">
  // inside the text, so read alt text too (innerText alone drops them, and a
  // children.length === 0 filter dropped every line that contained an emoji).
  const textOf = (el) => {
    let s = '';
    for (const n of el.childNodes) {
      if (n.nodeType === 3) s += n.nodeValue;
      else if (n.nodeName === 'IMG') s += n.getAttribute('alt') || '';
      else if (n.nodeName === 'BR') s += '\n';
      else if (n.nodeType === 1) s += textOf(n);
    }
    return s;
  };
  const blocks = [...card.querySelectorAll('div, span')].filter(e => !e.querySelector('div'));
  const set = new Set(blocks);
  const texts = blocks.filter(e => !set.has(e.parentElement))
      .map(e => textOf(e).replace(/\s+\n/g, '\n').trim()).filter(Boolean);
  const links = [...card.querySelectorAll('a[href]')].map(a => a.href);
  return { text: card.innerText || '', leaves: texts, n_images: imgs.length, has_video: !!v,
           duration: v && isFinite(v.duration) ? v.duration : null, links };
}
"""

# Returns the rectangle of the actual picture inside the <video> element
# (object-fit: contain letterboxing removed), relative to the element, and
# hides every element drawn on top of the video (play button, controls).
PREPARE_VIDEO_SHOT_JS = r"""
(v) => {
  const r = v.getBoundingClientRect();
  const vw = v.videoWidth || r.width, vh = v.videoHeight || r.height;
  const scale = Math.min(r.width / vw, r.height / vh);
  const w = vw * scale, h = vh * scale;
  const hidden = [];
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  for (const [px, py] of [[cx, cy], [cx, cy - h / 4], [cx, cy + h / 4], [r.left + 10, r.top + 10]]) {
    for (const el of document.elementsFromPoint(px, py)) {
      if (el === v || el.contains(v)) break;          // reached the video or its containers
      if (!el.hasAttribute('data-adradar-hidden')) {
        el.setAttribute('data-adradar-hidden', el.style.visibility || '');
        el.style.visibility = 'hidden';
        hidden.push(el);
      }
    }
  }
  v.removeAttribute('controls');
  return { x: (r.width - w) / 2, y: (r.height - h) / 2, width: Math.floor(w), height: Math.floor(h), hidden: hidden.length };
}
"""

RESTORE_OVERLAYS_JS = r"""
() => { for (const el of document.querySelectorAll('[data-adradar-hidden]')) {
  el.style.visibility = el.getAttribute('data-adradar-hidden'); el.removeAttribute('data-adradar-hidden'); } }
"""

SEEK_JS = r"""
async (v, [t, timeout]) => {
  v.muted = true; v.pause();
  const wait = (ev) => new Promise((res, rej) => {
    const to = setTimeout(() => rej(new Error('timeout ' + ev)), timeout);
    v.addEventListener(ev, () => { clearTimeout(to); res(); }, { once: true });
  });
  if (v.readyState < 1) { v.preload = 'auto'; const p = wait('loadedmetadata'); v.load(); await p; }
  const target = Math.min(t, Math.max(0, (v.duration || t) - 0.05));
  if (Math.abs(v.currentTime - target) > 0.01) { const p = wait('seeked'); v.currentTime = target; await p; }
  if (v.readyState < 2) { await wait('canplay'); }
  return { t: v.currentTime, duration: isFinite(v.duration) ? v.duration : null };
}
"""


@dataclass
class CollectedAd:
    ad_id: str
    advertiser: str
    market: str
    ad_url: str
    launch_date: Optional[str] = None
    end_date: Optional[str] = None
    status: Optional[str] = None
    ad_format: Optional[str] = None
    media_type: Optional[str] = None
    video_duration_s: Optional[float] = None
    ad_text: Optional[str] = None
    headline: Optional[str] = None
    cta: Optional[str] = None
    media_refs: list[str] = field(default_factory=list)
    landing_page_url: Optional[str] = None
    visual_notes: Optional[str] = None
    card_text: Optional[str] = None      # raw text blocks of the card, kept so metadata can be re-parsed later
    problems: list[str] = field(default_factory=list)

    def row(self, today: str) -> dict:
        d = asdict(self)
        d.pop("problems")
        d.update(brand=self.advertiser, platform="meta", observation_date=today, collected_at=today,
                 source="ad_library_bot", is_synthetic="false", media_refs="|".join(self.media_refs),
                 visual_notes="; ".join(filter(None, [self.visual_notes] + self.problems)) or "")
        return {k: ("" if d.get(k) is None else d.get(k)) for k in CSV_FIELDS}


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for k in ("search_url", "page_url"):
        cfg[k] = re.sub(r"\s+", "", cfg[k])
    return cfg


def frame_schedule(duration: Optional[float], hook: list[float], extra: int) -> list[float]:
    ts = [float(t) for t in hook if duration is None or t < duration]
    if duration and duration > 4 and extra:
        step = (duration - 3.0) / (extra + 1)
        ts += [round(3.0 + step * (i + 1), 1) for i in range(extra)]
    return ts


def parse_started(text: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, text)
    if not m:
        return None
    raw = m.group(1).replace(",", "").replace(".", "")
    for fmt in ("%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


MONTH_DATE = r"(?:[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}|\d{1,2}\.? [A-Za-zÄÖÜäöüé]{3,9}\.? \d{4})"
RANGE_RE = re.compile(rf"({MONTH_DATE})\s*[-–—]\s*({MONTH_DATE})")
URL_RE = re.compile(r"^(https?://|www\.)|^[A-Z0-9.-]+\.(COM|NET|ORG|APP|IO|DE|FR)(/|$)", re.I)
UI_TEXT = re.compile(r"Library ID|Started running|^Active$|^Inactive$|^Sponsored$|Platforms|See ad details|See summary details|"
                     r"multiple versions|Open Drop-?down|^\d+ ads? use|Total active time|EU transparency|About the advertiser|"
                     r"^Ad Details$|^Close$|^Report ad$|^Disclaimer|Paid for by", re.I)


def parse_date(raw: str) -> Optional[str]:
    raw = raw.replace(",", "").replace(".", "").strip()
    for fmt in ("%b %d %Y", "%B %d %Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_run_dates(text: str, started_pattern: str) -> tuple[Optional[str], Optional[str]]:
    """Active cards say "Started running on 4 Nov 2026"; inactive cards show the
    run as a range, "13 Oct 2026 - 25 Nov 2026". Returns (launch, end)."""
    m = RANGE_RE.search(text)
    if m:
        return parse_date(m.group(1)), parse_date(m.group(2))
    return parse_started(text, started_pattern), None


def is_ui_or_meta(line: str, advertiser: Optional[str] = None) -> bool:
    t = line.strip()
    return (len(t) <= 3 or bool(UI_TEXT.search(t)) or bool(RANGE_RE.search(t)) or bool(URL_RE.search(t))
            or (advertiser is not None and t.lower() == advertiser.lower()))


def parse_card(info: dict, cfg: dict, advertiser: Optional[str] = None) -> dict:
    """Pure function over what READ_CARD_JS returned (unit-testable)."""
    text = info.get("text", "")
    leaves = [l.strip() for l in info.get("leaves", []) if l and l.strip()]
    launch, end = parse_run_dates("\n".join([text] + leaves), cfg["started_regex"])
    out: dict = {"launch_date": launch, "end_date": end}
    low = text.lower() + "\n" + "\n".join(leaves).lower()
    out["status"] = "inactive" if re.search(r"\binactive\b", low) else ("active" if re.search(r"\bactive\b", low) else None)
    ctas = [c for c in cfg.get("cta_texts", []) if c in leaves]
    out["cta"] = ctas[0] if ctas else None
    if info.get("has_video"):
        out["ad_format"], out["media_type"] = "video", "video"
    elif info.get("n_images", 0) > 1:
        out["ad_format"], out["media_type"] = "carousel", "image"
    elif info.get("n_images", 0) == 1:
        out["ad_format"], out["media_type"] = "single_image", "image"
    urls = [l for l in leaves if URL_RE.search(l)]
    out["landing_page_url"] = urls[0].lower() if urls else None
    copy = [t for t in dict.fromkeys(leaves) if not is_ui_or_meta(t, advertiser) and t not in ctas]
    body = max(copy, key=len) if copy else None
    out["ad_text"] = body
    # headline: the longest remaining short line (title under the media, above the CTA)
    heads = [t for t in copy if t != body and len(t) <= 120]
    out["headline"] = max(heads, key=len) if heads else None
    if "multiple versions" in low:
        out["visual_notes"] = "Library shows multiple versions of this ad; only the first version was captured."
    out["card_text"] = " ¦ ".join(leaves)[:4000]
    return out


def overlaps_window(launch: Optional[str], end: Optional[str], start: date, stop: date) -> bool:
    """True when the ad ran at some point inside [start, stop] (unknown dates count as True)."""
    if launch and launch > str(stop):
        return False
    if end and end < str(start):
        return False
    return True


class ResumeState:
    def __init__(self, path: Path):
        self.path = path
        self.done: set[str] = set(json.loads(path.read_text(encoding="utf-8"))["done"]) if path.exists() else set()

    def mark(self, ad_id: str):
        self.done.add(ad_id)
        self.path.write_text(json.dumps({"done": sorted(self.done), "updated": datetime.now().isoformat()}), encoding="utf-8")


def _pause(cfg):
    lo, hi = cfg.get("delay_s", [2.0, 4.5])
    time.sleep(random.uniform(lo, hi))


def _accept_cookies(page, cfg):
    for label in cfg.get("cookie_buttons", []):
        btn = page.get_by_role("button", name=label)
        try:
            if btn.count() and btn.first.is_visible():
                btn.first.click(timeout=3000)
                return
        except Exception:  # noqa: BLE001
            continue


def _mark_cards(page, cfg, attempts: int = 4) -> list[str]:
    """Tag ad cards; retries when Facebook is mid-navigation or re-rendering."""
    for k in range(attempts):
        try:
            return page.evaluate(MARK_CARDS_JS, [cfg.get("card_selector", ""), cfg["library_id_regex"]])
        except Exception as e:  # noqa: BLE001 - e.g. "Execution context was destroyed", body not ready
            if k == attempts - 1:
                raise
            print(f"  page not ready ({str(e).splitlines()[0][:90]}); retrying")
            try:
                page.wait_for_load_state("domcontentloaded", timeout=15000)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2 + 2 * k)
    return []


def _wait_for_cards(page, cfg) -> bool:
    """Wait until the results show at least one "Library ID" (or time out)."""
    deadline = time.time() + cfg.get("ready_timeout_s", 60)
    while time.time() < deadline:
        try:
            page.wait_for_load_state("domcontentloaded", timeout=15000)
            hits = page.get_by_text(re.compile(r"Library ID"))
            if any(hits.nth(i).is_visible() for i in range(min(hits.count(), 5))):
                return True
        except Exception:  # noqa: BLE001 - navigation in progress; try again
            pass
        _accept_cookies(page, cfg)  # a late cookie dialog can hide the results
        time.sleep(1.5)
    return False


def _frame_order(p: Path):
    m = re.search(r"_(\d+(?:\.\d+)?)s\.png$", p.name)
    return (0, float(m.group(1)), p.name) if m else (1, 0.0, p.name)


def capture_card(page, card, ad: CollectedAd, frames_dir: Path, cfg: dict) -> None:
    video = card.locator("video").first
    if video.count():
        try:
            meta = video.evaluate(SEEK_JS, [0.0, cfg.get("seek_timeout_ms", 8000)])
            ad.video_duration_s = round(meta["duration"], 1) if meta.get("duration") else None
        except Exception as e:  # noqa: BLE001
            ad.problems.append(f"video did not load ({e.__class__.__name__}: {str(e)[:80]}); no frames")
            return
        video.scroll_into_view_if_needed()
        # hide the play button and other overlays, and clip to the picture itself
        # (a vertical video sits in a wide grey box; screenshotting the box made
        # every ad look alike and wasted most of the pixels)
        try:
            clip = video.evaluate(PREPARE_VIDEO_SHOT_JS)
        except Exception:  # noqa: BLE001
            clip = None
        try:
            for t in frame_schedule(ad.video_duration_s, cfg["hook_frames_s"], cfg.get("extra_frames", 3)):
                try:
                    video.evaluate(SEEK_JS, [t, cfg.get("seek_timeout_ms", 8000)])
                    name = f"{ad.ad_id}_{t:.1f}s.png"
                    if clip and clip["width"] >= 40 and clip["height"] >= 40:
                        box = video.bounding_box()  # page coordinates (clip is relative to the element)
                        page.screenshot(path=str(frames_dir / name), animations="disabled",
                                        clip={"x": box["x"] + clip["x"], "y": box["y"] + clip["y"],
                                              "width": clip["width"], "height": clip["height"]})
                    else:
                        video.screenshot(path=str(frames_dir / name), animations="disabled")
                    ad.media_refs.append(name)
                except Exception as e:  # noqa: BLE001
                    ad.problems.append(f"frame {t}s failed ({e.__class__.__name__})")
        finally:
            try:
                video.evaluate(RESTORE_OVERLAYS_JS)
            except Exception:  # noqa: BLE001
                pass
        return
    imgs = [i for i in card.locator("img").all() if (i.evaluate("i => i.naturalWidth") or 0) >= 120]
    for k, img in enumerate(imgs[:6], 1):
        name = f"{ad.ad_id}_image.png" if len(imgs) == 1 else f"{ad.ad_id}_card{k}.png"
        try:
            img.scroll_into_view_if_needed()
            img.screenshot(path=str(frames_dir / name))
            ad.media_refs.append(name)
        except Exception as e:  # noqa: BLE001
            ad.problems.append(f"image {k} failed ({e.__class__.__name__})")


def collect(advertiser: str, country: str, start: date, end: date, out_root: Path, *, page_id: Optional[str] = None,
            max_ads: Optional[int] = None, headed: bool = False, run_id: Optional[str] = None,
            config_path: Path | str = DEFAULT_CONFIG, url: Optional[str] = None, executable_path: Optional[str] = None,
            refresh: bool = False) -> Path:
    """Collect one advertiser x country. Returns the CSV path. ``url``
    overrides the Ad Library URL (used by tests with a local page)."""
    from playwright.sync_api import sync_playwright

    cfg = load_config(config_path)
    max_ads = max_ads or cfg.get("max_cards_per_advertiser", 15)
    slug = re.sub(r"[^a-z0-9]+", "_", advertiser.lower()).strip("_")
    run_id = run_id or f"{datetime.now():%Y%m%d_%H%M}_{slug}_{country.lower()}"
    run_dir = out_root / run_id
    frames_dir = run_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "ads.csv"
    state = ResumeState(run_dir / "state.json")
    today = date.today().isoformat()
    if url is None:
        tmpl = cfg["page_url"] if page_id else cfg["search_url"]
        url = tmpl.format(country=country, query=quote_plus(advertiser), page_id=page_id, start=start, end=end)
    log_path = run_dir / "run.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {"runs": []}
    log.setdefault("runs", []).append({"advertiser": advertiser, "country": country, "page_id": page_id, "start": str(start),
                                       "end": str(end), "url": url, "started": datetime.now().isoformat()})
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    new_file = not csv_path.exists()
    if not new_file and ensure_utf8_csv(csv_path):
        print(f"Converted {csv_path} to UTF-8 (it was written by an older version or cut off mid-line).")
    if not new_file:
        rows = list(csv.DictReader(text_buffer(csv_path)))
        if next(csv.reader(text_buffer(csv_path)), []) != CSV_FIELDS:
            with csv_path.open("w", newline="", encoding=CSV_WRITE_ENCODING) as fh:   # older column layout: migrate
                w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
    if refresh and not new_file:
        # re-read this advertiser's cards from scratch; screenshots already on disk are reused
        backup = run_dir / "ads_before_refresh.csv"
        if not backup.exists():
            backup.write_text(csv_path.read_text(encoding="utf-8-sig"), encoding=CSV_WRITE_ENCODING, newline="")
        rows = list(csv.DictReader(text_buffer(csv_path)))
        dropped = {r["ad_id"] for r in rows if r.get("advertiser") == advertiser}
        state.done -= dropped
        state.path.write_text(json.dumps({"done": sorted(state.done)}), encoding="utf-8")
        with csv_path.open("w", newline="", encoding=CSV_WRITE_ENCODING) as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(r for r in rows if r.get("advertiser") != advertiser)
        print(f"{advertiser}: refreshing metadata for {len(dropped)} ads (existing screenshots are reused; backup in {backup.name}).")
    # resuming: ads already saved for this advertiser count toward its limit
    already = 0 if new_file else sum(1 for r in csv.DictReader(text_buffer(csv_path)) if r.get("advertiser") == advertiser)
    if already >= max_ads:
        print(f"{advertiser}: already has {already} ads in {csv_path}; nothing to do.")
        return csv_path
    with sync_playwright() as pw, csv_path.open("a", newline="", encoding=CSV_WRITE_ENCODING if new_file else "utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        launch = {"headless": not headed}
        if executable_path:
            launch["executable_path"] = executable_path
        browser = pw.chromium.launch(**launch)
        ctx = browser.new_context(locale=cfg.get("locale", "en-US"), viewport={"width": 1280, "height": 1600},
                                  device_scale_factor=cfg.get("device_scale_factor", 2))
        page = ctx.new_page()
        page.set_default_timeout(cfg.get("navigation_timeout_ms", 45000))
        page.goto(url, wait_until="domcontentloaded")
        _accept_cookies(page, cfg)
        if not _wait_for_cards(page, cfg):
            shot = run_dir / f"debug_no_ads_{slug}.png"
            try:
                page.screenshot(path=str(shot), full_page=False)
            except Exception:  # noqa: BLE001
                pass
            browser.close()
            print(f"{advertiser}: no ad cards appeared within {cfg.get('ready_timeout_s', 60)} s. "
                  f"See {shot} for what the page showed (login wall, cookie banner, no results, wrong name?). "
                  "Re-run with --headed to watch, or pass --page-id.")
            return csv_path
        taken, scrolls, idle = already, 0, 0
        handled: set[str] = set()
        while taken < max_ads and scrolls <= cfg.get("max_scrolls", 12) and idle < 3:
            ids = _mark_cards(page, cfg)
            fresh = [i for i in ids if i not in handled]
            idle = idle + 1 if not fresh else 0
            for ad_id in fresh:
                handled.add(ad_id)
                if ad_id in state.done:
                    continue
                if taken >= max_ads:
                    break
                card = page.locator(f'[data-adradar-card="{ad_id}"]').first
                try:
                    card.scroll_into_view_if_needed(timeout=10000)
                    info = card.evaluate(READ_CARD_JS)
                except Exception as e:  # noqa: BLE001 - Facebook re-rendered the list; pick it up on the next pass
                    handled.discard(ad_id)
                    print(f"  {ad_id}: card changed while reading ({str(e).splitlines()[0][:80]}); will retry")
                    break
                parsed = parse_card(info, cfg, advertiser)
                if not overlaps_window(parsed["launch_date"], parsed["end_date"], start, end):
                    state.mark(ad_id)  # did not run in the window: remember, do not capture
                    continue
                ad = CollectedAd(ad_id=ad_id, advertiser=advertiser, market=country,
                                 ad_url=f"https://www.facebook.com/ads/library/?id={ad_id}", **parsed)
                have = sorted(frames_dir.glob(f"{ad_id}_*.png"), key=_frame_order)
                if have:
                    ad.media_refs = [f.name for f in have]   # already screenshotted: reuse
                else:
                    capture_card(page, card, ad, frames_dir, cfg)
                writer.writerow(ad.row(today))
                fh.flush()
                state.mark(ad_id)
                taken += 1
                print(f"[{taken}/{max_ads}] {ad_id} {ad.ad_format or '?'} frames={len(ad.media_refs)}"
                      + (f" problems: {'; '.join(ad.problems)}" if ad.problems else ""))
                _pause(cfg)
            page.mouse.wheel(0, 2400)
            scrolls += 1
            _pause(cfg)
        browser.close()
    print(f"Done: {csv_path} (frames in {frames_dir}). Re-run with --run-id {run_id} to resume.")
    return csv_path


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--advertiser", "--advertisers", nargs="+", required=True, dest="advertisers",
                   help='one or more advertiser names as shown in the Ad Library, e.g. "Royal Match" "Toon Blast"')
    p.add_argument("--page-id", "--page-ids", nargs="+", dest="page_ids",
                   help="Facebook page ids in the same order as --advertiser (more reliable than a name search); use - to skip one")
    p.add_argument("--country", required=True, help="two-letter country code, e.g. DE or FR")
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat, required=True)
    p.add_argument("--max", type=int, default=None, help="max ads per advertiser (default from config, 15)")
    p.add_argument("--out", default=str(ROOT / "data" / "raw"))
    p.add_argument("--run-id", help="folder name under --out; reuse it to resume or to add advertisers to the same dataset")
    p.add_argument("--headed", action="store_true", help="show the browser (lets you solve a cookie or login prompt)")
    p.add_argument("--refresh", action="store_true",
                   help="re-read the ad details of an existing run (fixes metadata from an older version); keeps screenshots")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = p.parse_args()
    pids = a.page_ids or []
    if pids and len(pids) != len(a.advertisers):
        p.error("--page-id needs one value per advertiser (use - for none)")
    run_id = a.run_id or f"{a.start:%Y%m}_{a.country.lower()}"
    out = None
    for k, adv in enumerate(a.advertisers):
        pid = pids[k] if pids and pids[k] != "-" else None
        print(f"== {adv} ({a.country}) -> {Path(a.out) / run_id}")
        out = collect(adv, a.country, a.start, a.end, Path(a.out), page_id=pid, max_ads=a.max,
                      headed=a.headed, run_id=run_id, config_path=a.config, refresh=a.refresh)
    print(f"\nAll advertisers are in {out} (frames in {out.parent / 'frames'}).\n"
          f"Re-run the same command to resume; finished ads are skipped.\nNext:\n"
          f"  python run_analysis.py {out} --media-dir {out.parent / 'frames'} --start {a.start} --end {a.end} --market {a.country} ...")


if __name__ == "__main__":
    main()
