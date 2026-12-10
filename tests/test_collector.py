"""Collector parsing tests, plus an end-to-end run against a local mock page
(skipped when Playwright or its browser is missing). The real Ad Library
cannot be reached from CI; selectors are checked against this mock only."""
import csv
import shutil
from datetime import date
from pathlib import Path

import pytest

from adradar.collector.ad_library_bot import frame_schedule, load_config, parse_card, parse_started

FIX = Path(__file__).parent / "fixtures"
CFG = load_config()


def test_parse_started_formats():
    assert parse_started("Started running on Nov 12, 2026", CFG["started_regex"]) == "2026-11-12"
    assert parse_started("Started running on 3 Dec 2026", CFG["started_regex"]) == "2026-12-03"
    assert parse_started("no date", CFG["started_regex"]) is None


def test_frame_schedule():
    assert frame_schedule(None, CFG["hook_frames_s"], 3) == [0, 0.5, 1, 1.5, 2, 3]
    assert frame_schedule(2.2, CFG["hook_frames_s"], 3) == [0, 0.5, 1, 1.5, 2]
    assert len(frame_schedule(15, CFG["hook_frames_s"], 3)) == 9


def test_parse_card_reads_fields():
    info = {"text": "Active\nLibrary ID: 1\nStarted running on Nov 2, 2026\nSponsored\nSave the king now!\nInstall now",
            "leaves": ["Active", "Library ID: 1", "Started running on Nov 2, 2026", "Sponsored", "Save the king now! Only 2% can.", "Puzzle fun", "Install now"],
            "has_video": True, "n_images": 0}
    p = parse_card(info, CFG)
    assert p["status"] == "active" and p["cta"] == "Install now" and p["ad_format"] == "video"
    assert p["ad_text"].startswith("Save the king") and p["headline"] == "Puzzle fun" and p["launch_date"] == "2026-11-02"


def _browser():
    pw = pytest.importorskip("playwright.sync_api")
    for path in (None, "/opt/pw-browsers/chromium"):
        try:
            with pw.sync_playwright() as p:
                p.chromium.launch(**({"executable_path": path} if path else {})).close()
            return path
        except Exception:  # noqa: BLE001
            continue
    pytest.skip("no Playwright browser available")


def test_collect_against_mock_page(tmp_path, monkeypatch):
    exe = _browser()
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8").replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]")
                   .replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    out = collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", run_id="r1",
                  config_path=cfg, url=(site / "mock_ad_library.html").as_uri(), executable_path=exe)
    rows = {r["ad_id"]: r for r in csv.DictReader(out.open(encoding="utf-8-sig"))}
    assert set(rows) == {"1111111111", "2222222222"}  # Sep ad is outside the window
    v, s = rows["1111111111"], rows["2222222222"]
    assert v["ad_format"] == "video" and v["launch_date"] == "2026-11-12" and v["cta"] == "Install now"
    refs = v["media_refs"].split("|")
    assert refs[:6] == [f"1111111111_{t:.1f}s.png" for t in (0, 0.5, 1, 1.5, 2, 3)] and len(refs) == 9
    assert s["ad_format"] == "single_image" and s["media_refs"] == "2222222222_image.png" and s["status"] == "inactive"
    # inactive card layout from the real site: run range, UI text, link caption, emoji as <img alt>
    assert s["launch_date"] == "2026-10-13" and s["end_date"] == "2026-11-25"
    assert s["ad_text"] == "Relax with 5,000 calm levels 🥳 Şimdi oyna!" and s["landing_page_url"] == "play.google.com"
    assert "Open Drop-down" not in (s["headline"] + s["ad_text"])
    frames = out.parent / "frames"
    assert all((frames / r).stat().st_size > 500 for r in refs)
    # frames at different times differ (the seek worked)
    assert (frames / refs[0]).read_bytes() != (frames / refs[5]).read_bytes()
    # resume: a second run adds nothing
    collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", run_id="r1",
            config_path=cfg, url=(site / "mock_ad_library.html").as_uri(), executable_path=exe)
    assert len(list(csv.DictReader(out.open(encoding="utf-8-sig")))) == 2
    # the pipeline routes the screenshots as video
    from adradar.processing.ingest import load_ads
    from adradar.analysis.media import prepare_media
    ads, _ = load_ads(out)
    b = prepare_media(next(a for a in ads if a.ad_id == "1111111111"), frames)
    assert b.route == "video" and len(b.frames) == 9


def test_several_advertisers_share_one_dataset(tmp_path):
    exe = _browser()
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    html = (site / "mock_ad_library.html").read_text(encoding="utf-8")
    (site / "second.html").write_text(html.replace("1111111111", "4444444444").replace("2222222222", "5555555555")
                                      .replace("3333333333", "6666666666"), encoding="utf-8")
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8").replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]")
                   .replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    kw = dict(config_path=cfg, executable_path=exe, run_id="202611_de")
    collect("Game A", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", url=(site / "mock_ad_library.html").as_uri(), **kw)
    out = collect("Game B", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", url=(site / "second.html").as_uri(), **kw)
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    assert sorted((r["advertiser"], r["ad_id"]) for r in rows) == [("Game A", "1111111111"), ("Game A", "2222222222"),
                                                                    ("Game B", "4444444444"), ("Game B", "5555555555")]
    assert (out.parent / "frames" / "4444444444_0.0s.png").exists()
    # max per advertiser respects ads already saved: a rerun with --max 2 adds nothing
    collect("Game A", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", url=(site / "mock_ad_library.html").as_uri(), max_ads=2, **kw)
    assert len(list(csv.DictReader(out.open(encoding="utf-8-sig")))) == 4
    import json
    assert [r["advertiser"] for r in json.loads((out.parent / "run.json").read_text(encoding="utf-8"))["runs"]] == ["Game A", "Game B", "Game A"]


def test_emoji_ads_and_legacy_csv_repair(tmp_path):
    """Windows with a Turkish locale used cp1254 for ads.csv and crashed on an
    emoji. Files are now UTF-8, and a resumed run repairs the old file."""
    from adradar.collector.ad_library_bot import CSV_FIELDS, CollectedAd
    from adradar.textio import ensure_utf8_csv, read_text
    from adradar.processing.ingest import load_ads
    p = tmp_path / "ads.csv"
    old = CollectedAd(ad_id="1", advertiser="Royal Match", market="DE", ad_url="u", ad_text="Şimdi oyna, ğüçö!")
    with p.open("w", newline="", encoding="cp1254") as fh:   # what the old version wrote on sena's PC
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader(); w.writerow(old.row("2026-12-07"))
        fh.write("2,Royal Match,Royal")                      # line cut off by the crash
    assert ensure_utf8_csv(p)
    with p.open("a", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=CSV_FIELDS).writerow(
            CollectedAd(ad_id="3", advertiser="Royal Match", market="DE", ad_url="u", ad_text="Party time 🥳🎉").row("2026-12-07"))
    text = read_text(p)
    assert "Şimdi oyna, ğüçö!" in text and "🥳" in text and "2,Royal Match,Royal" not in text
    ads, _ = load_ads(p)
    assert {a.ad_id: a.ad_text for a in ads} == {"1": "Şimdi oyna, ğüçö!", "3": "Party time 🥳🎉"}
    assert not ensure_utf8_csv(p)                            # already clean: untouched


def test_mock_run_keeps_emoji_text(tmp_path):
    exe = _browser()
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8")
                   .replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]").replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    out = collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", run_id="r1",
                  config_path=cfg, url=(site / "mock_ad_library.html").as_uri(), executable_path=exe)
    from adradar.processing.ingest import load_ads
    ads, _ = load_ads(out)
    assert any("🥳 Şimdi oyna!" in (a.ad_text or "") for a in ads)


def test_waits_for_late_cards_and_survives_reload(tmp_path):
    """Cards that appear only after a delay, and a page that reloads itself
    once (like Facebook's consent redirect), must not crash the bot."""
    exe = _browser()
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    html = (site / "mock_ad_library.html").read_text(encoding="utf-8")
    late = html.replace('<div id="results">', '<div id="results" style="display:none">').replace("</body>", """
<script>
if (!sessionStorage.getItem('reloaded')) { sessionStorage.setItem('reloaded', '1'); setTimeout(() => location.reload(), 300); }
else { setTimeout(() => { document.getElementById('results').style.display = 'block'; }, 2500); }
</script></body>""")
    # hidden results must not be counted: only show the text once visible
    late = late.replace('style="display:none"', 'hidden').replace("style.display = 'block'", "hidden = false")
    (site / "late.html").write_text(late, encoding="utf-8")
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8")
                   .replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]").replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    out = collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", run_id="r1",
                  config_path=cfg, url=(site / "late.html").as_uri(), executable_path=exe)
    assert {r["ad_id"] for r in csv.DictReader(out.open(encoding="utf-8-sig"))} == {"1111111111", "2222222222"}


def test_video_frames_are_cropped_without_overlay(tmp_path):
    """The real site shows a vertical video inside a wide grey box with a play
    button on top; frames must contain only the picture."""
    exe = _browser()
    from PIL import Image
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8")
                   .replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]").replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    out = collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", run_id="r1",
                  config_path=cfg, url=(site / "mock_ad_library.html").as_uri(), executable_path=exe)
    im = Image.open(out.parent / "frames" / "1111111111_1.0s.png").convert("RGB")
    w, h = im.size
    assert h > w * 1.5                     # portrait picture, not the wide 300x220 box
    assert h >= 400                        # device_scale_factor 2
    centre = im.getpixel((w // 2, h // 2))
    assert centre != (255, 255, 255)       # play button hidden


def test_repair_old_csv_rows():
    from adradar.collector.repair import repair_rows
    rows = [{"ad_id": "1", "advertiser": "Royal Match", "launch_date": "", "headline": "Open Drop-down",
             "ad_text": "13 Oct 2026 - 25 Nov 2026"},
            {"ad_id": "2", "advertiser": "Royal Match", "launch_date": "", "headline": "1 Oct 2026 - 20 Nov 2026",
             "ad_text": "HTTPS://PLAY.GOOGLE.COM/STORE/APPS/DETAILS?ID=COM.X"},
            {"ad_id": "3", "advertiser": "Royal Match", "launch_date": "", "headline": "Decorate the castle!", "ad_text": "Relax 🥳"}]
    out, st = repair_rows(rows, CFG["started_regex"])
    assert (out[0]["launch_date"], out[0]["end_date"], out[0]["headline"], out[0]["ad_text"]) == ("2026-10-13", "2026-11-25", "", "")
    assert out[1]["launch_date"] == "2026-10-01" and out[1]["ad_text"] == "" and out[1]["landing_page_url"].startswith("https://play")
    assert out[2]["launch_date"] == "" and out[2]["ad_text"] == "Relax 🥳"
    assert st == {"rows": 3, "dates_recovered": 2, "fields_cleared": 4, "still_no_launch_date": 1}


def test_refresh_rereads_details_and_reuses_frames(tmp_path):
    exe = _browser()
    site = tmp_path / "site"
    shutil.copytree(FIX, site)
    cfg = tmp_path / "collector.yaml"
    cfg.write_text((Path(__file__).parents[1] / "config" / "collector.yaml").read_text(encoding="utf-8")
                   .replace("delay_s: [2.0, 4.5]", "delay_s: [0, 0]").replace("max_scrolls: 12", "max_scrolls: 1"), encoding="utf-8")
    from adradar.collector.ad_library_bot import collect
    kw = dict(config_path=cfg, url=(site / "mock_ad_library.html").as_uri(), executable_path=exe, run_id="r1")
    out = collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", **kw)
    # simulate an old-version file: broken details, old column layout
    rows = list(csv.DictReader(out.open(encoding="utf-8-sig")))
    old_cols = ["ad_id", "advertiser", "launch_date", "headline", "ad_text", "media_refs"]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=old_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows({**r, "launch_date": "", "headline": "Open Drop-down"} for r in rows)
    frame = out.parent / "frames" / "1111111111_1.0s.png"
    before = frame.stat().st_mtime_ns
    collect("Mock Games", "DE", date(2026, 11, 1), date(2026, 11, 30), tmp_path / "raw", refresh=True, **kw)
    new = {r["ad_id"]: r for r in csv.DictReader(out.open(encoding="utf-8-sig"))}
    assert set(new) == {"1111111111", "2222222222"} and new["2222222222"]["launch_date"] == "2026-10-13"
    assert all(r["headline"] != "Open Drop-down" for r in new.values())
    assert frame.stat().st_mtime_ns == before and len(new["1111111111"]["media_refs"].split("|")) == 9
    assert (out.parent / "ads_before_refresh.csv").exists()
