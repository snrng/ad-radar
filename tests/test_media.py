import subprocess

import pytest
from PIL import Image, ImageDraw

from adradar.analysis.classify import MultimodalClassifier, RuleClassifier
from adradar.analysis.media import ffmpeg_available, frame_timestamps, prepare_media
from adradar.schemas import AdRecord
from adradar.analysis.taxonomy import build_output_model, load_taxonomy

TAX = load_taxonomy("mobile_puzzle_games")


def _img(path, text):
    im = Image.new("RGB", (640, 640), "navy")
    ImageDraw.Draw(im).text((40, 300), text, fill="white")
    im.save(path)
    return path.name


@pytest.fixture
def media_dir(tmp_path):
    _img(tmp_path / "static.png", "ONLY 1% CAN SOLVE THIS")
    _img(tmp_path / "card1.png", "Card 1")
    _img(tmp_path / "card2.jpg", "Card 2")
    if ffmpeg_available():
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=8:size=320x240:rate=10",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=8", "-shortest", "-y",
                        str(tmp_path / "clip.mp4")], check=True)
        (tmp_path / "clip.srt").write_text("1\n00:00:00,000 --> 00:00:02,000\nCan you save the king?\n")
    return tmp_path


def test_routes(media_dir):
    s = prepare_media(AdRecord(ad_id="s", advertiser="X", media_refs=["static.png"]), media_dir)
    assert s.route == "static_image" and len(s.frames) == 1 and s.covers_hook
    c = prepare_media(AdRecord(ad_id="c", advertiser="X", ad_format="carousel", media_refs=["card1.png", "card2.jpg"]), media_dir)
    assert c.route == "carousel" and [f.label for f in c.frames] == ["carousel card 1", "carousel card 2"]
    t = prepare_media(AdRecord(ad_id="t", advertiser="X", media_refs=["missing.mp4"]), media_dir)
    assert t.route == "text_only" and t.notes


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_video_frames_and_audio(media_dir):
    v = prepare_media(AdRecord(ad_id="v", advertiser="X", media_refs=["clip.mp4"]), media_dir)
    assert v.route == "video" and len(v.frames) == 9
    assert v.frames[0].label == "frame at 0.0s" and v.covers_hook
    assert v.audio_source == "sidecar" and "save the king" in v.audio_transcript


def test_frame_schedule_dense_on_hook():
    ts = frame_timestamps(30)
    assert ts[:6] == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0] and len(ts) == 9 and max(ts) < 30
    assert frame_timestamps(2.5) == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_multimodal_agent_receives_images_and_keeps_visual_labels(media_dir):
    seen = {}

    def fake_call(system, user, output_model, **kw):
        seen["user"] = user
        d = {dname: ([] if TAX.dimensions[dname].multi else "unknown") for dname in TAX.dimensions}
        d.update(hook_category="challenge", visual_style="static_graphic", opening_hook="ONLY 1% CAN SOLVE THIS",
                 primary_message="x", secondary_messages=[], value_proposition="x", product_benefits=[], pain_points=[],
                 urgency_scarcity=False, social_proof=False, creative_theme="x", target_audience_hypothesis="x",
                 localization_notes="x", demo_approach="x", differentiation_notes="x", confidence=0.8, rationale="[image]")
        return output_model(**d)

    ad = AdRecord(ad_id="s", advertiser="X", media_refs=["static.png"], ad_text="Think you're smart?")
    bundle = prepare_media(ad, media_dir)
    ca = MultimodalClassifier(TAX, call=fake_call).classify(ad, bundle)
    assert isinstance(seen["user"], list) and any(b["type"] == "image" for b in seen["user"])
    assert ca.visual_style == "static_graphic"      # allowed: the image was seen
    assert ca.method == "llm_multimodal" and "image" in ca.analysis_inputs


def test_rule_baseline_does_not_claim_frames(media_dir):
    ad = AdRecord(ad_id="s", advertiser="X", media_refs=["static.png"], ad_text="Can you beat this?")
    ca = RuleClassifier(TAX).classify(ad, prepare_media(ad, media_dir))
    assert "image" not in ca.analysis_inputs and ca.visual_style == "unknown"


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_pipeline_multimodal_end_to_end(media_dir):
    from datetime import date
    from adradar.pipeline import run_analysis
    from adradar.schemas import AnalysisConfig

    calls = []

    def fake_call(system, user, output_model, **kw):
        calls.append(sum(1 for b in user if isinstance(b, dict) and b.get("type") == "image") if isinstance(user, list) else 0)
        d = {dname: ([] if TAX.dimensions[dname].multi else "unknown") for dname in TAX.dimensions}
        d.update(hook_category="challenge", visual_style="gameplay_capture", opening_hook="x", primary_message="x",
                 secondary_messages=[], value_proposition="x", product_benefits=[], pain_points=[], urgency_scarcity=False,
                 social_proof=False, creative_theme="x", target_audience_hypothesis="x", localization_notes="x",
                 demo_approach="x", differentiation_notes="x", confidence=0.8, rationale="x")
        return output_model(**d)

    ads = [AdRecord(ad_id="v", advertiser="A", launch_date=date(2026, 11, 2), media_refs=["clip.mp4"], ad_text="Save him"),
           AdRecord(ad_id="s", advertiser="A", launch_date=date(2026, 11, 3), media_refs=["static.png"]),
           AdRecord(ad_id="t", advertiser="B", launch_date=date(2026, 11, 4), ad_text="Text only ad")]
    cfg = AnalysisConfig(start_date=date(2026, 11, 1), end_date=date(2026, 11, 30), taxonomy="mobile_puzzle_games",
                         media_dir=str(media_dir), use_llm=False)
    res = run_analysis(ads, cfg, classifier=MultimodalClassifier(TAX, call=fake_call))
    assert sorted(calls) == [0, 1, 9]
    assert res.coverage["creative_routes"] == {"video": 1, "static_image": 1, "text_only": 1}
    assert res.coverage["with_media_analysed"] == 2 and res.coverage["audio_transcribed"] == 1


def test_collector_screenshots_route_as_video_and_dedupe(tmp_path):
    from datetime import date
    from adradar.pipeline import run_analysis
    from adradar.schemas import AnalysisConfig
    # two ads re-using the same video (identical screenshots), one different video
    for ad_id, text in (("111", "SAME VIDEO"), ("222", "SAME VIDEO"), ("333", "OTHER VIDEO")):
        for t in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            im = Image.new("RGB", (320, 560), "black")
            d = ImageDraw.Draw(im)
            d.rectangle([20, 40 + int(t * 60), 300, 120 + int(t * 60)], fill="white" if text == "SAME VIDEO" else "red")
            if text != "SAME VIDEO":
                d.ellipse([60, 300, 260, 500], fill="yellow")
            im.save(tmp_path / f"{ad_id}_{t:.1f}s.png")
    refs = lambda i: [f"{i}_{t:.1f}s.png" for t in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)]
    ads = [AdRecord(ad_id=i, advertiser="A", launch_date=date(2026, 11, k + 1), ad_format="video", media_refs=refs(i),
                    ad_text=f"copy {i} differs") for k, i in enumerate(["111", "222", "333"])]
    b = prepare_media(ads[0], tmp_path)
    assert b.route == "video" and b.frames[1].label == "frame at 0.5s" and b.audio_source == "not_captured"
    cfg = AnalysisConfig(start_date=date(2026, 11, 1), end_date=date(2026, 11, 30), media_dir=str(tmp_path), use_llm=False)
    res = run_analysis(ads, cfg)
    assert res.coverage["unique_creatives"] == 2 and res.coverage["ads_selected"] == 3
    assert dict(zip(res.frame["ad_id"], res.frame["variant_count"])) == {"111": 2, "333": 1}
    from adradar.report.render import render_report
    html = render_report(res, inline_js=False)
    assert "data:image/jpeg;base64," in html and "2 ads use this creative" in html and "No trend claims" in html
