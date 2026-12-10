from adradar.analysis.classify import ad_payload
from adradar.processing.ingest import validate_rows

ROW = {"Game": "Royal Match", "Studio": "Dream Games", "Genre": "Match-3", "Library ID": "1234567890123",
       "Activity (Active / Inactive)": "Inactive", "Start date": "2026-11-03", "End date (inactive ads)": "2026-11-20",
       "Date collected": "2026-12-01", "Days running": "17", "Hook type": "Fail",
       "First 3 seconds (what happens)": "King falls toward lava", "On-screen text": "Only 1% can save him!",
       "Gameplay shown": "Partial", "CTA": "Install now", "Length (sec)": "30", "Landing link": "https://apps.apple.com/x",
       "Re-tag (blind, day 2)": "near failure", "Notes": "", "Ad copy (from Library: headline | body)": "Royal Match | Can you save the King?"}


def test_research_sheet_columns_map():
    ads, rep = validate_rows([ROW])
    assert rep.rows_rejected == 0
    a = ads[0]
    assert (a.ad_id, a.advertiser, a.status.value) == ("1234567890123", "Royal Match", "inactive")
    assert str(a.launch_date) == "2026-11-03" and str(a.end_date) == "2026-11-20" and str(a.collected_at) == "2026-12-01"
    assert (a.headline, a.ad_text) == ("Royal Match", "Can you save the King?")
    assert a.first_3s_notes == "King falls toward lava" and a.transcript == "Only 1% can save him!"
    assert a.media_type == "video" and a.video_duration_s == 30.0
    assert a.ad_url.endswith("1234567890123")
    assert a.manual_labels == {"hook_category": "near_failure", "hook_category_retag": "near_failure"}
    assert a.extra == {"Studio": "Dream Games", "Genre": "Match-3"}


def test_manual_labels_never_reach_classifier():
    ads, _ = validate_rows([ROW])
    payload = str(ad_payload(ads[0]))
    assert "near_failure" not in payload and "Fail" not in payload
