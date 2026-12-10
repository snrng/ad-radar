from datetime import date

import pandas as pd

from adradar.processing.ingest import ads_to_frame, validate_rows
from adradar.processing.clean import assign_creative_groups, flag_period, remove_exact_duplicates


def _rows():
    return [
        {"Library ID": "1", "Page Name": "Acme", "Started running": "2026-11-02", "Primary text": "Can you beat level 5 in three moves?", "Format": "video"},
        {"id": "2", "page_name": "Acme", "ad_delivery_start_time": "2026-10-20", "ad_creative_bodies": ["Can you beat level 5 in three moves?!"]},
        {"ad_id": "3", "advertiser": "Beta", "launch_date": "not a date"},
        {"ad_id": "4", "advertiser": "Beta", "launch_date": "2026-11-05", "end_date": "2026-11-01"},
        {"ad_id": "", "advertiser": "Beta"},
    ]


def test_aliases_and_rejections():
    ads, rep = validate_rows(_rows())
    assert [a.ad_id for a in ads] == ["1", "2"]
    assert ads[0].advertiser == "Acme" and ads[0].ad_text == "Can you beat level 5 in three moves?"
    assert ads[1].ad_text == "Can you beat level 5 in three moves?!"
    assert rep.rows_rejected == 3
    assert {r["row"] for r in rep.rejections} == {3, 4, 5}


def test_missing_is_not_zero():
    ads, _ = validate_rows([{"ad_id": "9", "advertiser": "X", "video_duration_s": "", "cta": "N/A"}])
    assert ads[0].video_duration_s is None and ads[0].cta is None


def test_dedup_and_variants():
    ads, _ = validate_rows(_rows()[:2] + [
        {"ad_id": "1", "advertiser": "Acme", "launch_date": "2026-11-02", "observation_date": "2026-11-20", "ad_text": "Can you beat level 5 in three moves?"},
        {"ad_id": "7", "advertiser": "Acme", "ad_text": "Totally different relaxing copy", "media_refs": "m1.mp4"},
        {"ad_id": "8", "advertiser": "Acme", "ad_text": "Another text", "media_refs": "m1.mp4|m2.mp4"},
        {"ad_id": "9", "advertiser": "Other", "ad_text": "Can you beat level 5 in three moves?"},
    ])
    df = ads_to_frame(ads)
    df, n = remove_exact_duplicates(df)
    assert n == 1 and len(df) == 5
    df = assign_creative_groups(df)
    g = df.set_index("ad_id")["creative_group_id"]
    assert g["1"] == g["2"]            # near-identical copy, same advertiser
    assert g["7"] == g["8"]            # shared media reference
    assert g["9"] != g["1"]            # same copy, different advertiser -> not a variant
    assert df["is_variant"].sum() == 2


def test_period_flags():
    ads, _ = validate_rows([
        {"ad_id": "a", "advertiser": "X", "launch_date": "2026-11-03"},                                       # new
        {"ad_id": "b", "advertiser": "X", "launch_date": "2026-10-01", "end_date": "2026-11-05"},              # active verified by end date
        {"ad_id": "c", "advertiser": "X", "launch_date": "2026-10-01", "status": "active", "observation_date": "2026-11-20"},  # verified by observation
        {"ad_id": "d", "advertiser": "X", "launch_date": "2026-10-01"},                                        # unverifiable
        {"ad_id": "e", "advertiser": "X", "launch_date": "2026-09-01", "end_date": "2026-09-30"},              # not active
    ])
    df = flag_period(ads_to_frame(ads), date(2026, 11, 1), date(2026, 11, 30)).set_index("ad_id")
    assert df["is_new"].to_dict() == {"a": True, "b": False, "c": False, "d": False, "e": False}
    assert df.loc["b", "active_state"] == "verified" and df.loc["c", "active_state"] == "verified"
    assert df.loc["d", "active_state"] == "unverifiable" and df.loc["e", "active_state"] == "not_active"
