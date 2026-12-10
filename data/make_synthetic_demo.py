"""Generate a clearly labelled SYNTHETIC demo dataset.

These are invented ads from fictional advertisers. They exist only to test
and demonstrate the pipeline. They are flagged is_synthetic=true and the
report shows a warning banner whenever they are present. Never present
results from this file as competitor findings.
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

random.seed(7)
OUT = Path(__file__).with_name("demo_synthetic_ads.csv")
LABELS = Path(__file__).resolve().parent.parent / "eval" / "demo_synthetic_labels.csv"
# Ground-truth hook label for each template kind (used to evaluate the
# classifiers on the synthetic set; real evaluation needs human labels).
TRUE_HOOK = {"challenge": "challenge", "relax": "emotional", "fail": "near_failure", "social": "social_proof",
             "event": "urgency", "story": "storytelling", "before_after": "before_after", "curiosity": "curiosity",
             "satisfying": "satisfying_demo", "edu": "educational", "offline": "problem_solution",
             "combo": "level_showcase", "social_team": "social_proof"}

ADVERTISERS = {
    "Gemfall Saga (fictional)": [
        ("Can you clear this level in 5 moves? Only 2% of players can!", "Think you're smart?", "challenge", "video", "Install now"),
        ("Relax and unwind with 5,000 calm levels. Free to play.", "Your daily stress relief", "relax", "video", "Install now"),
        ("Oh no, so close! Help me finish the board.", "Almost had it...", "fail", "video", "Play game"),
        ("Join 50 million players. Free coins every day!", "The #1 match game", "social", "single_image", "Install now"),
        ("Limited time: Winter event ends Sunday. Get free boosters now!", "Winter Festival", "event", "single_image", "Play game"),
    ],
    "Tilecraft Manor (fictional)": [
        ("Help Lily renovate the old mansion. Every level unlocks a new room.", "Restore the manor", "story", "video", "Install now"),
        ("Before and after: the garden makeover you designed!", "Design your dream garden", "before_after", "carousel", "Learn more"),
        ("Match tiles, decorate rooms, discover the family secret.", "What is hidden upstairs?", "curiosity", "video", "Install now"),
        ("Oh no, the kitchen is flooding! Can you save it?", "Save the kitchen", "fail", "video", "Play game"),
    ],
    "Sortly Shelf (fictional)": [
        ("So satisfying: sort every item into the perfect spot. ASMR sorting puzzle.", "Oddly satisfying sorting", "satisfying", "video", "Install now"),
        ("Triple match 3D goods and clear the shelf. Can you beat level 100?", "Match 3D goods", "challenge", "video", "Install now"),
        ("Train your brain in minutes a day. Easy to learn, hard to master.", "Brain training, the fun way", "edu", "single_image", "Install now"),
        ("No wifi? No problem. Play offline anywhere.", "Play offline", "offline", "single_image", "Install now"),
    ],
    "Brickpop Blast (fictional)": [
        ("Huge combo! Rockets and bombs clear the whole board.", "Blast the board", "combo", "video", "Install now"),
        ("Team up with friends and climb the leaderboard.", "Better together", "social_team", "video", "Play game"),
        ("Free lives for 24 hours! Today only.", "Unlimited lives today", "event", "single_image", "Play game"),
    ],
}

VISUAL = {
    "challenge": "Gameplay capture of a nearly full board, text overlay 'only 2% can'. Finger hovers over a wrong move.",
    "fail": "Gameplay capture: player misses the last tile, timer runs out, red 'FAILED' banner.",
    "story": "3D animated character in a dusty mansion, cut to match-3 gameplay.",
    "satisfying": "Close-up 3D shelf, items snap into place with a pop sound, ASMR style.",
    "combo": "Gameplay capture with large rocket and bomb combo exploding across the board.",
}


def rows():
    n = 0
    for adv, templates in ADVERTISERS.items():
        for period_start, period_len in ((date(2026, 10, 1), 31), (date(2026, 11, 1), 30)):
            k = random.randint(3, 6) if period_start.month == 10 else random.randint(4, 7)
            for _ in range(k):
                n += 1
                t_idx = random.randrange(len(templates))
                text, head, kind, fmt, cta = templates[t_idx]
                # period shift so trend detection has something to find
                if period_start.month == 11 and adv.startswith("Gemfall") and random.random() < 0.5:
                    t_idx = 0
                    text, head, kind, fmt, cta = templates[0]
                launch = period_start + timedelta(days=random.randint(0, period_len - 1))
                ended = random.random() < 0.5
                end = launch + timedelta(days=random.randint(5, 40)) if ended else None
                media = "video" if fmt == "video" else "image"
                notes = VISUAL.get(kind) if fmt == "video" and random.random() < 0.6 else None
                yield {
                    "ad_id": f"SYN-{n:03d}", "advertiser": adv, "brand": adv, "platform": "meta",
                    "ad_url": "", "launch_date": launch.isoformat(), "end_date": end.isoformat() if end else "",
                    "status": "inactive" if ended else "active", "observation_date": "2026-11-30",
                    "market": "US", "language": "en", "ad_format": fmt, "media_type": media,
                    "video_duration_s": random.choice([15, 20, 30]) if media == "video" else "",
                    "landing_page_url": "", "ad_text": text, "headline": head, "description": "", "cta": cta,
                    "media_refs": f"syn_media_{kind}_{random.randint(1, 3)}.mp4" if media == "video" else "",
                    "visual_notes": notes or "", "first_3s_notes": "", "transcript": "",
                    "source": "synthetic_demo", "collected_at": "2026-11-30", "is_synthetic": "true",
                    "_true_hook": TRUE_HOOK[kind], "_true_group": f"{adv.split()[0]}-{t_idx}",
                }


def main():
    data = list(rows())
    # one exact duplicate (same ad id observed twice) for dedup testing
    dup = dict(data[0]); dup["observation_date"] = "2026-11-15"
    data.append(dup)
    with LABELS.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ad_id", "hook_category", "creative_group", "labeler"])
        for r in data[:-1]:
            w.writerow([r["ad_id"], r["_true_hook"], r["_true_group"], "synthetic_ground_truth"])
    for r in data:
        r.pop("_true_hook"); r.pop("_true_group")
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader(); w.writerows(data)
    print(f"wrote {len(data)} synthetic rows to {OUT}")


if __name__ == "__main__":
    main()
