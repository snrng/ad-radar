"""Generate placeholder media for the SYNTHETIC demo so the format-routing and
frame-extraction path can be demonstrated end to end. The clips are plain
colour cards with text, made by ffmpeg, for fictional advertisers only."""
import csv
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
OUT = HERE / "demo_media"
OUT.mkdir(exist_ok=True)
COLORS = ["navy", "darkgreen", "maroon", "indigo", "teal"]


def video(name, lines, color):
    vf = ",".join(
        f"drawtext=text='{l}':fontcolor=white:fontsize=34:x=(w-text_w)/2:y=280:enable='between(t,{i*2},{i*2+2})'"
        for i, l in enumerate(lines))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=360x640:d=8:r=10",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=8", "-shortest", "-vf", vf, "-y", str(OUT / name)], check=True)


def main():
    rows = list(csv.DictReader((HERE / "demo_synthetic_ads.csv").open(encoding="utf-8")))
    done = set()
    for i, r in enumerate(rows):
        ref = r["media_refs"]
        if not ref or ref in done:
            continue
        done.add(ref)
        head = r["headline"].replace("'", "").replace(":", "")[:22]
        video(ref, ["SYNTHETIC DEMO", head, "Install now", "(fictional)"], COLORS[i % len(COLORS)])
        (OUT / ref).with_suffix(".txt").write_text(f"Voiceover (synthetic): {r['ad_text']}", encoding="utf-8")
    print(f"wrote {len(done)} demo clips to {OUT}")


if __name__ == "__main__":
    main()
