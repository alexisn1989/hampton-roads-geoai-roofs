"""Assemble web/.screenshots/f*.png (from scripts/viewer_check.js) into docs/viewer.gif."""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
shots = sorted((ROOT / "web" / ".screenshots").glob("f*.png"))
if not shots:
    raise SystemExit("run scripts/viewer_check.js first")
frames = [Image.open(s).convert("RGB").resize((880, 523), Image.LANCZOS) for s in shots]
frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
out = ROOT / "docs" / "viewer.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], duration=650, loop=0, optimize=True)
Image.open(shots[2]).save(ROOT / "docs" / "viewer.png", optimize=True)
print(out, round(out.stat().st_size / 1e6, 2), "MB,", len(frames), "frames")
