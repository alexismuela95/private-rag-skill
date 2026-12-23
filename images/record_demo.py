"""Record the demo page as an animation for the README. It needs Microsoft Edge, Playwright and Pillow.

Usage: python images/record_demo.py      (writes images/demo.gif)
"""
import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    frames, times = [], []

    def photo(page, duration):
        page.wait_for_timeout(150)
        frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB").resize((950, 717), Image.LANCZOS))
        times.append(duration)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1140, "height": 808}, device_scale_factor=2)
        page.goto((ROOT / "demo" / "index.html").as_uri())
        page.wait_for_timeout(400)
        photo(page, 3500)
        page.click("button[data-level=public]")
        photo(page, 3500)
        for n in range(1, 7):  # the reader without permission writes the secret code
            page.fill("#own", "CONDOR"[:n])
            photo(page, 180)
        times[-1] = 2600
        page.click("button[data-level=team]")
        photo(page, 3200)
        browser.close()
    palette = frames[1].quantize(128, method=Image.Quantize.FASTOCTREE)
    small = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    small[0].save(ROOT / "images" / "demo.gif", save_all=True, append_images=small[1:], duration=times, loop=0, optimize=True)


if __name__ == "__main__":
    main()
