"""Draw the figures of the README. Every similarity is calculated here with the language model.

Usage: python experiments/make_readme_figures.py      (needs the model, Microsoft Edge and Playwright)
"""
import html
import math
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "private-rag" / "scripts"))
import index  # noqa: E402
import model  # noqa: E402

F1 = ROOT / "examples" / "f1"
NAME = index.settings(F1)["model"]
STYLE = """*{box-sizing:border-box}body{margin:0;background:#fff;color:#262626;font:17px/1.45 "Century Gothic",CenturyGothic,"Trebuchet MS",sans-serif}
#f{padding:30px 34px}h1{font-size:25px;margin:0 0 4px}.n{color:#6b6b6b;margin:0;font-size:15.5px}b.r{color:#B3402A}b.b{color:#174A7E}"""

PAIRS = [  # the words between * are the ones that change
    ("The tyres are worn.", "Los neumáticos están gastados.", "Same idea, another language", "blue"),
    ("The driver may overtake.", "The driver may *not* overtake.", "Opposite rule", "red"),
    ("The maximum load is *24.5* tonnes.", "The maximum load is *245* tonnes.", "Ten times more", "red"),
    ("The dose is *5* mg.", "The dose is *50* mg.", "Ten times more", "red"),
    ("The tyres are worn.", "The office opens at nine.", "Another subject", "grey"),
]


def similarity(one: str, two: str) -> float:
    first, second = model.encode([one.replace("*", ""), two.replace("*", "")], NAME)
    return float(first @ second)


def bold(text: str, color: str) -> str:
    parts = html.escape(text).split("*")
    return "".join(f'<b class="{color}">{p}</b>' if n % 2 else p for n, p in enumerate(parts))


def pairs() -> str:
    colors, rows = {"blue": "#174A7E", "red": "#B3402A", "grey": "#A6A6A6"}, ""
    for one, two, kind, color in PAIRS:
        value = similarity(one, two)
        rows += (f'<div class="p"><div>{bold(one, "r")}<br>{bold(two, "r")}</div><div class="k">{kind}</div>'
                 f'<div class="t"><i style="width:{max(value, 0) * 100:.0f}%;background:{colors[color]}"></i></div>'
                 f'<div class="v" style="color:{colors[color]}">{value:.2f}</div></div>')
    return f"""<style>.p{{display:grid;grid-template-columns:350px 260px 1fr 62px;gap:18px;align-items:center;border-top:1px solid #e3e3e3;padding:13px 0}}
    .k{{color:#6b6b6b;font-size:15.5px}}.t{{height:20px;background:#f1f1f1}}.t i{{display:block;height:20px}}.v{{font-size:23px;font-weight:bold;text-align:right}}</style>
    <h1>For an embedding, ten times more load is almost the same sentence</h1><p class="n" style="margin-bottom:16px">Similarity between two sentences, from 0 to 1</p>{rows}"""


def meaning() -> str:
    """The distance to the centre is exact. The direction only separates the labels."""
    question = "What do they do if it gets wet?"
    reader = index.Reader(F1, "team")
    scores = reader.matrix @ model.encode([question], NAME)[0]
    order = [int(i) for i in scores.argsort()[::-1]]
    if index.tokens(question) and set(index.tokens(question)) & set(index.tokens(index.heading(reader.pieces[order[0]]))):
        raise SystemExit("the question and the first chunk share words")
    cx, cy, top, low = 545, 300, scores[order[0]], scores[order[-1]]
    radius = lambda s: 95 + 185 * (top - s) / (top - low)
    svg = "".join(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#ececec" stroke-width="1.5"/>' for r in (95, 157, 218, 280))
    golden, labels = math.pi * (3 - math.sqrt(5)), ""
    points = [(cx + radius(scores[i]) * math.cos(n * golden - .25), cy + radius(scores[i]) * math.sin(n * golden - .25)) for n, i in enumerate(order)]
    for n, i in enumerate(order):
        x, y = points[n]
        near = n < 3
        if near:
            svg += f'<line x1="{cx}" y1="{cy}" x2="{x}" y2="{y}" stroke="#174A7E" stroke-width="{3 if n == 0 else 1.3}"/>'
        svg += f'<circle cx="{x}" cy="{y}" r="{9 if near else 5}" fill="{"#174A7E" if near else "#BDBDBD"}"/>'
        side, dx = ("start", 14) if x >= cx else ("end", -14)
        end = x + dx + math.copysign(9 * len(reader.pieces[i]["place"]), dx)
        covers = any(min(x + dx, end) < a < max(x + dx, end) and abs(b - y) < 15 for a, b in points)
        if near or n < 12 and not covers:
            text = html.escape(reader.pieces[i]["place"]) + (f"  {scores[i]:.2f}" if near else "")
            labels += (f'<text x="{x + dx}" y="{y + 5}" text-anchor="{side}" paint-order="stroke" stroke="#fff" stroke-width="7" font-size="{17 if near else 13.5}" '
                       f'font-weight="{"bold" if near else "normal"}" fill="{"#174A7E" if near else "#8a8a8a"}">{text}</text>')
    svg += labels + (f'<rect x="{cx - 52}" y="{cy - 19}" width="104" height="38" rx="19" fill="#174A7E"/>'
                     f'<text x="{cx}" y="{cy + 6}" text-anchor="middle" font-size="16" font-weight="bold" fill="#fff">Question</text>')
    return (f'<h1>The nearest text is about rain, and the question does not say "rain"</h1>'
            f'<p class="n">Question: <b style="color:#262626">{question}</b> Each point is a part of a document. The closer it is, the more similar its meaning.</p>'
            f'<svg width="1090" height="595" viewBox="0 0 1090 595">{svg}</svg>')


def answer() -> str:
    """The real answer of a language model that received the three parts found."""
    sheet = '<div class="d"><b>{}</b><i></i><i></i><i style="width:60%"></i></div>'
    files = "".join(sheet.format(x) for x in ("race-plan.md", "tyre-report.md", "race-rules-2025.md"))
    return f"""<style>.g{{display:grid;grid-template-columns:215px 46px 1fr;gap:26px;align-items:center;margin-top:6px}}.d{{border:1.5px solid #bdbdbd;border-radius:6px;padding:11px 14px;margin:9px 0;font-size:15px}}
    .d i{{display:block;height:4px;background:#e0e0e0;margin-top:8px}}.a{{font-size:46px;color:#174A7E;text-align:center}}.q{{background:#f1f1f1;border-radius:18px 18px 4px 18px;padding:13px 20px;margin-left:auto;width:fit-content;font-size:19px}}
    .s{{background:#174A7E;color:#fff;border-radius:18px 18px 18px 4px;padding:18px 22px;margin-top:16px;font-size:20px;max-width:680px}}.c{{color:#174A7E;font-size:16px;margin-top:10px}}</style>
    <div class="g"><div>{files}</div><div class="a">&rarr;</div><div><div class="q">What do they do if it gets wet?</div>
    <div class="s">The team changes to intermediate tyres when the lap time becomes 7 seconds slower than the dry reference [1].</div>
    <div class="c"><b>[1]</b> race-plan.md, section Rain</div></div></div>"""


def main():
    with sync_playwright() as p:
        page = p.chromium.launch(channel="msedge").new_page(viewport={"width": 1160, "height": 800}, device_scale_factor=2)
        for name, content in (("answer", answer()), ("meaning", meaning()), ("numbers", pairs())):
            page.set_content(f'<meta charset="utf-8"><style>{STYLE}</style><div id="f">{content}</div>')
            page.locator("#f").screenshot(path=str(ROOT / "images" / f"{name}.png"))


if __name__ == "__main__":
    main()
