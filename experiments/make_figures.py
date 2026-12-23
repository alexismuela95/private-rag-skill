"""Draw the figures. The numbers come from the example and from filtered_index.csv.

Usage: python experiments/make_figures.py
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills" / "private-rag" / "scripts"))

import check
import index

F1 = ROOT / "examples" / "f1"
BLUE, INK, GREY, SOFT, RED = "#174A7E", "#2B2B2B", "#6F6F6F", "#8FA6BF", "#B3402A"
plt.rcParams["font.family"] = ["Century Gothic", "Arial", "DejaVu Sans"]


def canvas(width, height):
    fig = plt.figure(figsize=(width / 100, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(ROOT / "images" / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body, fill="white", edge="#A6A6A6", color=INK, soft=GREY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", fc=fill, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2 - 11, title, ha="center", va="center", fontsize=13, weight="bold", color=color)
    ax.text(x + w / 2, y + h / 2 + 14, body, ha="center", va="center", fontsize=10.5, color=soft)


def arrow(ax, x1, y1, x2, y2, color=GREY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color, shrinkA=0, shrinkB=0))


def title(ax, text, note=""):
    ax.text(30, 36, text, fontsize=16, weight="bold", color=INK, va="center")
    ax.text(30, 66, note, fontsize=11.5, color=GREY, va="center")


def how_it_works():
    levels = index.settings(F1)["levels"]
    counts = {x: len(index.read_index(F1, x)[0]) for x in levels}
    subject = {"public": "regulations", "team": "race strategy", "engineer": "car set-up"}
    fig, ax = canvas(1100, 465)
    title(ax, "A reader of the team never opens the car set-up")
    for x, name in ((30, "Documents"), (330, "Index"), (630, "Search"), (890, "Result")):
        ax.text(x, 92, name, fontsize=13, weight="bold", color=BLUE, va="center")
    for i, level in enumerate(levels):
        y, open_ = 118 + i * 118, level != "engineer"
        box(ax, 30, y, 210, 84, level.capitalize(), subject[level])
        arrow(ax, 246, y + 42, 324, y + 42)
        box(ax, 330, y, 210, 84, f"{counts[level]} chunks", "separate index", BLUE if open_ else "#F3F3F3",
            BLUE if open_ else "#BDBDBD", "white" if open_ else GREY, "white" if open_ else GREY)
        if open_:
            arrow(ax, 546, y + 42, 624, 219 if level == "public" else 236, BLUE)
    ax.text(556, 118 + 2 * 118 + 42, "Not opened", fontsize=12.5, color=RED, va="center")
    box(ax, 630, 178, 190, 100, "Two methods", "words and meaning")
    arrow(ax, 826, 228, 884, 228)
    box(ax, 890, 178, 180, 100, "Chunks", "with their source")
    save(fig, "how-it-works")


def two_layers():
    """The same section of a document, as text and as a number."""
    reader = index.Reader(F1, "engineer")
    wings = next(p for p in reader.pieces if p["id"] == "car-setup.md#Wings")
    values = [f for f in reader.facts if f["source"].startswith("car-setup.md")]
    fig, ax = canvas(1100, 470)
    title(ax, "The text explains, and the table gives the exact number")

    def panel(y, name, note, height):
        ax.text(300, y - 18, name, fontsize=13, weight="bold", color=BLUE, va="center")
        ax.text(720, y - 18, note, fontsize=11, color=GREY, va="center", ha="right")
        ax.add_patch(FancyBboxPatch((300, y), 420, height, boxstyle="round,pad=0,rounding_size=7", fc="white", ec=BLUE, lw=1.3))

    box(ax, 30, 200, 190, 100, "Document", "car-setup.md")
    arrow(ax, 226, 236, 294, 170)
    arrow(ax, 226, 266, 294, 340)
    panel(118, "Text", "search by meaning and words", 100)
    ax.text(318, 146, wings["place"], fontsize=12, weight="bold", color=INK, va="center")
    ax.text(318, 182, wings["text"].split(". ")[0] + ".\nThe car is slower on the straight...", fontsize=10.5, color=GREY, va="center", linespacing=1.6)
    panel(282, "Table of values", "exact query, file or PostgreSQL", 142)
    for x, name in ((318, "name"), (450, "item"), (590, "value"), (645, "unit")):
        ax.text(x, 304, name, fontsize=10.5, color=GREY, va="center")
    for n, f in enumerate(values):
        y, hit = 334 + n * 32, f["source"] == wings["id"]
        for x, key in ((318, "name"), (450, "item"), (590, "value"), (645, "unit")):
            ax.text(x, y, f[key], fontsize=11, color=BLUE if hit else INK, weight="bold" if hit else "normal", va="center")
    arrow(ax, 726, 170, 794, 236, BLUE)
    arrow(ax, 726, 340, 794, 266, BLUE)
    box(ax, 800, 178, 270, 144, "Language model", "", BLUE, BLUE, "white", "white")
    ax.text(935, 272, "receives the chunk and\n24.5 degrees, with the source", ha="center", va="center", fontsize=10.5, color="white", linespacing=1.6)
    save(fig, "text-and-numbers")


def search_results():
    """One square for each question."""
    rows = check.quality(F1)
    kinds = (("meaning", "Different words"), ("spanish", "In Spanish"), ("code", "Codes"))
    fig, ax = canvas(1100, 375)
    title(ax, "Together, the two methods find the codes and the questions in Spanish",
          f"Each square is one of the {len(rows)} questions. Blue: the right chunk is among the first three results.")
    for i, (key, label) in enumerate((("words", "By words"), ("meaning", "By meaning"), ("both", "Both together"))):
        y, x = 150 + i * 74, 190
        ax.text(30, y + 14, label, va="center", fontsize=13.5, color=INK, weight="bold" if key == "both" else "normal")
        for kind, name in kinds:
            group = sorted((r[key] or 99) > 3 for r in rows if r["kind"] == kind)
            if i == 0:
                ax.text(x, 118, name, fontsize=12.5, weight="bold", color=BLUE, va="center")
            for n, missed in enumerate(group):
                ax.add_patch(plt.Rectangle((x + n * 27, y), 23, 28, fc="#E3E3E3" if missed else BLUE, lw=0))
            ax.text(x, y + 43, f"{group.count(False)} of {len(group)}", fontsize=11, color=GREY, va="center")
            x += len(group) * 27 + 42
        total = sum((r[key] or 99) <= 3 for r in rows)
        ax.text(1035, y + 14, str(total), fontsize=21, weight="bold", color=INK, va="center", ha="center")
    ax.text(1035, 118, "Total", fontsize=12.5, weight="bold", color=BLUE, va="center", ha="center")
    save(fig, "search-results")


def embeddings():
    """The real vectors of one question and of the chunks that are nearest to it."""
    question = "¿A qué velocidad se puede circular por los boxes?"
    rows = check.questions(F1)
    vector = check.question_vectors(F1, rows)[[r["question"] for r in rows].index(question)]
    reader = index.Reader(F1, "public")
    scores = reader.matrix @ vector
    order = scores.argsort()[::-1]
    best = order[0]
    if reader.by_words(question).get(int(best)):
        raise SystemExit("the question and the chunk share words, so the title is not true")
    fig, ax = canvas(1100, 560)
    title(ax, "A question in Spanish finds a rule in English without sharing any word",
          "Real vectors of the example. Each thin line is one of the 768 numbers: the darker, the higher.")

    def row(y, step, name, text, values, color):
        ax.text(30, y, step, fontsize=12.5, weight="bold", color=BLUE, va="center")
        ax.text(30, y + 32, name, fontsize=12.5, weight="bold", color=color, va="center")
        ax.text(30, y + 58, text, fontsize=11, color=GREY, va="center")
        ax.text(560, y, "Embedding", fontsize=12.5, weight="bold", color=BLUE, va="center")
        ax.imshow(values[None, :], extent=(560, 1070, y + 64, y + 24), aspect="auto", cmap="Blues", vmin=-.08, vmax=.08)

    row(112, "Question", question, "What is the speed limit in the pit lane?", vector, INK)
    row(222, "Chunk", reader.pieces[best]["place"], "Article 34.7. The limit is 80 km/h during the whole competition...", reader.matrix[best], INK)
    ax.text(30, 336, "Similarity between the question and each chunk", fontsize=12.5, weight="bold", color=BLUE, va="center")
    for n, i in enumerate(order[:5]):
        y, first = 372 + n * 34, n == 0
        ax.text(290, y, reader.pieces[i]["place"], ha="right", fontsize=12, va="center", color=INK, weight="bold" if first else "normal")
        ax.barh(y, scores[i] * 1200, 22, left=308, color=BLUE if first else "#C9D6E4")
        ax.text(318 + scores[i] * 1200, y, f"{scores[i]:.2f}", fontsize=12, va="center", color=INK, weight="bold" if first else "normal")
    ax.set(xlim=(0, 1100), ylim=(560, 0))
    save(fig, "embeddings")


def vector_index():
    with (ROOT / "experiments" / "filtered_index.csv").open(encoding="utf-8", newline="") as file:
        rows = [(row["mode"], float(row["average"])) for row in csv.DictReader(file)]
    fig, ax = canvas(1000, 310)
    title(ax, "The fast index hides results from a reader with few permissions",
          "Average results received when 10 are requested. 20,000 random vectors, 1 % visible to the reader, 40 searches.")
    for i, (name, average) in enumerate(rows):
        y, low = 124 + i * 62, average < 9
        ax.text(330, y, name, ha="right", va="center", fontsize=12.5, color=RED if low else INK, weight="bold" if low else "normal")
        ax.barh(y, average * 52, 34, left=348, color=RED if low else SOFT)
        ax.text(348 + average * 52 + 10, y, f"{average:.1f}", va="center", fontsize=14, weight="bold", color=RED if low else INK)
    save(fig, "vector-index")


if __name__ == "__main__":
    how_it_works()
    embeddings()
    two_layers()
    search_results()
    vector_index()
