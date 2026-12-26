"""Render the silent input-to-output demo from saved ranking artifacts.

The video is an archived-results replay: it reads manifests, rankings and
saved gold-page images from ``docs/``. It does not run OCR or model inference.
Requires Pillow and either ffmpeg (recommended, H.264) or OpenCV (fallback).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs" / "results"
ASSETS = ROOT / "docs" / "assets"

W, H, FPS = 1280, 720, 24
BG = "#101c2c"
PANEL = "#16283d"
PANEL_ALT = "#1b3049"
BORDER = "#2a4160"
TEXT = "#e8eef6"
MUTED = "#93aecb"
TEAL = "#3cd9b3"
AMBER = "#f2b84b"
RED = "#f06d6d"
WHITE = "#ffffff"

FONT_CANDIDATES = {
    False: [
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    True: [
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
}
_FONTS: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _FONTS:
        for candidate in FONT_CANDIDATES[bold]:
            if Path(candidate).exists():
                _FONTS[key] = ImageFont.truetype(candidate, size)
                break
        else:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def wrap_text(draw: ImageDraw.ImageDraw, text: str, face: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=face) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = PANEL,
          outline: str = BORDER, radius: int = 18, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def header(draw: ImageDraw.ImageDraw, title: str, subtitle: str | None = None) -> None:
    draw.rectangle((0, 0, W, 8), fill=TEAL)
    draw.text((55, 28), title, font=font(34, True), fill=WHITE)
    if subtitle:
        draw.text((57, 72), subtitle, font=font(18), fill=MUTED)


def footer(draw: ImageDraw.ImageDraw, scene: int, total: int) -> None:
    draw.line((55, 674, W - 55, 674), fill=BORDER, width=1)
    draw.text((55, 684), "ARCHIVED-RESULTS REPLAY  |  NO LIVE MODEL INFERENCE  |  CS419 SEMINAR - STACK OVERFLOW",
              font=font(15), fill=MUTED)
    label = f"{scene}/{total}"
    tw = draw.textlength(label, font=font(15, True))
    draw.text((W - 55 - tw, 684), label, font=font(15, True), fill=TEAL)


def paste_fit(canvas: Image.Image, path: Path, box: tuple[int, int, int, int],
              border: str = BORDER, pad: int = 3) -> tuple[int, int, int, int]:
    """Paste an image contained inside box; return the pasted rectangle."""
    im = Image.open(path).convert("RGB")
    tw, th = box[2], box[3]
    im.thumbnail((tw, th), Image.LANCZOS)
    x = box[0] + (tw - im.width) // 2
    y = box[1] + (th - im.height) // 2
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x - pad, y - pad, x + im.width + pad - 1, y + im.height + pad - 1),
                   fill=WHITE, outline=border, width=2)
    canvas.paste(im, (x, y))
    return x, y, im.width, im.height


def load_case(task: str, manifest_name: str, qid: str) -> dict:
    manifest = json.loads((DATA / manifest_name).read_text(encoding="utf-8"))
    query = next(q for q in manifest["queries"] if q["query_id"] == qid)
    gold = query["gold_page_id"]
    result = {
        "task": task,
        "query_id": qid,
        "query": query["query"],
        "gold_id": gold,
        "gold_suffix": gold.rsplit("_", 1)[-1],
        "pool_size": len(manifest["candidate_pool"]),
        "systems": {},
    }
    for system in ("bm25", "bm25_chunk", "colpali"):
        ranking = json.loads(
            (DATA / f"rankings_{system}_paper_{task}.json").read_text(encoding="utf-8")
        )[qid]
        gold_rank = next(i + 1 for i, row in enumerate(ranking) if row["page_id"] == gold)
        top5 = [
            {
                "rank": i + 1,
                "suffix": row["page_id"].rsplit("_", 1)[-1],
                "page_id": row["page_id"],
                "score": row["score"],
                "is_gold": row["page_id"] == gold,
            }
            for i, row in enumerate(ranking[:5])
        ]
        result["systems"][system] = {"gold_rank": gold_rank, "top5": top5}
    return result


def draw_query_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], label: str,
                   query: str, t: float, type_start: float, type_end: float,
                   face_size: int = 28, label_color: str = TEAL,
                   footer_line: str | None = None) -> None:
    x, y, w, h = box
    panel(draw, box, fill=PANEL)
    draw.text((x + 30, y + 22), label, font=font(16, True), fill=label_color)
    progress = clamp((t - type_start) / max(0.001, type_end - type_start))
    shown = query[: int(round(len(query) * progress))] if progress > 0 else ""
    face = font(face_size)
    lines = wrap_text(draw, shown, face, w - 60)
    line_h = int(face_size * 1.38)
    text_y = y + 58
    for i, line in enumerate(lines[:5]):
        draw.text((x + 30, text_y + i * line_h), line, font=face, fill=TEXT)
    if progress < 1.0:
        last_line = lines[-1] if lines else ""
        last_width = draw.textlength(last_line, font=face)
        cursor_x = x + 30 + last_width + 2
        cursor_y = text_y + (len(lines) - 1) * line_h if lines else text_y
        if int(t * 3) % 2 == 0:
            draw.rectangle((cursor_x, cursor_y + 4, cursor_x + 3, cursor_y + face_size + 4), fill=TEAL)
    elif type_end > 0:
        # steady cursor after typing finishes
        last_line = lines[-1] if lines else ""
        last_width = draw.textlength(last_line, font=face)
        cursor_x = x + 30 + last_width + 2
        cursor_y = text_y + (len(lines) - 1) * line_h
        if int(t * 2) % 2 == 0:
            draw.rectangle((cursor_x, cursor_y + 4, cursor_x + 3, cursor_y + face_size + 4), fill=TEAL)
    if footer_line:
        draw.text((x + 30, y + h - 38), footer_line, font=font(18), fill=MUTED)


def draw_page_icons(draw: ImageDraw.ImageDraw, area: tuple[int, int, int, int], count: int = 15) -> None:
    x, y, w, h = area
    cols = 5
    rows = (count + cols - 1) // cols
    gap = 14
    cw = (w - gap * (cols - 1)) // cols
    ch = (h - gap * (rows - 1)) // rows
    for i in range(count):
        r, c = divmod(i, cols)
        cx = x + c * (cw + gap)
        cy = y + r * (ch + gap)
        draw.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=5, fill="#dce7f2", outline="#8fa6bd", width=1)
        line_color = "#7f97b0"
        draw.line((cx + 9, cy + 12, cx + cw - 9, cy + 12), fill=line_color, width=3)
        for k in range(2, 7):
            yy = cy + 12 + k * max(5, (ch - 24) // 7)
            if yy < cy + ch - 7:
                width = (cw - 18) if k % 3 else (cw - 28)
                draw.line((cx + 9, yy, cx + 9 + width, yy), fill=line_color, width=2)


def scene_title(t: float, scene: int, total: int) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, W, 8), fill=TEAL)
    draw.text((80, 180), "CS419 SEMINAR  |  STACK OVERFLOW", font=font(20, True), fill=TEAL)
    draw.text((80, 230), "ColPali: what goes in,", font=font(62, True), fill=WHITE)
    draw.text((80, 310), "what comes out?", font=font(62, True), fill=WHITE)
    draw.text((80, 420), "A silent input -> output demo of page retrieval", font=font(28), fill=TEXT)
    draw.text((80, 465), "Built from the team's saved rankings and labelled pages - no live inference.",
              font=font(22), fill=MUTED)
    panel(draw, (80, 540, 760, 610), fill=PANEL, outline=BORDER)
    draw.text((105, 558), "INPUT: text query + page images      OUTPUT: ranked page list",
              font=font(22, True), fill=TEAL)
    footer(draw, scene, total)
    return im


def scene_idea(t: float, scene: int, total: int) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, "The idea: retrieval, not answer generation",
           "Two inputs, one ranked page list - the answer itself is a separate reading step.")
    boxes = [
        ("INPUT", TEAL, [
            "1 text query",
            "+ page-image corpus",
            "(972 pages in this example)",
        ]),
        ("SYSTEM", AMBER, [
            "Offline: encode page images",
            "Online: encode the query",
            "MaxSim scores every page",
        ]),
        ("OUTPUT", TEAL, [
            "Ranked page list",
            "page IDs + scores (top-k)",
            "not a generated answer",
        ]),
    ]
    bx = [55, 475, 895]
    bw, by, bh = 330, 175, 300
    for i, (label, color, lines) in enumerate(boxes):
        panel(draw, (bx[i], by, bx[i] + bw, by + bh), fill=PANEL)
        draw.text((bx[i] + 24, by + 22), label, font=font(18, True), fill=color)
        draw.line((bx[i] + 24, by + 52, bx[i] + bw - 24, by + 52), fill=BORDER, width=1)
        draw.text((bx[i] + 24, by + 76), lines[0], font=font(25, True), fill=WHITE)
        for j, line in enumerate(lines[1:]):
            draw.text((bx[i] + 24, by + 130 + j * 42), line, font=font(21), fill=TEXT if j != 2 else MUTED)
    for x0 in (395, 815):
        draw.line((x0, by + bh // 2, x0 + 52, by + bh // 2), fill=TEAL, width=4)
        draw.polygon([(x0 + 52, by + bh // 2), (x0 + 38, by + bh // 2 - 10),
                      (x0 + 38, by + bh // 2 + 10)], fill=TEAL)
    panel(draw, (55, 520, W - 55, 610), fill="#17362f", outline="#2f7f69")
    draw.text((80, 540), "Key distinction: ColPali returns WHICH pages to read, not the answer.",
              font=font(26, True), fill=TEAL)
    draw.text((80, 578), "The BM25 baseline instead needs OCR text extracted from each page first.",
              font=font(21), fill=TEXT)
    footer(draw, scene, total)
    return im


TASK_LABEL = {"government_reports": "Government reports", "energy": "Energy"}


def scene_input_gov(t: float, scene: int, total: int, gov: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, f"Example 1 - input ({TASK_LABEL[gov['task']]}, {gov['pool_size']} pages)")
    draw_query_box(draw, (55, 145, 630, 420), "TEXT INPUT  |  one question",
                   gov["query"], t, 0.6, 4.2, face_size=29,
                   footer_line=f"Task pool: {gov['pool_size']} candidate page images  |  100 queries")
    panel(draw, (715, 145, W - 55, 565), fill=PANEL)
    draw.text((740, 168), "CORPUS INPUT  |  page images", font=font(16, True), fill=TEAL)
    draw_page_icons(draw, (742, 205, 480, 280), count=15)
    draw.text((740, 500), "Each candidate is one page image.",
              font=font(22, True), fill=TEXT)
    draw.text((740, 532), "ColPali reads images directly; OCR is only the BM25 baseline input.",
              font=font(18), fill=MUTED)
    draw.text((55, 605), "What goes in: a text question + the collection of page images.",
              font=font(27, True), fill=WHITE)
    footer(draw, scene, total)
    return im


def draw_top5(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str,
              top5: list[dict], t: float, gold_highlight: bool, pool_size: int) -> None:
    x, y, w, h = box
    panel(draw, box, fill=PANEL)
    draw.text((x + 26, y + 20), title, font=font(21, True), fill=WHITE)
    draw.text((x + 26, y + 50), f"top 5 of {pool_size} candidate pages",
              font=font(16), fill=MUTED)
    row_y = y + 88
    row_h = 48
    for i, row in enumerate(top5):
        appear = t - (0.5 + i * 0.30)
        if appear <= 0:
            continue
        highlight = gold_highlight and row["is_gold"]
        fill = "#173b32" if highlight else PANEL_ALT
        outline = TEAL if highlight else BORDER
        draw.rounded_rectangle((x + 22, row_y + i * row_h, x + w - 22, row_y + i * row_h + 38),
                               radius=8, fill=fill, outline=outline, width=1)
        rank_text = f"#{row['rank']}"
        draw.text((x + 36, row_y + i * row_h + 7), rank_text, font=font(20, True),
                  fill=TEAL if highlight else MUTED)
        draw.text((x + 86, row_y + i * row_h + 8), f"...{row['suffix']}", font=font(20),
                  fill=WHITE if highlight else TEXT)
        score = f"{row['score']:.2f}"
        sw = draw.textlength(score, font=font(20, True))
        draw.text((x + w - 36 - sw, row_y + i * row_h + 7), score, font=font(20, True), fill=TEXT)
        if highlight:
            tag = "labelled gold page"
            tw = draw.textlength(tag, font=font(16, True))
            draw.text((x + w - 36 - tw, row_y + i * row_h + 42), tag, font=font(16, True), fill=TEAL)


def scene_output_gov(t: float, scene: int, total: int, gov: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, f"Example 1 - output ({TASK_LABEL[gov['task']]})")
    panel(draw, (55, 100, W - 55, 168), fill=PANEL_ALT, outline=BORDER)
    draw.text((78, 112), "QUERY", font=font(14, True), fill=TEAL)
    query_lines = wrap_text(draw, gov["query"], font(20), W - 165)
    for i, line in enumerate(query_lines[:2]):
        draw.text((78, 132 + i * 24), line, font=font(20), fill=TEXT)
    colpali = gov["systems"]["colpali"]
    draw_top5(draw, (55, 195, 610, 555), "ColPali v1.3 - returned ranking",
              colpali["top5"], t, gold_highlight=True, pool_size=gov["pool_size"])
    draw.text((55, 570), "Rows are the actual saved top-5 pages and MaxSim scores.",
              font=font(16), fill=MUTED)
    panel(draw, (690, 195, W - 55, 555), fill=PANEL)
    rect = paste_fit(im, ASSETS / "re07_gov010_gold.jpg", (715, 220, 220, 310))
    draw = ImageDraw.Draw(im)
    tx = rect[0] + rect[2] + 28
    draw.text((tx, 225), "Retrieved page", font=font(18, True), fill=MUTED)
    draw.text((tx, 252), f"...{gov['gold_suffix']}", font=font(30, True), fill=WHITE)
    draw.rounded_rectangle((tx, 300, tx + 185, 342), radius=8, fill="#173b32", outline=TEAL)
    draw.text((tx + 14, 310), "rank #1", font=font(21, True), fill=TEAL)
    draw.text((tx, 365), "Gold-page rank", font=font(17, True), fill=MUTED)
    draw.text((tx, 394), "ColPali: 1", font=font(21, True), fill=TEAL)
    draw.text((tx, 426), f"BM25: {gov['systems']['bm25']['gold_rank']} / {gov['pool_size']}",
              font=font(21), fill=TEXT)
    draw.text((tx, 462), "OCR: 0 tokens", font=font(19), fill=AMBER)
    draw.text((tx, 498), "Visible heading missed by OCR,", font=font(15), fill=MUTED)
    draw.text((tx, 518), "found directly from the page image.", font=font(15), fill=MUTED)
    draw.text((55, 595), "Output = a ranked list of page images.", font=font(25, True), fill=WHITE)
    draw.text((55, 630), "It does not write the final answer; a separate reading step is needed.",
              font=font(21), fill=MUTED)
    footer(draw, scene, total)
    return im


def scene_input_energy(t: float, scene: int, total: int, energy: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, f"Example 2 - input ({TASK_LABEL[energy['task']]}, {energy['pool_size']} pages)",
           "Same input type, harder page: a sideways table that Tesseract reads badly.")
    draw_query_box(draw, (180, 165, 920, 355), "TEXT INPUT  |  one question",
                   energy["query"], t, 0.5, 3.0, face_size=34,
                   footer_line=f"Task pool: {energy['pool_size']} candidate page images  |  100 queries")
    panel(draw, (180, 550, 1100, 625), fill=PANEL_ALT, outline=BORDER)
    draw.text((205, 568), "Question for this example:", font=font(17, True), fill=TEAL)
    draw.text((205, 592), "Can a retriever find the right page when the answer is in a table?",
              font=font(21), fill=TEXT)
    footer(draw, scene, total)
    return im


def scene_output_energy(t: float, scene: int, total: int, energy: dict) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, f"Example 2 - output ({TASK_LABEL[energy['task']]}): all systems miss top 5")
    panel(draw, (55, 100, W - 55, 168), fill=PANEL_ALT, outline=BORDER)
    draw.text((78, 112), "QUERY", font=font(14, True), fill=TEAL)
    draw.text((78, 134), energy["query"], font=font(21), fill=TEXT)
    colpali = energy["systems"]["colpali"]
    draw_top5(draw, (55, 195, 610, 555), "ColPali v1.3 - returned ranking",
              colpali["top5"], t, gold_highlight=False, pool_size=energy["pool_size"])
    draw.text((55, 570), f"Labelled page ...{energy['gold_suffix']} is NOT in this top 5.",
              font=font(17, True), fill=AMBER)
    panel(draw, (690, 195, W - 55, 555), fill=PANEL)
    rect = paste_fit(im, ASSETS / "re07_q008_gold.jpg", (712, 215, 205, 320))
    draw = ImageDraw.Draw(im)
    tx = rect[0] + rect[2] + 22
    draw.text((tx, 225), "Labelled page", font=font(17), fill=MUTED)
    draw.text((tx, 250), f"...{energy['gold_suffix']}", font=font(27, True), fill=WHITE)
    draw.text((tx, 292), "Gold-page rank", font=font(16, True), fill=MUTED)
    ranks = [
        ("ColPali", colpali["gold_rank"]),
        ("BM25 page", energy["systems"]["bm25"]["gold_rank"]),
        ("BM25 chunks", energy["systems"]["bm25_chunk"]["gold_rank"]),
    ]
    for i, (name, rank) in enumerate(ranks):
        yy = 322 + i * 34
        draw.text((tx, yy), name, font=font(18), fill=TEXT)
        rtxt = f"{rank} / {energy['pool_size']}"
        rw = draw.textlength(rtxt, font=font(19, True))
        draw.text((tx + 205 - rw, yy - 1), rtxt, font=font(19, True),
                  fill=TEAL if name == "ColPali" else AMBER)
    draw.text((tx, 440), "All outside top 5", font=font(19, True), fill=RED)
    draw.text((tx, 470), "-> nDCG@5 = 0 for this query.", font=font(17), fill=TEXT)
    draw.text((tx, 505), "Sideways table; OCR is garbled.", font=font(15), fill=MUTED)
    draw.text((55, 595), "The output still looks plausible: a ranked list with scores.",
              font=font(23, True), fill=WHITE)
    draw.text((55, 630), "But the labelled page is missing at the cutoff - a better rank is still a miss here.",
              font=font(19), fill=MUTED)
    footer(draw, scene, total)
    return im


def scene_summary(t: float, scene: int, total: int) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    header(draw, "What the demo clarifies",
           "Input and output stay the same across all four ViDoRe tasks.")
    cards = [
        ("INPUT", TEAL, "1 text query + page images",
         "ColPali consumes page images directly; OCR text is only used by BM25."),
        ("OUTPUT", TEAL, "Ranked list of pages",
         "Top-k page IDs and scores - not a generated answer."),
        ("QUALITY", AMBER, "96.3 vs 88.5 macro nDCG@5",
         "ColPali vs whole-page BM25 across 4 tasks; AI task is a near tie (96.6 vs 96.1)."),
        ("COST", AMBER, "257.5 KiB per page",
         "ColPali index is much larger; queries ~34-37 ms in the measured runs."),
    ]
    positions = [(55, 145, 610, 360), (670, 145, 1225, 360),
                 (55, 385, 610, 600), (670, 385, 1225, 600)]
    for (label, color, headline, body), box in zip(cards, positions):
        x0, y0, x1, y1 = box
        panel(draw, box, fill=PANEL)
        draw.text((x0 + 24, y0 + 20), label, font=font(16, True), fill=color)
        draw.text((x0 + 24, y0 + 52), headline, font=font(25, True), fill=WHITE)
        lines = wrap_text(draw, body, font(18), x1 - x0 - 48)
        for i, line in enumerate(lines[:3]):
            draw.text((x0 + 24, y0 + 100 + i * 27), line, font=font(18), fill=MUTED)
    draw.text((55, 625), "Evidence: saved manifests, full rankings and metrics in docs/results/.",
              font=font(18), fill=TEXT)
    footer(draw, scene, total)
    return im


def find_ffmpeg(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit
    in_path = shutil.which("ffmpeg")
    if in_path:
        return in_path
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "output/submission/cs419_colpali/demo.mp4"))
    parser.add_argument("--ffmpeg", default=None, help="path to ffmpeg; otherwise PATH/imageio-ffmpeg")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    gov = load_case("government_reports", "manifests/government_reports_manifest.json", "gov010")
    energy = load_case("energy", "evaluation_manifest.json", "pe038")

    scenes = [
        ("Title", 6.0, lambda t, i, n: scene_title(t, i, n)),
        ("Idea", 12.0, lambda t, i, n: scene_idea(t, i, n)),
        ("Input: gov010", 10.0, lambda t, i, n: scene_input_gov(t, i, n, gov)),
        ("Output: gov010", 16.0, lambda t, i, n: scene_output_gov(t, i, n, gov)),
        ("Input: pe038", 8.0, lambda t, i, n: scene_input_energy(t, i, n, energy)),
        ("Output: pe038", 17.0, lambda t, i, n: scene_output_energy(t, i, n, energy)),
        ("Summary", 13.0, lambda t, i, n: scene_summary(t, i, n)),
    ]
    total = len(scenes)
    ffmpeg = find_ffmpeg(args.ffmpeg)

    if ffmpeg:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for idx, (name, duration, render) in enumerate(scenes, 1):
                print(f"[{idx}/{total}] {name} ({duration:.0f}s)", flush=True)
                frames = int(round(duration * FPS))
                for frame_idx in range(frames):
                    t = frame_idx / FPS
                    proc.stdin.write(render(t, idx, total).tobytes())
        finally:
            proc.stdin.close()
            code = proc.wait()
        if code != 0:
            raise SystemExit(f"ffmpeg failed with exit code {code}")
    else:
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except Exception as exc:
            raise SystemExit("ffmpeg or OpenCV is required to encode the video") from exc
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not writer.isOpened():
            raise SystemExit("Could not open OpenCV video writer")
        for idx, (name, duration, render) in enumerate(scenes, 1):
            print(f"[{idx}/{total}] {name} ({duration:.0f}s)", flush=True)
            frames = int(round(duration * FPS))
            for frame_idx in range(frames):
                t = frame_idx / FPS
                rgb = np.array(render(t, idx, total))
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
    print(out)


if __name__ == "__main__":
    main()
