"""Draws the writeup's cover image and architecture diagram into docs/figures/.

Needs Pillow (a development tool only; VERA itself does not use it).
"""

from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures")
INK, MUTED, PAPER = (20, 33, 51), (90, 104, 122), (255, 255, 255)
BLUE, GREEN, AMBER, GREY = (37, 99, 235), (4, 120, 87), (180, 83, 9), (241, 245, 249)
FONTS = {False: ("/mnt/c/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"),
         True: ("/mnt/c/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/segoeuib.ttf",
                "DejaVuSans-Bold.ttf")}


def font(size, bold=False):
  for path in FONTS[bold]:
    try:
      return ImageFont.truetype(path, size)
    except OSError:
      continue
  return ImageFont.load_default(size)


def box(draw, xy, title, lines, color):
  draw.rounded_rectangle(xy, radius=14, fill=PAPER, outline=color, width=4)
  x, y = xy[0] + 20, xy[1] + 14
  draw.text((x, y), title, font=font(28, True), fill=color)
  for n, line in enumerate(lines):
    draw.text((x, y + 46 + 30 * n), line, font=font(22), fill=INK)


def arrow(draw, start, end, color=MUTED):
  draw.line([start, end], fill=color, width=5)
  (x0, y0), (x1, y1) = start, end
  if abs(x1 - x0) > abs(y1 - y0):
    s = 1 if x1 > x0 else -1
    head = [(x1, y1), (x1 - 16 * s, y1 - 10), (x1 - 16 * s, y1 + 10)]
  else:
    s = 1 if y1 > y0 else -1
    head = [(x1, y1), (x1 - 10, y1 - 16 * s), (x1 + 10, y1 - 16 * s)]
  draw.polygon(head, fill=color)


def architecture():
  image = Image.new("RGB", (1600, 900), GREY)
  d = ImageDraw.Draw(image)
  d.text((50, 30), "VERA: how one task flows", font=font(44, True), fill=INK)
  box(d, (50, 130, 500, 330), "1. Briefing",
      ["Lists project files", "Probes the container's tools", "Finds required deliverables"], BLUE)
  box(d, (575, 130, 1025, 330), "2. Work loop",
      ["Model reads, computes, writes", "Toolkit: documents, sheets,", "units, latest revisions"], BLUE)
  box(d, (1100, 130, 1550, 330), "3. Deliverable gate",
      ["Every named output is checked", "on disk; missing or invalid", "files go back to the model"], GREEN)
  box(d, (1100, 430, 1550, 630), "4. Review pass",
      ["Trace requirements", "Recompute key numbers by a", "second route, check limits"], GREEN)
  box(d, (575, 430, 1025, 630), "5. Final answer",
      ["States what was delivered", "Run record: tokens, cost,", "settings (no task content)"], BLUE)
  box(d, (50, 700, 1550, 860), "Guards around every model call",
      ["Cost, token and request caps with a reserve for the summary  |  repeated-call flag  |  injection flag",
       "Task data is refused on endpoints that may train on it  |  logs hold no prompt or file content"], AMBER)
  arrow(d, (500, 230), (575, 230))
  arrow(d, (1025, 230), (1100, 230))
  arrow(d, (1325, 330), (1325, 430))
  arrow(d, (1100, 530), (1025, 530))
  arrow(d, (1150, 430), (975, 330), GREEN)
  d.text((880, 360), "fix and recheck", font=font(20), fill=GREEN)
  image.save(os.path.join(OUT, "architecture.png"))


def cover():
  image = Image.new("RGB", (1120, 560), INK)
  d = ImageDraw.Draw(image)
  for x in range(0, 1120, 40):
    d.line([(x, 0), (x, 560)], fill=(28, 45, 68))
  for y in range(0, 560, 40):
    d.line([(0, y), (1120, y)], fill=(28, 45, 68))
  d.text((70, 110), "VERA", font=font(150, True), fill=PAPER)
  d.text((76, 300), "Verified Engineering Reasoning Agent", font=font(42, True), fill=(147, 197, 253))
  d.text((76, 372), "Build it, check it on disk, recompute it, then answer.", font=font(30), fill=PAPER)
  d.text((76, 470), "Physical-Engineering's Last Exam  |  harness entry", font=font(24), fill=(148, 163, 184))
  image.save(os.path.join(OUT, "cover.png"))


if __name__ == "__main__":
  os.makedirs(OUT, exist_ok=True)
  architecture()
  cover()
  print("wrote", OUT)
