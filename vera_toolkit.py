# Copyright 2026 The VERA authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VERA's helper commands for the model, run inside the task container.

The harness copies this file to /tmp/vera/vera_toolkit.py at the start of each
task. It uses only the Python standard library (3.8 or newer), so it works
whatever the task image has installed, and it never touches the network.

Commands (python3 /tmp/vera/vera_toolkit.py <command> ...):

  inventory [DIR ...]      List the project files with type, size and a peek
                           at their structure (sheets, pages, IFC entities).
  text FILE [--max N]      Extract readable text from docx, xlsx, pptx, csv,
                           json, ifc, dxf and plain text files (pdf via
                           pdftotext when the container has it).
  cells FILE.xlsx [SHEET]  Dump spreadsheet cells as A1 = value (formula).
  convert VALUE FROM TO    Convert between units, checking dimensions
                           (e.g. convert 12.5 kip*ft kN*m).
  units                    List the units that convert understands.
  check PATH ... [--contains TEXT ...] [--json]
                           Check deliverables: exist, non-empty, valid for
                           their format (PDF, docx, xlsx, pptx, zip, JSON,
                           IFC, STEP, DXF, PNG, JPEG, GIF, WebP, SVG, XML,
                           HTML, Python, CSV) and, with --contains, that each
                           phrase appears in the file's text. Formats it
                           cannot fully validate (DWG, RVT, legacy .doc/.xls,
                           unknown types) are UNVERIFIED, never OK. Exit code
                           3 if any file is not OK. --json prints one JSON
                           object per file and a final {"done": N}.
  revisions [DIR ...]      Group files that look like revisions of one
                           document and mark the likely latest; list files
                           named superseded, old, draft or void.
  emails [DIR ...]         List .eml/.mbox messages by date: sender,
                           subject, attachments and the start of the body.

Nothing here knows any particular task: it only reads and checks files.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
import zlib
from html.parser import HTMLParser
from xml.etree import ElementTree

MAX_LIST = 400  # files listed by inventory
SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".cache", "proc", "sys", "dev",
    ".venv", "venv", "site-packages",
}
TEXT_EXT = {
    ".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html",
    ".htm", ".py", ".ifc", ".dxf", ".log", ".ini", ".cfg", ".toml", ".tex",
    ".rst", ".sql", ".svg", ".geojson",
}
OFFICE_EXT = {".docx", ".xlsx", ".xlsm", ".pptx"}
NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NS_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NS_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
NS_R = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
)


# ---------------------------------------------------------------- formats ---


def human(size: int) -> str:
  """Returns a byte count as a short human-readable string."""
  value = float(size)
  for unit in ("B", "KB", "MB", "GB"):
    if value < 1024 or unit == "GB":
      return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
    value /= 1024
  return f"{size}B"


def kind_of(path: str) -> str:
  """Guesses a file's format from its extension and first bytes."""
  ext = os.path.splitext(path)[1].lower()
  try:
    with open(path, "rb") as handle:
      head = handle.read(16)
  except OSError:
    return "unreadable"
  if head.startswith(b"%PDF"):
    return "pdf"
  if head.startswith(b"PK"):
    return ext.lstrip(".") or "zip"
  if head.startswith(b"ISO-10303-21"):
    return "ifc/step"
  if head.startswith(b"\x89PNG") or head[:3] == b"\xff\xd8\xff":
    return "image"
  if head.startswith(b"AC10"):
    return "dwg"
  if b"\0" in head:
    return f"binary{ext}"
  return ext.lstrip(".") or "text"


def docx_text(path: str) -> str:
  """Extracts paragraph and table text from a .docx file."""
  with zipfile.ZipFile(path) as archive:
    root = ElementTree.fromstring(archive.read("word/document.xml"))
  lines = []
  body = root.find(f"{NS_W}body")
  for block in list(body) if body is not None else []:
    if block.tag == f"{NS_W}p":
      text = "".join(t.text or "" for t in block.iter(f"{NS_W}t"))
      if text.strip():
        lines.append(text)
    elif block.tag == f"{NS_W}tbl":
      for row in block.iter(f"{NS_W}tr"):
        cells = [
            "".join(t.text or "" for t in cell.iter(f"{NS_W}t")).strip()
            for cell in row.iter(f"{NS_W}tc")
        ]
        lines.append(" | ".join(cells))
  return "\n".join(lines)


def pptx_text(path: str) -> str:
  """Extracts slide text from a .pptx file, slide by slide."""
  out = []
  with zipfile.ZipFile(path) as archive:
    slides = sorted(
        (n for n in archive.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
        key=lambda n: int(re.findall(r"\d+", n)[-1]),
    )
    for name in slides:
      root = ElementTree.fromstring(archive.read(name))
      text = " ".join(t.text or "" for t in root.iter(f"{NS_A}t")).strip()
      out.append(f"[{os.path.basename(name)}] {text}")
  return "\n".join(out)


def col_index(ref: str) -> int:
  """Returns the 1-based column number of an A1 reference such as 'AB12'."""
  letters = re.match(r"[A-Z]+", ref.upper())
  number = 0
  for char in letters.group(0) if letters else "":
    number = number * 26 + ord(char) - 64
  return number


def xlsx_sheets(path: str) -> list[tuple[str, str]]:
  """Returns (sheet name, part name inside the zip) for each worksheet."""
  with zipfile.ZipFile(path) as archive:
    workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
  targets = {r.get("Id"): r.get("Target") for r in rels}
  sheets = []
  for sheet in workbook.iter(f"{NS_S}sheet"):
    target = targets.get(sheet.get(f"{NS_R}id"), "")
    target = target.lstrip("/")
    if not target.startswith("xl/"):
      target = "xl/" + target
    sheets.append((sheet.get("name") or "?", target))
  return sheets


def xlsx_cells(path: str, only: str | None = None):
  """Yields (sheet, ref, value, formula) for every non-empty cell."""
  with zipfile.ZipFile(path) as archive:
    shared = []
    if "xl/sharedStrings.xml" in archive.namelist():
      root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
      for item in root.iter(f"{NS_S}si"):
        shared.append("".join(t.text or "" for t in item.iter(f"{NS_S}t")))
    for name, part in xlsx_sheets(path):
      if only and name != only:
        continue
      try:
        root = ElementTree.fromstring(archive.read(part))
      except KeyError:
        continue
      for cell in root.iter(f"{NS_S}c"):
        kind = cell.get("t")
        formula = cell.find(f"{NS_S}f")
        value_node = cell.find(f"{NS_S}v")
        value = value_node.text if value_node is not None else None
        if kind == "s" and value is not None:
          try:
            value = shared[int(value)]
          except (ValueError, IndexError):
            pass
        elif kind == "inlineStr":
          value = "".join(t.text or "" for t in cell.iter(f"{NS_S}t"))
        text_formula = (formula.text or "") if formula is not None else ""
        if value is None and not text_formula:
          continue
        yield name, cell.get("r") or "?", value, text_formula


def xlsx_text(path: str) -> str:
  """Renders a workbook as rows of tab-separated values per sheet."""
  rows: dict[tuple[str, int], dict[int, str]] = {}
  order: list[str] = []
  for sheet, ref, value, formula in xlsx_cells(path):
    if sheet not in order:
      order.append(sheet)
    number = int(re.sub(r"[^0-9]", "", ref) or 0)
    shown = value if value is not None else f"={formula}"
    rows.setdefault((sheet, number), {})[col_index(ref)] = str(shown)
  out = []
  for sheet in order:
    out.append(f"## sheet {sheet}")
    for (name, number), cells in sorted(rows.items(), key=lambda i: i[0][1]):
      if name != sheet:
        continue
      width = max(cells)
      out.append(f"{number}\t" + "\t".join(cells.get(c, "") for c in range(1, width + 1)))
  return "\n".join(out)


def pdf_text(path: str) -> str:
  """Extracts PDF text with pdftotext when available."""
  tool = shutil.which("pdftotext")
  if tool:
    run = subprocess.run(
        [tool, "-layout", path, "-"], capture_output=True, timeout=120,
        check=False,
    )
    if run.returncode == 0:
      return run.stdout.decode("utf-8", "replace")
  for module in ("fitz", "pypdf", "pdfplumber"):
    try:
      __import__(module)
    except ImportError:
      continue
    return (
        f"(pdftotext is not installed; the container has the python module"
        f" {module!r}: use it to read {path})"
    )
  return (
      "(no PDF text extractor found: try `pdftotext`, `python3 -c 'import"
      " fitz'`, or render pages to images if a viewer exists)"
  )


def pdf_pages(path: str) -> int:
  """Counts PDF pages by scanning for page objects (approximate)."""
  try:
    with open(path, "rb") as handle:
      data = handle.read()
  except OSError:
    return -1
  return len(re.findall(rb"/Type\s*/Page[^s]", data))


def ifc_summary(path: str, top: int = 12) -> str:
  """Summarises an IFC/STEP file: schema and the most common entities."""
  counts: dict[str, int] = {}
  schema = "?"
  with open(path, "r", encoding="utf-8", errors="replace") as handle:
    for line in handle:
      if line.startswith("FILE_SCHEMA"):
        schema = line.strip()
      match = re.match(r"#\d+\s*=\s*(IFC[A-Z0-9_]+)\s*\(", line, re.I)
      if match:
        name = match.group(1).upper()
        counts[name] = counts.get(name, 0) + 1
  best = sorted(counts.items(), key=lambda i: -i[1])[:top]
  return f"{schema}; " + ", ".join(f"{k}={v}" for k, v in best)


def peek(path: str, kind: str) -> str:
  """Returns a one-line structural summary of a file."""
  try:
    if kind == "pdf":
      return f"{pdf_pages(path)} pages"
    if kind in ("xlsx", "xlsm"):
      names = [n for n, _ in xlsx_sheets(path)]
      return "sheets: " + ", ".join(names[:12])
    if kind == "docx":
      text = docx_text(path)
      return f"{len(text.split())} words; starts: {text[:80]!r}"
    if kind == "pptx":
      return f"{pptx_text(path).count('[slide')} slides"
    if kind == "ifc/step":
      return ifc_summary(path, top=6)
    if kind in ("csv", "tsv"):
      with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        rows = list(csv.reader(handle))
      return f"{len(rows)} rows; header: {rows[0][:8] if rows else []}"
    if kind in ("json", "geojson"):
      with open(path, encoding="utf-8", errors="replace") as handle:
        data = json.load(handle)
      if isinstance(data, dict):
        return "keys: " + ", ".join(list(data)[:12])
      return f"list of {len(data)}"
    if kind in TEXT_KINDS:
      with open(path, encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
      return f"{len(lines)} lines"
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return f"(could not read: {type(exc).__name__})"
  return ""


TEXT_KINDS = {e.lstrip(".") for e in TEXT_EXT} | {"text"}


def inventory(dirs: list[str]) -> str:
  """Lists files under `dirs` with type, size and a structural peek."""
  rows, total, shown = [], 0, 0
  for top in dirs or ["."]:
    for root, subdirs, files in os.walk(top):
      subdirs[:] = sorted(d for d in subdirs if d not in SKIP_DIRS)
      for name in sorted(files):
        path = os.path.join(root, name)
        try:
          size = os.path.getsize(path)
        except OSError:
          continue
        total += 1
        if shown >= MAX_LIST:
          continue
        kind = kind_of(path)
        rows.append(f"{path}\t{kind}\t{human(size)}\t{peek(path, kind)}")
        shown += 1
  if total > shown:
    rows.append(f"... {total - shown} more files not listed")
  return "\n".join(rows) or "(no files)"


def extract(path: str, limit: int) -> str:
  """Returns the readable text of a file, cut to `limit` characters."""
  kind = kind_of(path)
  if kind == "docx":
    text = docx_text(path)
  elif kind in ("xlsx", "xlsm"):
    text = xlsx_text(path)
  elif kind == "pptx":
    text = pptx_text(path)
  elif kind == "pdf":
    text = pdf_text(path)
  elif kind == "ifc/step":
    text = ifc_summary(path, top=40) + "\n\n" + read_plain(path)
  elif kind.startswith("binary") or kind in ("image", "dwg", "unreadable"):
    text = f"({path} is {kind}; no text to extract)"
  else:
    text = read_plain(path)
  if len(text) > limit:
    text = text[:limit] + f"\n[... {len(text) - limit} more characters; use --max]"
  return text


def read_plain(path: str) -> str:
  with open(path, encoding="utf-8", errors="replace") as handle:
    return handle.read()


# ------------------------------------------------------ revisions, emails ---

# Revision markers in file names: "Rev C", "_r3", "-v2", "(rev 4)", dates, and
# status words. Matching is by name only; the model confirms from the content.
_REV_RE = re.compile(
    r"(?:[ _.\-(]+)(?:rev(?:ision)?[ _.\-]*([a-z]{1,2}|\d{1,3})|r(\d{1,3})|v(\d{1,3}(?:\.\d+)?)"
    r"|(\d{4}[-_]?\d{2}[-_]?\d{2}))(?=$|[ _.\-)])",
    re.I,
)
_STATUS_RE = re.compile(
    r"\b(superseded|obsolete|old|void|voided|draft|prelim(?:inary)?|for[ _-]?review|"
    r"ifc|issued[ _-]?for[ _-]?construction|final|current|latest|conformed|as[ _-]?built)\b",
    re.I,
)
_STALE_WORDS = {"superseded", "obsolete", "old", "void", "voided", "draft", "prelim",
                "preliminary"}


def _revision_key(stem: str):
  """Returns (base name, sortable revision value, label) for a file stem."""
  label, value = "", None
  base = stem
  for match in _REV_RE.finditer(stem):
    letters, r_num, v_num, date = match.groups()
    if date:
      value, label = (3, re.sub(r"[-_]", "", date)), f"date {date}"
    elif letters is not None and letters.isalpha():
      value, label = (1, letters.upper().rjust(2)), f"rev {letters.upper()}"
    else:
      number = letters or r_num or v_num
      value, label = (2, float(number)), f"rev {number}"
    base = base.replace(match.group(0), " ")
  base = _STATUS_RE.sub(" ", base)
  base = re.sub(r"[\s_.\-()]+", " ", base).strip().lower()
  return base, value, label


def revisions(dirs: list[str]) -> str:
  """Groups files that look like revisions of one document; marks the latest."""
  groups: dict[tuple[str, str], list[tuple]] = {}
  flagged = []
  for top in dirs or ["."]:
    for root, subdirs, files in os.walk(top):
      subdirs[:] = sorted(d for d in subdirs if d not in SKIP_DIRS)
      for name in files:
        path = os.path.join(root, name)
        stem, ext = os.path.splitext(name)
        base, value, label = _revision_key(stem)
        status = {m.lower().replace(" ", "") for m in _STATUS_RE.findall(path)}
        if status & _STALE_WORDS or re.search(r"/(old|archive|superseded|obsolete)/", path, re.I):
          flagged.append(path)
        try:
          mtime = os.path.getmtime(path)
        except OSError:
          mtime = 0
        groups.setdefault((base, ext.lower()), []).append((value, mtime, path, label))
  lines = []
  for (base, ext), members in sorted(groups.items()):
    if len(members) < 2 or not base:
      continue
    ranked = sorted(members, key=lambda m: (m[0] is not None, m[0] or (0, 0), m[1]))
    lines.append(f"* {base}{ext}: {len(members)} versions")
    for value, _, path, label in ranked[:-1]:
      lines.append(f"    older    {path}  ({label or 'no revision mark'})")
    lines.append(f"    LATEST?  {ranked[-1][2]}  ({ranked[-1][3] or 'by date/name'})")
  if flagged:
    lines.append("* names or folders that say superseded/old/draft/void:")
    lines.extend(f"    {p}" for p in sorted(flagged)[:60])
  if not lines:
    return "(no files look like multiple revisions of one document)"
  lines.append(
      "Guessed from names only: confirm the governing revision from title blocks,"
      " revision tables, transmittals or emails before using any value."
  )
  return "\n".join(lines)


def emails(dirs: list[str], body_chars: int = 400) -> str:
  """See emails_listing; kept for callers that want message bodies."""
  return emails_listing(dirs, body_chars)


def emails_listing(dirs: list[str], body_chars: int = 400) -> str:
  """Lists .eml/.mbox messages by date with sender, subject and attachments."""
  import email  # pylint: disable=import-outside-toplevel
  import mailbox  # pylint: disable=import-outside-toplevel
  from email import policy  # pylint: disable=import-outside-toplevel
  from email.utils import parsedate_to_datetime  # pylint: disable=import-outside-toplevel

  found = []

  def add(message, where):
    try:
      when = parsedate_to_datetime(message.get("Date")) if message.get("Date") else None
    except (TypeError, ValueError):
      when = None
    attachments, body = [], ""
    for part in message.walk():
      name = part.get_filename()
      if name:
        attachments.append(name)
      elif part.get_content_type() == "text/plain" and not body:
        try:
          body = part.get_content()
        except (LookupError, ValueError, AttributeError):
          payload = part.get_payload(decode=True) or b""
          body = payload.decode("utf-8", "replace")
    found.append((str(when or ""), where, message.get("From", "?"), message.get("To", "?"),
                  message.get("Subject", "(no subject)"), attachments,
                  re.sub(r"\s+", " ", body or "").strip()[:body_chars]))

  skipped = []
  for top in dirs or ["."]:
    for root, subdirs, files in os.walk(top):
      subdirs[:] = sorted(d for d in subdirs if d not in SKIP_DIRS)
      for name in sorted(files):
        path = os.path.join(root, name)
        ext = os.path.splitext(name)[1].lower()
        try:
          if ext == ".eml":
            with open(path, "rb") as handle:
              add(email.message_from_binary_file(handle, policy=policy.default), path)
          elif ext == ".mbox":
            for message in mailbox.mbox(path):
              add(message, path)
          elif ext == ".msg":
            skipped.append(path)
        except (OSError, ValueError) as exc:
          skipped.append(f"{path} ({type(exc).__name__})")
  if not found and not skipped:
    return "(no .eml, .mbox or .msg files; emails may be served by an MCP tool instead)"
  lines = []
  for when, where, sender, to, subject, attachments, body in sorted(found):
    lines.append(f"[{when or 'no date'}] {subject}\n  from {sender} to {to}\n  file {where}")
    if attachments:
      lines.append("  attachments: " + ", ".join(attachments))
    if body and body_chars:
      lines.append(f"  > {body}")
  if skipped:
    lines.append("not parsed (Outlook .msg or unreadable): " + ", ".join(skipped[:30]))
  return "\n".join(lines)


# ------------------------------------------------------------------ units ---

# Dimensions: length, mass, time, current, temperature, amount (mol).
_DIMS = 8  # L, M, T, I, K, N, plus tags for apparent (S) and reactive (Q) power


def _dim(**powers) -> tuple:
  order = ("L", "M", "T", "I", "K", "N", "S", "Q")
  return tuple(powers.get(k, 0) for k in order)


_L, _M, _T, _I, _K = (_dim(L=1), _dim(M=1), _dim(T=1), _dim(I=1), _dim(K=1))
_FORCE = _dim(M=1, L=1, T=-2)
_ENERGY = _dim(M=1, L=2, T=-2)
_POWER = _dim(M=1, L=2, T=-3)
_PRESSURE = _dim(M=1, L=-1, T=-2)
_VOLT = _dim(M=1, L=2, T=-3, I=-1)
# Apparent power (VA) and reactive power (var) share watts' SI dimension but are
# different quantities: converting between them needs a power factor, so they
# carry their own tags and never convert into W.
_APPARENT = _dim(M=1, L=2, T=-3, S=1)
_REACTIVE = _dim(M=1, L=2, T=-3, Q=1)
_G = 9.80665
_LBM = 0.45359237
_LBF = _LBM * _G
_FT = 0.3048
_IN = 0.0254
_BTU = 1055.05585262

# name: (factor to SI, dimension)
UNITS = {
    # length
    "m": (1.0, _L), "mm": (1e-3, _L), "cm": (1e-2, _L), "km": (1e3, _L),
    "in": (_IN, _L), "ft": (_FT, _L), "yd": (0.9144, _L),
    "mi": (1609.344, _L), "mil": (_IN / 1000, _L), "um": (1e-6, _L),
    # area / volume shortcuts
    "ha": (1e4, _dim(L=2)), "acre": (4046.8564224, _dim(L=2)),
    "L": (1e-3, _dim(L=3)), "l": (1e-3, _dim(L=3)), "mL": (1e-6, _dim(L=3)),
    "gal": (3.785411784e-3, _dim(L=3)), "cy": (0.9144 ** 3, _dim(L=3)),
    # mass
    "kg": (1.0, _M), "g": (1e-3, _M), "t": (1e3, _M), "tonne": (1e3, _M),
    "lbm": (_LBM, _M), "slug": (14.5939029, _M),
    # time
    "s": (1.0, _T), "min": (60.0, _T), "h": (3600.0, _T), "hr": (3600.0, _T),
    "day": (86400.0, _T), "yr": (31557600.0, _T),
    # force
    "N": (1.0, _FORCE), "kN": (1e3, _FORCE), "MN": (1e6, _FORCE),
    "lbf": (_LBF, _FORCE), "lb": (_LBF, _FORCE), "kip": (1000 * _LBF, _FORCE),
    "kgf": (_G, _FORCE), "tonf": (2000 * _LBF, _FORCE),
    # pressure / stress
    "Pa": (1.0, _PRESSURE), "kPa": (1e3, _PRESSURE), "MPa": (1e6, _PRESSURE),
    "GPa": (1e9, _PRESSURE), "bar": (1e5, _PRESSURE),
    "psi": (_LBF / _IN ** 2, _PRESSURE), "ksi": (1000 * _LBF / _IN ** 2, _PRESSURE),
    "psf": (_LBF / _FT ** 2, _PRESSURE), "ksf": (1000 * _LBF / _FT ** 2, _PRESSURE),
    "atm": (101325.0, _PRESSURE), "inH2O": (249.08891, _PRESSURE),
    "ftH2O": (2989.0669, _PRESSURE), "inHg": (3386.389, _PRESSURE),
    # energy / power
    "J": (1.0, _ENERGY), "kJ": (1e3, _ENERGY), "MJ": (1e6, _ENERGY),
    "Wh": (3600.0, _ENERGY), "kWh": (3.6e6, _ENERGY), "MWh": (3.6e9, _ENERGY),
    "BTU": (_BTU, _ENERGY), "Btu": (_BTU, _ENERGY), "MBtu": (1e3 * _BTU, _ENERGY),
    "MMBtu": (1e6 * _BTU, _ENERGY), "therm": (1e5 * _BTU, _ENERGY),
    "W": (1.0, _POWER), "kW": (1e3, _POWER), "MW": (1e6, _POWER),
    "hp": (745.69987158, _POWER), "tonR": (12000 * _BTU / 3600, _POWER),
    "BTUh": (_BTU / 3600, _POWER), "MBH": (1000 * _BTU / 3600, _POWER),
    "VA": (1.0, _APPARENT), "kVA": (1e3, _APPARENT), "MVA": (1e6, _APPARENT),
    "var": (1.0, _REACTIVE), "kvar": (1e3, _REACTIVE), "Mvar": (1e6, _REACTIVE),
    # electrical
    "A": (1.0, _I), "kA": (1e3, _I), "mA": (1e-3, _I),
    "V": (1.0, _VOLT), "kV": (1e3, _VOLT), "mV": (1e-3, _VOLT),
    "ohm": (1.0, _dim(M=1, L=2, T=-3, I=-2)),
    "mohm": (1e-3, _dim(M=1, L=2, T=-3, I=-2)),
    "kcmil": (0.5067074790975e-6, _dim(L=2)),
    # temperature differences (use convert-temp for absolute temperatures)
    "K": (1.0, _K), "dC": (1.0, _K), "dF": (5 / 9, _K), "dR": (5 / 9, _K),
    # flow and others
    "cfm": (_FT ** 3 / 60, _dim(L=3, T=-1)), "gpm": (3.785411784e-3 / 60, _dim(L=3, T=-1)),
    "pcf": (_LBM / _FT ** 3, _dim(M=1, L=-3)),
    "rad": (1.0, _dim()), "deg": (math.pi / 180, _dim()), "pct": (0.01, _dim()),
    "mol": (1.0, _dim(N=1)),
}


def parse_units(expr: str):
  """Parses 'kip*ft/in^2' into (factor to SI, dimension tuple)."""
  expr = expr.replace(" ", "").replace("·", "*").replace("**", "^")
  if expr in ("", "1"):
    return 1.0, _dim()
  factor, dims = 1.0, [0] * _DIMS
  sign = 1
  for token in re.split(r"([*/])", expr):
    if token == "*":
      sign = 1 if sign == 1 else -1
      continue
    if token == "/":
      sign = -1
      continue
    if not token:
      continue
    match = re.fullmatch(r"([A-Za-z_]+[0-9]?[A-Za-z]*)(?:\^?(-?\d+(?:\.\d+)?))?", token)
    if not match:
      raise ValueError(f"cannot read the unit {token!r}")
    name, power = match.group(1), float(match.group(2) or 1)
    if name not in UNITS and re.fullmatch(r"[A-Za-z]+[23]", name):
      name, power = name[:-1], float(name[-1]) * power
    if name not in UNITS:
      raise ValueError(f"unknown unit {name!r} (see `units`)")
    scale, dim = UNITS[name]
    exponent = sign * power
    factor *= scale ** exponent
    dims = [d + exponent * p for d, p in zip(dims, dim)]
  return factor, tuple(round(d, 9) for d in dims)


def convert(value: float, source: str, target: str) -> float:
  """Converts `value` from unit expression `source` to `target`."""
  temps = {"C", "F", "degC", "degF", "Kabs", "R"}
  if source in temps or target in temps:
    return convert_temperature(value, source, target)
  f_src, d_src = parse_units(source)
  f_dst, d_dst = parse_units(target)
  if d_src != d_dst:
    hint = ""
    if (d_src[6] or d_src[7] or d_dst[6] or d_dst[7]) and d_src[:6] == d_dst[:6]:
      hint = (" (apparent power VA, reactive power var and real power W need a"
              " power factor: W = VA * pf, var = VA * sin(acos(pf)))")
    raise ValueError(
        f"dimensions differ: {source} is {d_src} but {target} is {d_dst}"
        f" (L, M, T, I, K, N, S, Q){hint}"
    )
  return value * f_src / f_dst


def convert_temperature(value: float, source: str, target: str) -> float:
  """Converts absolute temperatures between C, F, K (Kabs) and R."""
  to_k = {
      "C": lambda v: v + 273.15, "degC": lambda v: v + 273.15,
      "F": lambda v: (v - 32) * 5 / 9 + 273.15,
      "degF": lambda v: (v - 32) * 5 / 9 + 273.15,
      "Kabs": lambda v: v, "R": lambda v: v * 5 / 9,
  }
  from_k = {
      "C": lambda k: k - 273.15, "degC": lambda k: k - 273.15,
      "F": lambda k: (k - 273.15) * 9 / 5 + 32,
      "degF": lambda k: (k - 273.15) * 9 / 5 + 32,
      "Kabs": lambda k: k, "R": lambda k: k * 9 / 5,
  }
  if source not in to_k or target not in from_k:
    raise ValueError("absolute temperatures convert only among C, F, Kabs, R")
  return from_k[target](to_k[source](value))


# ------------------------------------------------------------------ check ---


TEXT_DELIVERABLE_EXT = {".md", ".txt", ".csv", ".tsv", ".json", ".geojson", ".py",
                        ".ifc", ".xml", ".html", ".htm", ".yaml", ".yml", ".log"}
# formats whose structure this toolkit cannot verify: a file of this kind that
# passes the basic checks is UNVERIFIED, never OK
UNVERIFIABLE_EXT = {".dwg", ".rvt", ".rfa", ".doc", ".xls", ".ppt", ".skp", ".3dm",
                    ".sldprt", ".sldasm", ".ipt", ".iam", ".nwd", ".pln"}
STATUSES = ("OK", "UNVERIFIED", "MISSING", "EMPTY", "INVALID")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DWG_VERSIONS = {b"AC1009", b"AC1012", b"AC1014", b"AC1015", b"AC1018", b"AC1021",
                b"AC1024", b"AC1027", b"AC1032"}
OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


class Unverified(Exception):
  """The file passed every check available, but its format cannot be fully
  validated here."""


def _parse_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
  """Parses one XML member of an office file, raising if it is missing or bad."""
  if name not in archive.namelist():
    raise ValueError(f"missing {name}")
  return ElementTree.fromstring(archive.read(name))


def _rels_targets(archive: zipfile.ZipFile, rels: str, base: str) -> dict[str, str]:
  """Maps relationship ids to the member names they point at."""
  root = _parse_xml(archive, rels)
  targets = {}
  for rel in root:
    target = rel.get("Target", "")
    if rel.get("TargetMode") == "External":
      continue
    name = target.lstrip("/") if target.startswith("/") else os.path.normpath(
        os.path.join(base, target)).replace(os.sep, "/")
    targets[rel.get("Id", "")] = name
  return targets


def _check_office(path: str, ext: str) -> str:
  """Returns '' when an office file is structurally sound, else the problem."""
  with zipfile.ZipFile(path) as archive:
    bad = archive.testzip()
    if bad:
      return f"corrupt member {bad}"
    names = set(archive.namelist())
    if "[Content_Types].xml" not in names:
      return "not an Office Open XML file (no [Content_Types].xml)"
    _parse_xml(archive, "[Content_Types].xml")
    if ext == ".docx":
      root = _parse_xml(archive, "word/document.xml")
      if root.find(f"{NS_W}body") is None:
        return "word/document.xml has no body"
      words = sum(len((t.text or "").split()) for t in root.iter(f"{NS_W}t"))
      if words == 0:
        return "the document has no text"
      return ""
    if ext in (".xlsx", ".xlsm"):
      _parse_xml(archive, "xl/workbook.xml")
      _parse_xml(archive, "xl/_rels/workbook.xml.rels")
      sheets = xlsx_sheets(path)
      if not sheets:
        return "the workbook lists no sheets"
      for name, part in sheets:
        _parse_xml(archive, part)
      return ""
    if ext == ".pptx":
      root = _parse_xml(archive, "ppt/presentation.xml")
      ids = [el for el in root.iter() if el.tag.endswith("}sldId")]
      if not ids:
        return "the presentation has no slides"
      targets = _rels_targets(archive, "ppt/_rels/presentation.xml.rels", "ppt")
      for el in ids:
        rid = next((v for k, v in el.attrib.items() if k.endswith("}id")), "")
        part = targets.get(rid)
        if not part:
          return f"slide {rid or '?'} has no target in presentation.xml.rels"
        _parse_xml(archive, part)
      return ""
  return ""


def _check_pdf(path: str) -> str:
  """Returns '' when a PDF has a header, an end marker and at least one page."""
  with open(path, "rb") as handle:
    data = handle.read()
  if not data.startswith(b"%PDF-"):
    return "not a PDF (no %PDF- header)"
  if b"%%EOF" not in data[-2048:]:
    return "truncated PDF (no %%EOF marker at the end)"
  if not re.search(rb"/Type\s*/Page[^s]", data):
    return "the PDF has no pages"
  tool = shutil.which("pdfinfo")
  if tool:
    run = subprocess.run([tool, path], capture_output=True, timeout=60, check=False)
    if run.returncode != 0:
      return "pdfinfo cannot read it: " + run.stderr.decode("utf-8", "replace")[:200]
  return ""


def _check_png(data: bytes) -> str:
  """Walks every PNG chunk and checks its CRC; needs IHDR first and IEND last."""
  if not data.startswith(PNG_SIGNATURE):
    return "not a PNG (bad signature)"
  at, first, seen_data = len(PNG_SIGNATURE), True, False
  while at + 12 <= len(data):
    length = int.from_bytes(data[at:at + 4], "big")
    kind = data[at + 4:at + 8]
    body = data[at + 8:at + 8 + length]
    crc = data[at + 8 + length:at + 12 + length]
    if len(body) != length or len(crc) != 4:
      return f"truncated PNG (chunk {kind!r} is cut off)"
    if zlib.crc32(kind + body) & 0xFFFFFFFF != int.from_bytes(crc, "big"):
      return f"corrupt PNG (bad CRC in chunk {kind.decode('latin-1')})"
    if first:
      if kind != b"IHDR" or length != 13:
        return "corrupt PNG (IHDR is not the first chunk)"
      width, height = int.from_bytes(body[:4], "big"), int.from_bytes(body[4:8], "big")
      if not width or not height:
        return "PNG has zero width or height"
      first = False
    seen_data = seen_data or kind == b"IDAT"
    at += 12 + length
    if kind == b"IEND":
      return "" if seen_data else "PNG has no image data (no IDAT chunk)"
  return "truncated PNG (no IEND chunk)"


def _check_jpeg(data: bytes) -> str:
  if not data.startswith(b"\xff\xd8\xff"):
    return "not a JPEG (no SOI marker)"
  if b"\xff\xd9" not in data[-64:]:
    return "truncated JPEG (no EOI marker at the end)"
  if not re.search(rb"\xff[\xc0-\xc3\xc5-\xc7\xc9-\xcb\xcd-\xcf]", data):
    return "JPEG has no frame header"
  return ""


def _check_dxf(data: bytes) -> str:
  """Checks ASCII DXF group-code pairs, a SECTION and the EOF marker."""
  if data.startswith(b"AutoCAD Binary DXF"):
    raise Unverified("binary DXF: header found, contents not validated")
  lines = data.decode("utf-8", "replace").splitlines()
  if len(lines) < 4 or len(lines) % 2:
    return "not a DXF (group codes and values must come in pairs)"
  for n in range(0, len(lines), 2):
    if not lines[n].strip().lstrip("-").isdigit():
      return f"not a DXF (line {n + 1} should be a group code)"
  values = [lines[n + 1].strip() for n in range(0, len(lines), 2)
            if lines[n].strip() == "0"]
  if "SECTION" not in values:
    return "DXF has no SECTION"
  if values[-1] != "EOF":
    return "DXF does not end with 0/EOF"
  if "ENTITIES" not in [lines[n + 1].strip() for n in range(0, len(lines), 2)
                        if lines[n].strip() == "2"]:
    return "DXF has no ENTITIES section"
  return ""


def _check_step(text: str) -> str:
  if not text.lstrip().startswith("ISO-10303-21"):
    return "missing the ISO-10303-21 header"
  if "END-ISO-10303-21" not in text:
    return "missing END-ISO-10303-21 trailer"
  if not re.search(r"\bDATA\s*;", text) or not re.search(r"#\d+\s*=", text):
    return "no DATA section with entities"
  return ""


class _TagCounter(HTMLParser):
  def __init__(self):
    super().__init__()
    self.tags = 0

  def handle_starttag(self, tag, attrs):
    self.tags += 1


def _check_binary(path: str, ext: str, data: bytes) -> str:
  """Format checks for binary deliverables; '' when sound."""
  if ext == ".png":
    return _check_png(data)
  if ext in (".jpg", ".jpeg"):
    return _check_jpeg(data)
  if ext == ".gif":
    if not data.startswith((b"GIF87a", b"GIF89a")):
      return "not a GIF (bad signature)"
    return "" if data.rstrip(b"\x00").endswith(b";") else "truncated GIF (no trailer)"
  if ext == ".webp":
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
      return "not a WebP file"
    if int.from_bytes(data[4:8], "little") + 8 > len(data):
      return "truncated WebP file"
    return ""
  if ext == ".dwg":
    if data[:6] not in DWG_VERSIONS:
      return "not a DWG file (unknown header)"
    raise Unverified(f"DWG header {data[:6].decode()} found; contents not validated")
  if ext in (".doc", ".xls", ".ppt"):
    if not data.startswith(OLE_SIGNATURE):
      return f"not a legacy Office {ext} file"
    raise Unverified("legacy Office file: header found, contents not validated")
  if ext in UNVERIFIABLE_EXT:
    raise Unverified(f"{ext} files cannot be validated here")
  return ""


def check_result(path: str, contains: list[str] | None = None) -> dict:
  """Checks one deliverable and returns a structured result.

  Keys: path (exactly as given), status (OK, UNVERIFIED, MISSING, EMPTY or
  INVALID), detail, size, md5 (of the file, or None). Fails closed: any error
  while checking makes the file INVALID with the reason.
  """
  try:
    status, detail = _check_file(path, contains or [])
  except Exception as exc:  # pylint: disable=broad-exception-caught
    status, detail = "INVALID", f"check failed: {type(exc).__name__}: {exc}"[:300]
  size = md5 = None
  try:
    if os.path.isfile(path):
      size = os.path.getsize(path)
      digest = hashlib.md5()
      with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
          digest.update(block)
      md5 = digest.hexdigest()
  except OSError:
    pass
  return {"path": path, "status": status, "detail": detail, "size": size, "md5": md5}


def check_file(path: str, contains: list[str] | None = None) -> str:
  """Checks one deliverable and returns a one-line report (text mode)."""
  result = check_result(path, contains)
  size = f" ({human(result['size'])})" if result["size"] else ""
  detail = f"  {result['detail']}" if result["detail"] else ""
  return f"{result['status']}  {path}{size}{detail}"


def _check_file(path: str, contains: list[str]) -> tuple[str, str]:
  """Returns (status, detail) for one path."""
  if path.endswith("/"):
    if not os.path.isdir(path):
      return "MISSING", "(directory)"
    count = sum(len(f) for _, _, f in os.walk(path))
    return ("OK" if count else "EMPTY"), f"({count} files)"
  ext = os.path.splitext(path)[1].lower()
  if not os.path.exists(path):
    return "MISSING", ""
  if os.path.isdir(path):
    if ext:
      return "INVALID", f"is a directory, but a {ext} file is expected"
    count = sum(len(f) for _, _, f in os.walk(path))
    return ("OK" if count else "EMPTY"), f"(directory, {count} files)"
  size = os.path.getsize(path)
  if size == 0:
    return "EMPTY", ""
  problem, warning, unverified = "", "", ""
  try:
    if ext in OFFICE_EXT or ext == ".zip":
      if ext == ".zip":
        with zipfile.ZipFile(path) as archive:
          bad = archive.testzip()
          if bad:
            problem = f"corrupt member {bad}"
          elif not archive.namelist():
            problem = "empty zip archive"
      else:
        problem = _check_office(path, ext)
        if not problem and ext in (".xlsx", ".xlsm"):
          uncached = sum(
              1 for _, _, value, formula in xlsx_cells(path)
              if formula and value is None
          )
          if uncached:
            warning = (
                f"warning: {uncached} formula cells have no cached value (readers"
                " that do not recalculate will see them empty; write values too,"
                " or recalculate with LibreOffice if present)"
            )
    elif ext == ".pdf":
      problem = _check_pdf(path)
    elif ext == ".dxf":
      with open(path, "rb") as handle:
        problem = _check_dxf(handle.read())
    elif ext in (".step", ".stp"):
      with open(path, encoding="utf-8", errors="replace") as handle:
        problem = _check_step(handle.read())
    elif ext == ".svg":
      with open(path, "rb") as handle:
        root = ElementTree.fromstring(handle.read())
      if not root.tag.lower().endswith("svg"):
        problem = f"the root element is {root.tag}, not svg"
    elif ext in TEXT_DELIVERABLE_EXT:
      with open(path, encoding="utf-8") as handle:
        text = handle.read()
      if not text.strip():
        return "EMPTY", "(only whitespace)"
      if ext in (".json", ".geojson"):
        json.loads(text)
      elif ext == ".py":
        compile(text, path, "exec")
      elif ext == ".xml":
        ElementTree.fromstring(text.encode("utf-8"))
      elif ext in (".html", ".htm"):
        parser = _TagCounter()
        parser.feed(text)
        if not parser.tags:
          problem = "no HTML elements"
      elif ext in (".csv", ".tsv"):
        rows = list(csv.reader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else ","))
        widths = {len(r) for r in rows if r}
        if len(widths) > 1:
          warning = f"warning: rows have different column counts {sorted(widths)}"
      elif ext == ".ifc":
        if not text.startswith("ISO-10303-21"):
          problem = "missing the ISO-10303-21 header"
        elif "END-ISO-10303-21" not in text:
          problem = "missing END-ISO-10303-21 trailer"
        elif not re.search(r"#\d+\s*=\s*IFCPROJECT\s*\(", text, re.I):
          problem = "no IFCPROJECT entity"
        elif "IFC4" not in text.split("ENDSEC", 1)[0]:
          warning = "warning: FILE_SCHEMA is not IFC4"
        else:
          warning = ("note: header and entities checked only; geometry and clashes"
                     " need ifcopenshell or your own script")
    else:
      with open(path, "rb") as handle:
        data = handle.read()
      if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".dwg", ".doc", ".xls",
                 ".ppt") or ext in UNVERIFIABLE_EXT:
        problem = _check_binary(path, ext, data)
      else:
        unverified = f"no validator for {ext or 'files without an extension'}"
  except Unverified as exc:
    unverified = str(exc)
  except (OSError, ValueError, SyntaxError, KeyError, zipfile.BadZipFile,
          ElementTree.ParseError, csv.Error, UnicodeDecodeError) as exc:
    problem = f"{type(exc).__name__}: {exc}"[:300]
  if not problem and contains:
    text = extract(path, 10_000_000).lower()
    missing = [c for c in contains if c.lower() not in text]
    if missing:
      problem = "does not contain: " + "; ".join(missing)
  if problem:
    return "INVALID", problem
  if unverified:
    return "UNVERIFIED", unverified
  return "OK", warning


# ------------------------------------------------------------------- main ---


def main(argv: list[str]) -> int:
  if not argv or argv[0] in ("-h", "--help", "help"):
    print(__doc__)
    return 0
  command, args = argv[0], argv[1:]
  try:
    if command == "inventory":
      print(inventory(args))
    elif command == "text":
      limit = 60000
      if "--max" in args:
        at = args.index("--max")
        limit = int(args[at + 1])
        args = args[:at] + args[at + 2:]
      for path in args:
        print(f"===== {path}")
        try:
          print(extract(path, limit))
        except Exception as exc:  # pylint: disable=broad-exception-caught
          print(f"(could not read {path}: {type(exc).__name__}: {exc})")
    elif command == "cells":
      sheet = args[1] if len(args) > 1 else None
      for name, ref, value, formula in xlsx_cells(args[0], sheet):
        tail = f"   (={formula})" if formula else ""
        print(f"{name}!{ref} = {value}{tail}")
    elif command == "convert":
      value, source, target = float(args[0]), args[1], args[2]
      result = convert(value, source, target)
      print(f"{value:g} {source} = {result:.6g} {target}")
    elif command == "units":
      print(", ".join(sorted(UNITS)) + "\nabsolute temperatures: C, F, Kabs, R"
            "\nnotes: lb means pound-force (use lbm for mass); VA, var and W do not"
            " convert into each other; torque (N*m) and energy (J) share a"
            " dimension, so check which one you mean")
    elif command == "check":
      contains = []
      while "--contains" in args:
        at = args.index("--contains")
        contains.append(args[at + 1])
        args = args[:at] + args[at + 2:]
      as_json = "--json" in args
      args = [a for a in args if a != "--json"]
      worst = 0
      for path in args:
        result = check_result(path, contains)
        if as_json:
          print(json.dumps(result, ensure_ascii=True))
        else:
          print(check_file(path, contains))
        if result["status"] != "OK":
          worst = 3
      if as_json:
        print(json.dumps({"done": len(args)}))
      else:
        print(f"VERA_CHECK_DONE {len(args)}")
      return worst
    elif command == "revisions":
      print(revisions(args))
    elif command == "emails":
      body = 0 if "--no-body" in args else 400
      print(emails_listing([a for a in args if a != "--no-body"], body))
    else:
      print(f"unknown command {command!r}\n{__doc__}")
      return 2
  except (IndexError, ValueError) as exc:
    print(f"error: {exc}")
    return 1
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
