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

"""Tests for vera_toolkit.py, the helper copied into the task container."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import vera_toolkit as vt  # noqa: E402

DOCX_XML = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
    '<w:p><w:r><w:t>Settlement memo</w:t></w:r></w:p>'
    '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Footing</w:t></w:r></w:p></w:tc>'
    '<w:tc><w:p><w:r><w:t>25 mm</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
    '</w:body></w:document>'
)
WORKBOOK = (
    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
    '<sheets><sheet name="Calc" sheetId="1" r:id="rId1"/></sheets></workbook>'
)
RELS = (
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
)
SHEET = (
    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
    '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1"><v>12.5</v></c></row>'
    '<row r="2"><c r="B2"><f>B1*2</f></c></row>'
    '</sheetData></worksheet>'
)
SHARED = (
    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<si><t>Load (kip)</t></si></sst>'
)


class ToolkitTests(unittest.TestCase):

  def setUp(self):
    self.dir = tempfile.mkdtemp(prefix="vera-kit-")

  def tearDown(self):
    shutil.rmtree(self.dir, ignore_errors=True)

  def path(self, name):
    return os.path.join(self.dir, name)

  def make_docx(self):
    with zipfile.ZipFile(self.path("memo.docx"), "w") as archive:
      archive.writestr("[Content_Types].xml", "<Types/>")
      archive.writestr("word/document.xml", DOCX_XML)
    return self.path("memo.docx")

  def make_xlsx(self):
    with zipfile.ZipFile(self.path("calc.xlsx"), "w") as archive:
      archive.writestr("[Content_Types].xml", "<Types/>")
      archive.writestr("xl/workbook.xml", WORKBOOK)
      archive.writestr("xl/_rels/workbook.xml.rels", RELS)
      archive.writestr("xl/worksheets/sheet1.xml", SHEET)
      archive.writestr("xl/sharedStrings.xml", SHARED)
    return self.path("calc.xlsx")

  def test_convert_structural_units(self):
    self.assertAlmostEqual(vt.convert(1, "kip*ft", "kN*m"), 1.3558179, places=5)
    self.assertAlmostEqual(vt.convert(50, "psf", "kPa"), 2.39400, places=4)
    self.assertAlmostEqual(vt.convert(1, "ksi", "MPa"), 6.894757, places=4)
    self.assertAlmostEqual(vt.convert(400, "kcmil", "mm^2"), 202.68, places=1)
    self.assertAlmostEqual(vt.convert(1, "tonR", "kW"), 3.51685, places=4)
    self.assertAlmostEqual(vt.convert(1, "W/m^2*K", "BTUh/ft^2*dF"), 0.17611, places=4)

  def test_convert_rejects_wrong_dimensions(self):
    with self.assertRaises(ValueError):
      vt.convert(1, "kip", "kN*m")
    with self.assertRaises(ValueError):
      vt.convert(1, "furlong", "m")

  def test_temperature(self):
    self.assertAlmostEqual(vt.convert(212, "F", "C"), 100.0)
    self.assertAlmostEqual(vt.convert(10, "dC", "dF"), 18.0)

  def test_docx_and_xlsx_text(self):
    self.assertIn("Footing | 25 mm", vt.docx_text(self.make_docx()))
    xlsx = self.make_xlsx()
    cells = list(vt.xlsx_cells(xlsx))
    self.assertIn(("Calc", "A1", "Load (kip)", ""), cells)
    self.assertIn(("Calc", "B2", None, "B1*2"), cells)
    self.assertIn("Load (kip)\t12.5", vt.xlsx_text(xlsx))

  def test_check(self):
    docx = self.make_docx()
    self.assertTrue(vt.check_file(docx).startswith("OK"))
    self.assertIn("no cached value", vt.check_file(self.make_xlsx()))
    fake = self.path("fake.docx")
    with open(fake, "w") as handle:
      handle.write("not a zip")
    self.assertTrue(vt.check_file(fake).startswith("INVALID"))
    self.assertTrue(vt.check_file(self.path("none.pdf")).startswith("MISSING"))
    empty = self.path("empty.md")
    open(empty, "w").close()
    self.assertTrue(vt.check_file(empty).startswith("EMPTY"))
    bad_py = self.path("solution.py")
    with open(bad_py, "w") as handle:
      handle.write("def broken(:\n")
    self.assertTrue(vt.check_file(bad_py).startswith("INVALID"))
    ifc = self.path("model.ifc")
    with open(ifc, "w") as handle:
      handle.write("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
                   "#1=IFCPROJECT('x',$,$,$,$,$,$,$,$);\nENDSEC;\nEND-ISO-10303-21;\n")
    self.assertTrue(vt.check_file(ifc).startswith("OK"))
    self.assertIn("IFCPROJECT=1", vt.ifc_summary(ifc))

  def test_revisions_marks_latest_and_stale(self):
    for name in ("S-201 Rev A.pdf", "S-201 Rev C.pdf", "S-201 Rev B.pdf",
                 "spec_v1.docx", "spec_v2.docx", "loads.csv"):
      with open(self.path(name), "w") as handle:
        handle.write("x")
    os.makedirs(self.path("superseded"))
    with open(self.path("superseded/M-101.pdf"), "w") as handle:
      handle.write("x")
    report = vt.revisions([self.dir])
    self.assertIn("s 201.pdf: 3 versions", report.replace("-", " "))
    latest = [l for l in report.splitlines() if "LATEST?" in l]
    self.assertTrue(any("Rev C" in l for l in latest))
    self.assertTrue(any("spec_v2" in l for l in latest))
    self.assertIn("superseded/M-101.pdf", report)
    self.assertNotIn("loads", report)

  def test_emails_sorted_by_date(self):
    later = ("From: pm@example.com\nTo: eng@example.com\nSubject: RE: footing size\n"
             "Date: Tue, 03 Mar 2026 10:00:00 +0000\n\nUse 2.5 m footings per the new boring.\n")
    earlier = ("From: eng@example.com\nTo: pm@example.com\nSubject: footing size\n"
               "Date: Mon, 02 Mar 2026 09:00:00 +0000\n\nProposing 2.0 m footings.\n")
    with open(self.path("b.eml"), "w") as handle:
      handle.write(later)
    with open(self.path("a_later_name.eml"), "w") as handle:
      handle.write(earlier)
    report = vt.emails([self.dir])
    self.assertLess(report.index("Proposing 2.0 m"), report.index("Use 2.5 m"))
    self.assertIn("from pm@example.com", report)
    self.assertIn("no .eml", vt.emails([tempfile.mkdtemp()]))

  def test_inventory_and_cli(self):
    self.make_docx()
    self.make_xlsx()
    with open(self.path("data.csv"), "w") as handle:
      handle.write("a,b\n1,2\n")
    listing = vt.inventory([self.dir])
    self.assertIn("calc.xlsx\txlsx", listing)
    self.assertIn("sheets: Calc", listing)
    self.assertIn("2 rows", listing)
    run = subprocess.run(
        [sys.executable, "-I", os.path.join(ROOT, "vera_toolkit.py"), "convert", "10", "ft", "m"],
        capture_output=True, text=True, check=True,
    )
    self.assertIn("3.048 m", run.stdout)


if __name__ == "__main__":
  unittest.main()
