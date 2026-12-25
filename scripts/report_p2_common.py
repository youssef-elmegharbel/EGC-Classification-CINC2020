"""Shared helpers for the Phase 2 report builders (report_p2_a.py, report_p2_c.py, merge_phase2_report.py)."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
MODELS, FIGS = ROOT / "results/models", ROOT / "results/figures"
P2, SECTIONS = MODELS / "p2", ROOT / "report/sections"


class Report:
    """Thin wrapper around a python-docx document that keeps the Phase 1 page setup and styles."""

    def __init__(self):
        self.d = Document(SECTIONS / "M1_sections.docx")
        for el in list(self.d.element.body):
            if el.tag != qn("w:sectPr"):
                self.d.element.body.remove(el)

    def h(self, text, level=1):
        self.d.add_heading(text, level)

    def p(self, text):
        return self.d.add_paragraph(text)

    def bullets(self, items):
        """Each item is text, or (bold lead, text)."""
        for it in items:
            par = self.d.add_paragraph(style="List Bullet")
            if isinstance(it, tuple):
                par.add_run(it[0] + " ").bold = True
                it = it[1]
            par.add_run(it)

    def fig(self, names, caption, width=6.0):
        """One picture, or a list of pictures side by side, with a caption that stays on the same page."""
        names = [names] if isinstance(names, str) else names
        par = self.d.add_paragraph()
        par.alignment, par.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
        for n in names:
            par.add_run().add_picture(str(FIGS / n), width=Inches(min(width, 5.9) / len(names)))
        cap = self.d.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption); r.italic, r.font.size = True, Pt(9)

    def table(self, df, caption, widths, size=8.5):
        cap = self.d.add_paragraph(); cap.paragraph_format.keep_with_next = True
        r = cap.add_run(caption); r.bold, r.font.size = True, Pt(9)
        t = self.d.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.autofit = False
        for i, c in enumerate(df.columns):
            t.rows[0].cells[i].text = str(c)
        for row in df.itertuples(index=False):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
        for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(int(widths[i] * 1440)))
        for k, row in enumerate(t.rows):
            pr = row._tr.get_or_add_trPr()
            pr.append(OxmlElement("w:cantSplit"))
            if k == 0:
                pr.append(OxmlElement("w:tblHeader"))      # repeat the header on every page
            for i, cell in enumerate(row.cells):
                cell.width = Inches(widths[i])
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(1)
                    par.paragraph_format.keep_with_next = k < len(t.rows) - 1 and len(t.rows) < 25
                    for run in par.runs:
                        run.font.size, run.bold = Pt(size), k == 0
        self.d.add_paragraph()

    def save(self, name):
        self.d.save(SECTIONS / name)
        print(SECTIONS / name)


def load_scores():
    """(5-fold CV table, Phase 2 test table, Phase 1 test table), all indexed by `model|set`."""
    return (pd.read_csv(P2 / "final_cv.csv").set_index("name"), pd.read_csv(P2 / "test_results.csv").set_index("name"),
            pd.read_csv(MODELS / "test_results.csv").set_index("name"))
