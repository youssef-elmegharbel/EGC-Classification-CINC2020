"""Build report/phase2_report.docx: the Phase 1 report (sections 1-8, numbers unchanged) followed by the Phase 2 sections of
all three tracks (9-16), with a title page, a map to the cover-sheet items and a table of contents.

Section files are only read. Figures and tables are renumbered through the whole report, because each member's file starts its
own count. Section numbers inside the Phase 2 files are added here.
Run:  python scripts/merge_phase2_report.py      (Word fills in the table of contents; without Word, press F9 on it)
"""
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph
from docxcompose.composer import Composer

from report_p2_common import ROOT, SECTIONS

OUT = ROOT / "report" / "phase2_report.docx"
# Phase 2 sections in report order: (number, file, start of its Heading 1)
PLAN = [(9, "P2_B", "Clustering Methods"), (10, "P2_A", "RBF Network and Feedback MLP"), (11, "P2_C", "Learning Vector Quantisation"),
        (12, "P2_B", "ANFIS"), (13, "P2_C", "Metaheuristic Hyperparameter Tuning"), (14, "P2_A", "Evaluation of the Phase 2 Models"),
        (15, "P2_A", "Comparison with Other Studies"), (16, "P2_A", "Conclusion"), (None, "P2_A", "References (Phase 2)")]
PHASE1_OWNER = {1: "M1", 2: "M1", 3: "M1", 4: "M2", 5: "M2", 6: "M3", 7: "M1", 8: "M1"}
LABEL = re.compile(r"\b(Figure|Fig\.|Table) ([A-C]?\d+(?:\.\d+)?[a-z]?)\b")
COVER = [("Problem introduction; dataset description", "1, 2"), ("Data visualisation, analysis and preprocessing", "3; before and after reduction and clustering: 5.3, 9"),
         ("Clustering: hierarchical, K-means, fuzzy c-means, SOM, DBSCAN", "9"), ("Linear feature reduction: PCA, LDA, SVD", "4"),
         ("Non-linear feature reduction: Kernel PCA, SNE, t-SNE, UMAP, MDS, Isomap, LLE", "5"),
         ("Feature selection: filter, wrapper, embedded, GA and other metaheuristics", "6"),
         ("MLP: feedforward and feedback, compared with RBF", "7, 10"), ("RBF, with metaheuristic parameter tuning", "10, 13"), ("LVQ (competitive learning)", "11, 13"), ("ANFIS", "12"),
         ("Model evaluation: 80/20 split, K-fold, all metrics, confusion matrices, over- and underfitting", "8, 14"), ("Comparison with other studies", "6.8, 15")]


def heading_level(p):
    m = re.fullmatch(r"Heading (\d)", p.style.name)
    return int(m.group(1)) if m else None


def cut(name, title, number):
    """The part of a section file under one Heading 1, with numbered headings."""
    doc = Document(SECTIONS / f"{name}_sections.docx")
    keep, found, sub = False, False, 0
    for el in list(doc.element.body):
        if el.tag == qn("w:sectPr"):
            continue
        p = Paragraph(el, doc) if el.tag == qn("w:p") else None
        level = heading_level(p) if p is not None else None
        if level == 1:
            keep = p.text.startswith(title)
            found |= keep
        if not keep:
            doc.element.body.remove(el)
        elif level and number:
            sub += level == 2
            p.runs[0].text = (f"{number}. " if level == 1 else f"{number}.{sub} ") + p.runs[0].text
    assert found, f"{name}: no section '{title}'"
    return doc


def paragraphs(doc):
    for el in doc.element.body.iter(qn("w:p")):
        yield Paragraph(el, doc)


def tag_labels(doc, owner):
    """Mark every figure/table label with its source file, e.g. 'Figure 3' -> '<<Figure|M1|3>>'."""
    here = owner(None)
    for p in paragraphs(doc):
        if heading_level(p) == 1:
            here = owner(p.text)
        for r in p.runs:
            if LABEL.search(r.text):
                r.text = LABEL.sub(lambda m: f"<<{'Table' if m[1] == 'Table' else 'Figure'}|{here}|{m[2]}>>", r.text)


def number_labels(doc):
    """Number captions in reading order, then point every mention at its caption."""
    tag, new, count = re.compile(r"<<(Figure|Table)\|(\w+)\|([\w.]+)>>"), {}, {"Figure": 0, "Table": 0}
    for p in paragraphs(doc):
        m = tag.match(p.text)
        if m and p.text[m.end():].startswith("."):
            assert m.groups() not in new, f"two captions for {m.groups()}"
            count[m[1]] += 1
            new[m.groups()] = f"{m[1]} {count[m[1]]}"
    for p in paragraphs(doc):
        for r in p.runs:
            if "<<" in r.text:
                r.text = tag.sub(lambda m: new[m.groups()], r.text)      # KeyError = a mention without a caption
    assert not any("<<" in p.text for p in paragraphs(doc))
    return count


def tidy(doc, max_w=6.0, max_h=7.7):
    """Layout only: shrink pictures that do not fit the page, keep pictures with their captions and table headers with their rows."""
    for ext in doc.element.body.iter(qn("wp:extent")):
        w, h = int(ext.get("cx")), int(ext.get("cy"))
        k = min(1, max_w * 914400 / w, max_h * 914400 / h)
        if k < 1:
            inner = [e for e in ext.getparent().iter(qn("a:ext")) if e.get("cx")]
            for e in [ext, *inner]:
                e.set("cx", str(int(int(e.get("cx")) * k))); e.set("cy", str(int(int(e.get("cy")) * k)))
    for p in paragraphs(doc):
        if p._p.find(f".//{qn('wp:extent')}") is not None or re.match(r"Table \d+\.", p.text):
            p.paragraph_format.keep_with_next = True
    for t in doc.tables:
        whole = len(t.rows) <= 22
        for row in t.rows[:-1] if whole else t.rows[:3]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
        pr = t.rows[0]._tr.get_or_add_trPr()
        if pr.find(qn("w:tblHeader")) is None:
            pr.append(OxmlElement("w:tblHeader"))


def phase1_owner():
    state = {"o": None}

    def owner(text):
        m = re.match(r"\s*(\d+)\.", text or "")
        if m:
            state["o"] = PHASE1_OWNER[int(m[1])]
        return state["o"]
    return owner


def field(par, code):
    for kind, text in (("begin", None), (None, code), ("separate", None), ("text", "Right-click and choose Update Field"), ("end", None)):
        r = par.add_run()
        if kind in ("begin", "separate", "end"):
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind); r._r.append(el)
        elif kind == "text":
            r.text = text
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text; r._r.append(el)


def front_matter(doc):
    """Title page, cover-sheet map and contents, moved in front of section 1."""
    first = doc.element.body[0]
    made = []

    def par(text="", size=11, bold=False, center=False, before=0, after=6):
        p = doc.add_paragraph(); made.append(p._p)
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
        if center:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if text:
            r = p.add_run(text); r.font.size, r.bold = Pt(size), bold
        return p

    def grid(rows, widths):
        t = doc.add_table(rows=0, cols=len(widths)); t.style = "Table Grid"; t.autofit = False; made.append(t._tbl)
        for k, row in enumerate(rows):
            for c, v, w in zip(t.add_row().cells, row, widths):
                c.text, c.width = v, w
                c.paragraphs[0].paragraph_format.space_after = Pt(2)
                c.paragraphs[0].runs[0].bold = k == 0
        for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(int(w.inches * 1440)))
        t.alignment = 1


    par("Egypt-Japan University of Science and Technology (E-JUST)", 12, center=True, before=90)
    par("New Trends in Data Science (AID427)", 12, center=True, after=40)
    par("ECG-Net: Classifying Heart Conditions from 12-Lead ECG Records", 24, True, True, after=14)
    par("Project documentation, Phases 1 and 2", 14, center=True, after=40)
    grid([("ID", "Name"), ("320230004", "Malak Abuelgheit"), ("320230018", "Nour Ashry"), ("320230026", "Youssef Elmegharbel")], [Inches(1.6), Inches(2.8)])
    par("December 2026", 12, center=True, before=40)
    par("Where to find each cover-sheet item", 14, True, after=6).paragraph_format.page_break_before = True
    par("Sections 1 to 8 are the Phase 1 report. Sections 9 to 16 cover Phase 2.")
    grid([("Cover-sheet item", "Section")] + COVER, [Inches(4.3), Inches(1.7)])
    par("Contents", 14, True, after=6).paragraph_format.page_break_before = True
    field(par(), 'TOC \\o "1-2" \\h \\z \\u')
    for el in made:
        first.addprevious(el)
    p1 = next(p for p in doc.paragraphs if heading_level(p) == 1)
    p1.paragraph_format.page_break_before = True


def footer(doc):
    s = doc.sections[0]
    p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.different_first_page_header_footer = True
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    field(p, "PAGE")


def update_in_word(path: Path):
    """Let Word fill in the contents and page numbers. Uses its own hidden Word window."""
    ps = f"""$w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
try {{ $d = $w.Documents.Open('{path}'); foreach ($t in $d.TablesOfContents) {{ $t.Update() }}; $d.Save(); 'pages: ' + $d.ComputeStatistics(2); $d.Close(0) }} finally {{ $w.Quit() }}"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(r.stdout.strip() or f"Contents not updated (open in Word and press F9): {r.stderr.strip()[:300]}")


if __name__ == "__main__":
    master = Document(ROOT / "report" / "phase1_report.docx")
    tag_labels(master, phase1_owner())
    comp = Composer(master)
    for number, name, title in PLAN:
        doc = cut(name, title, number)
        tag_labels(doc, lambda _t, n=name: n)
        next(p for p in doc.paragraphs if heading_level(p) == 1).paragraph_format.page_break_before = True
        comp.append(doc)
    count = number_labels(master)
    tidy(master)
    front_matter(master)
    footer(master)
    comp.save(str(OUT))
    print(OUT, count)
    update_in_word(OUT)
