"""Slide-building helpers that reproduce the ConsultTrace proposal's visual language (python-pptx).

Geometry and typography were measured from slides/proposal/ConsultTrace_Project_Proposal.pptx:
title 29 pt bold navy at (0.60, 0.46) in; subtitle 14 pt slate at (0.62, 1.10); divider at y = 1.57 in;
footer 10 pt grey at y = 7.10 in; page number 11 pt at x = 12.35 in; cards #F5F8FA / #EAF5F4 with #DEE7EB borders.
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
FONT = "Aptos"
NAVY, DARK, SLATE, GREY = "122538", "243648", "64748B", "7D8A94"
PANEL, PANEL_TEAL, BORDER, BORDER_TEAL = "F5F8FA", "EAF5F4", "DEE7EB", "CEE2E1"
TEAL, AMBER, WHITE = "138A90", "DEA548", "FFFFFF"
LABEL_COLORS = {"CRITICAL": "26715E", "HISTORY": "B45B52", "RULED_OUT": "C08A2E", "DONE_INPATIENT": "8C5A9E",
                "INPATIENT_PLAN": "3B6FB6", "OTHER": "8A96A3"}
CHIP_TEXT = {"RULED_OUT": "8F6416", "OTHER": "5F6B76"}  # darker text variants on the light chip fill (contrast >= 4.5:1)
MIN_PT = 11  # audience-readable text on main slides; smaller text is reported by Deck.warnings
SPLIT_NAMES = {  # one naming table for the deck, the results figures and the EDA figures
    "train": "Synthetic train", "dev": "Synthetic dev", "test_id": "Synthetic test (unseen archetypes)",
    "test_ood_generator": "Held-out writer (Qwen3.6)", "test_ood_specialty": "Held-out specialties",
    "real_dev": "Real dev", "real_test": "Real test"}
SPLIT_SHORT = {"train": "Syn. train", "dev": "Syn. dev", "test_id": "Syn. test", "test_ood_generator": "Held-out writer",
               "test_ood_specialty": "Held-out specialties", "real_dev": "Real dev", "real_test": "Real test"}
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
LABEL_NAMES = {"CRITICAL": "CRITICAL", "HISTORY": "HISTORY", "RULED_OUT": "RULED OUT", "DONE_INPATIENT": "DONE IN HOSPITAL",
               "INPATIENT_PLAN": "IN-HOSPITAL PLAN", "OTHER": "OTHER"}


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def _cell_borders(cell, color: str, width_emu: int = 9525) -> None:
    """Thin light borders on all four sides of a table cell (the default grid is black)."""
    from lxml import etree
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, qn(tag), w=str(width_emu), cap="flat", cmpd="sng", algn="ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
    # schema order: borders must precede the cell fill element
    fill = tcPr.find(qn("a:solidFill"))
    if fill is not None:
        tcPr.remove(fill)
        tcPr.append(fill)


class Deck:
    def __init__(self, footer: str, template: Path = ROOT / "slides" / "proposal" / "ConsultTrace_Project_Proposal.pptx"):
        self.prs = Presentation(str(template))
        sldIdLst = self.prs.slides._sldIdLst
        for sldId in list(sldIdLst):  # drop the proposal's slides, keep master/theme/size
            self.prs.part.drop_rel(sldId.rId)
            sldIdLst.remove(sldId)
        self.layout = self.prs.slide_layouts[0]
        self.footer = footer
        self.n = 0
        self.titles: list[tuple[object, str]] = []  # (slide, title) for talk-note attachment
        self.keys: list[tuple[object, str]] = []  # (slide, "builder_function#k") — talk scripts are keyed by builder, not title
        self.key = None  # set by the caller to the builder function's name before it adds slides
        self.warnings: list[str] = []
        self.backup = False  # set True before adding backup slides (hidden in the slide show; no font-size warnings there)

    # ------------------------------------------------------------------ primitives
    def text(self, slide, x, y, w, h, text, size=14, bold=False, color=DARK, align="l", italic=False,
             anchor="t", font=FONT, wrap=True, line_spacing=None, space_after=None):
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = wrap
        tf.margin_left = tf.margin_right = Inches(0.04)
        tf.margin_top = tf.margin_bottom = Inches(0.02)
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        paras = text if isinstance(text, list) else [text]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            if line_spacing:
                p.line_spacing = line_spacing
            if space_after is not None:
                p.space_after = Pt(space_after)
            runs = para if isinstance(para, list) else [para]
            for r in runs:
                if isinstance(r, str):
                    r = {"t": r}
                if not self.backup and r.get("size", size) < MIN_PT and r["t"].strip() and not getattr(self, "_quiet", False):
                    self.warnings.append(f"slide {self.n}: {r.get('size', size)} pt text: {r['t'][:40]!r}")
                run = p.add_run()
                run.text = r["t"]
                f = run.font
                f.name = r.get("font", font)
                f.size = Pt(r.get("size", size))
                f.bold = r.get("bold", bold)
                f.italic = r.get("italic", italic)
                f.color.rgb = rgb(r.get("color", color))
        return tb

    def rect(self, slide, x, y, w, h, fill=PANEL, border=BORDER, radius=True, line_w=0.9, shape=None):
        shp = slide.shapes.add_shape(shape or (MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE),
                                     Inches(x), Inches(y), Inches(w), Inches(h))
        if radius and shape is None:
            shp.adjustments[0] = 0.06 if min(w, h) > 1.2 else 0.12
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = rgb(fill)
        else:
            shp.fill.background()
        if border:
            shp.line.color.rgb = rgb(border)
            shp.line.width = Pt(line_w)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def line(self, slide, x1, y1, x2, y2, color=BORDER, width=1.0):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(width)
        return ln

    def arrow(self, slide, x, y, w, h, color=TEAL):
        a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = rgb(color)
        a.line.fill.background()
        a.shadow.inherit = False
        return a

    def image(self, slide, path, x, y, w=None, h=None):
        kw = {}
        if w is not None:
            kw["width"] = Inches(w)
        if h is not None:
            kw["height"] = Inches(h)
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)

    def _register(self, slide) -> None:
        k = self.key or "unkeyed"
        n_same = sum(1 for _, kk in self.keys if kk.split("#")[0] == k)
        self.keys.append((slide, f"{k}#{n_same + 1}"))
        # the builder key is stored as the slide's name inside the PPTX (report/export_visuals finds slides by it)
        slide._element.cSld.set("name", f"{k}#{n_same + 1}")
        if self.backup:
            slide._element.set("show", "0")  # hidden in the slide show; the PDF export keeps it (scripts/render_slides.sh)

    def notes(self, slide, text: str) -> None:
        slide.notes_slide.notes_text_frame.text = text

    def prepend_talk(self, slide, talk: str) -> None:
        """Speaker notes = talk script first, then the existing source/provenance notes."""
        old = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        slide.notes_slide.notes_text_frame.text = f"SAY: {talk}" + (f"\n\nSOURCES / DETAILS: {old}" if old else "")

    # ------------------------------------------------------------------ composite elements
    def card(self, slide, x, y, w, h, title=None, body=None, fill=PANEL, border=BORDER, title_size=15, body_size=13,
             title_color=NAVY, kicker=None):
        self.rect(slide, x, y, w, h, fill=fill, border=border)
        ty = y + 0.14
        if kicker:
            self.text(slide, x + 0.18, ty, w - 0.36, 0.25, kicker, size=10.5, bold=True, color=TEAL)
            ty += 0.27
        if title:
            self.text(slide, x + 0.18, ty, w - 0.36, 0.34, title, size=title_size, bold=True, color=title_color)
            ty += 0.40 if title_size <= 16 else 0.48
        if body is not None:
            self.text(slide, x + 0.18, ty, w - 0.36, max(0.3, y + h - ty - 0.1), body, size=body_size, color=DARK)

    def chip(self, slide, x, y, w, label, h=0.3, size=11):
        col = CHIP_TEXT.get(label, LABEL_COLORS.get(label, TEAL))
        self.rect(slide, x, y, w, h, fill="F3F6F8", border="F3F6F8")
        self.text(slide, x, y, w, h, LABEL_NAMES.get(label, label), size=size, bold=True, color=col, align="c", anchor="m")

    def bullets(self, slide, x, y, w, h, items, size=14, color=DARK, bullet="•", gap=4):
        paras = []
        for it in items:
            if isinstance(it, tuple):  # (bold lead, rest)
                paras.append([{"t": f"{bullet} ", "color": TEAL, "bold": True}, {"t": it[0], "bold": True, "color": NAVY},
                              {"t": it[1]}])
            else:
                paras.append([{"t": f"{bullet} ", "color": TEAL, "bold": True}, {"t": it}])
        return self.text(slide, x, y, w, h, paras, size=size, color=color, space_after=gap)

    def table(self, slide, x, y, w, rows, col_w=None, font=11, header_fill=NAVY, row_h=0.32, header_font=None,
              bold_first_col=False, highlight_rows=(), align=None, zebra=True, header_h=None):
        nr, nc = len(rows), len(rows[0])
        if not self.backup and font < MIN_PT:
            self.warnings.append(f"slide {self.n}: table at {font} pt")
        shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * (nr - 1) + (header_h or row_h)))
        tbl = shp.table
        style = tbl._tbl.tblPr.find(qn("a:tableStyleId"))
        if style is not None:
            style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # 'No Style, Table Grid'
        if col_w:
            tot = sum(col_w)
            for i, cw in enumerate(col_w):
                tbl.columns[i].width = Emu(int(Inches(w) * cw / tot))
        for r in range(nr):
            tbl.rows[r].height = Inches(header_h if (r == 0 and header_h) else row_h)
            for c in range(nc):
                cell = tbl.cell(r, c)
                val = rows[r][c]
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                spec = val if isinstance(val, dict) else {"t": str(val)}
                p = tf.paragraphs[0]
                parts = str(spec["t"]).split("\n")  # a real line break (<a:br/>), not a raw newline inside one run
                runs = []
                for j, part in enumerate(parts):
                    if j:
                        p.add_line_break()
                    run = p.add_run()
                    run.text = part
                    runs.append(run)
                for run in runs:
                    run.font.name = FONT
                    if r == 0:
                        run.font.size = Pt(header_font or font)
                        run.font.bold = True
                        run.font.color.rgb = rgb(WHITE)
                    else:
                        run.font.size = Pt(spec.get("size", font))
                        run.font.bold = spec.get("bold", (bold_first_col and c == 0) or (r in highlight_rows))
                        run.font.color.rgb = rgb(spec.get("color", NAVY if (bold_first_col and c == 0) else DARK))
                if r == 0:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = rgb(header_fill)
                else:
                    fill = spec.get("fill") or ("E3F1EF" if r in highlight_rows else (PANEL if (zebra and r % 2 == 0) else WHITE))
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = rgb(fill)
                _cell_borders(cell, BORDER)
                al = align[c] if align else ("l" if c == 0 else "c")
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[al]
        return shp

    # ------------------------------------------------------------------ slide templates
    def title_slide(self, title, subtitle_lines, course_line, names, footer_line):
        s = self.prs.slides.add_slide(self.layout)
        self.titles.append((s, "TITLE"))
        self._register(s)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = rgb(NAVY)
        self.rect(s, 0, 0, 0.16, 7.5, fill=TEAL, border=None, radius=False)
        self.text(s, 0.9, 1.6, 10.8, 0.95, title, size=48, bold=True, color=WHITE)
        self.text(s, 0.9, 2.74, 10.9, 1.27, subtitle_lines, size=26, color="DDECEC")
        self.line(s, 0.93, 4.51, 6.63, 4.51, color=AMBER, width=3.0)
        self.text(s, 0.9, 4.82, 10.6, 0.37, course_line, size=18, color="C7D4DB")
        self.text(s, 0.9, 5.28, 10.6, 0.36, names, size=16, color="C7D4DB")
        self.text(s, 0.9, 6.82, 9.3, 0.28, footer_line, size=12, color="AEBBC6")
        self.n += 1
        return s

    def content_slide(self, title, subtitle=None, section=None):
        s = self.prs.slides.add_slide(self.layout)
        self.n += 1
        self.titles.append((s, title))
        self._register(s)
        tsize = 29 if len(title) <= 56 else (26 if len(title) <= 64 else 23)  # keep titles on one line
        self.text(s, 0.6, 0.46, 12.0, 0.58, title, size=tsize, bold=True, color=NAVY)
        if subtitle:
            ssize = 14 if len(subtitle) <= 128 else 12.5  # one line under the title; the divider sits at 1.57 in
            if len(subtitle) > 145:
                self.warnings.append(f"slide {self.n}: subtitle too long ({len(subtitle)} chars) — it will wrap onto the divider")
            self.text(s, 0.62, 1.1, 11.9, 0.42, subtitle, size=ssize, color=SLATE)
        self.line(s, 0.63, 1.57, 12.63, 1.57, color=BORDER, width=1.0)
        foot = self.footer + (f"  ·  {section}" if section else "")
        self._quiet = True  # footer and page number are exempt from the minimum-size check
        self.text(s, 0.62, 7.1, 9.3, 0.22, foot, size=10, color=GREY)
        self.text(s, 12.25, 7.09, 0.45, 0.25, str(self.n), size=11, color=GREY, align="r")
        self._quiet = False
        return s

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
