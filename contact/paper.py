"""Typeset the paper from its Markdown source, preserving live vector chart text."""

import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK = "#122e43"
BLUE = "#335b8a"
MUTED = "#506678"
TEAL = "#006d65"
W, H = 612, 792
M = 50


def chart(c, path, y):
    root = ElementTree.parse(path).getroot()
    scale = (W - 2 * M) / float(root.attrib["width"])
    height = float(root.attrib["height"]) * scale
    c.saveState()
    c.translate(M, H - y)
    c.scale(scale, scale)
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        a = el.attrib

        def number(k):
            return float(a[k])

        if tag == "text":
            c.setFillColor(a["fill"])
            c.setFont(
                "Bold" if int(a["font-weight"]) > 500 else "Sans", number("font-size")
            )
            draw = {
                "middle": c.drawCentredString,
                "start": c.drawString,
                "end": c.drawRightString,
            }[a["text-anchor"]]
            draw(number("x"), -number("y"), el.text)
        if tag == "line":
            c.setStrokeColor(a["stroke"])
            c.setLineWidth(number("stroke-width"))
            c.line(number("x1"), -number("y1"), number("x2"), -number("y2"))
        if tag == "circle":
            c.setFillColor(a["fill"])
            c.setStrokeColor("white")
            c.setLineWidth(1.5)
            c.circle(number("cx"), -number("cy"), number("r"), stroke=1, fill=1)
        if tag == "rect":
            c.setFillColor(a["fill"])
            c.rect(0, -height / scale, 960, height / scale, stroke=0, fill=1)
    c.restoreState()
    return y + height + 12


def make(fontdir: Path):
    for label, name in [
        ("Sans", "arial.ttf"),
        ("Bold", "arialbd.ttf"),
        ("Text", "georgia.ttf"),
        ("Title", "georgiab.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(label, str(fontdir / name)))
    pages = Path("PAPER.md").read_text(encoding="utf8").split("<!-- page -->")
    c = Canvas("Paper.pdf", pagesize=(W, H), invariant=1)
    c.setTitle(pages[0].splitlines()[0][2:])
    c.setAuthor("Cue Audit")
    for i, page in enumerate(pages, 1):
        c.setFont("Bold", 9)
        c.setFillColor(TEAL)
        c.drawString(
            M,
            H - 39,
            "CUE AUDIT     /     RESEARCH REPORT                                      PRIVACY   &   MODEL BEHAVIOR",
        )
        c.drawRightString(W - M, H - 39, "3.3")
        c.setStrokeColor("#b8cdd7")
        c.line(M, H - 49, W - M, H - 49)
        c.line(M, 47, W - M, 47)
        c.setFillColor(MUTED)
        c.setFont("Sans", 9)
        c.drawString(M, 31, "github.com/ianjkim08/cue-audit    /    December 2026")
        c.linkURL("https://github.com/ianjkim08/cue-audit", (M, 25, 300, 42))
        c.drawRightString(W - M, 31, f"{i}    /    {len(pages)}")
        y = 67
        for line in page.strip().splitlines():
            if not line:
                continue
            if line.startswith("!["):
                y = chart(c, line.split("](")[1][:-1], y + 3)
                continue
            face, size, leading, color, pad = "Text", 10.7, 15.6, INK, 8
            for prefix, style in [
                ("# ", ("Title", 23, 28, INK, 13)),
                ("## ", ("Title", 18, 23, INK, 13)),
                ("### ", ("Bold", 12, 16, TEAL, 4)),
                ("> ", ("Sans", 11, 15, BLUE, 8)),
                ("_", ("Sans", 9.8, 13, MUTED, 10)),
            ]:
                if line.startswith(prefix):
                    line = line[len(prefix) :].rstrip("_")
                    face, size, leading, color, pad = style
                    break
            links = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", line)
            if links:
                assert len(links) == 1
                line = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", line)
                color = BLUE
            if face == "Title":
                c.bookmarkPage(str(i))
                c.addOutlineEntry(line, str(i))
            top = y
            c.setFont(face, size)
            c.setFillColor(color)
            for s in simpleSplit(line, face, size, W - 2 * M):
                assert c.stringWidth(s, face, size) <= W - 2 * M + 1
                c.drawString(M, H - y - size, s)
                y += leading
            if links:
                c.linkURL(links[0][1], (M, H - y, W - M, H - top))
            y += pad
        print(i, round(y))
        assert y - pad <= 735, (i, y)
        c.showPage()
    c.save()


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "C:/Windows/Fonts"))
    if len(sys.argv) > 2:
        from pypdf import PdfWriter

        w = PdfWriter()
        w.append("Paper.pdf")
        w.append(sys.argv[2])
        w.write("Technical-report.pdf")
