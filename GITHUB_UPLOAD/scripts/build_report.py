"""Render ``reports/report.md`` as a Word document with the figures embedded.

    python scripts/build_report.py

The markdown file is the single source of truth for the report text; this
script converts it so the submission can be handed in as a .docx (and printed
to PDF).  It understands the subset of markdown used in the report: headings,
paragraphs, bullet and numbered lists, pipe tables, images, block quotes,
fenced code, and inline bold / italic / code.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from city_power import config  # noqa: E402

try:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
except ImportError:  # pragma: no cover
    raise SystemExit("python-docx is required:  pip install python-docx")


IMAGE_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")
HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<text>.*)$")
BULLET_RE = re.compile(r"^\s*[-*]\s+(?P<text>.*)$")
NUMBER_RE = re.compile(r"^\s*\d+\.\s+(?P<text>.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


def add_runs(paragraph, text: str) -> None:
    """Write inline markdown (**bold**, *italic*, `code`) into a paragraph."""

    token = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)")

    for part in token.split(text):
        if not part:
            continue

        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(8.5)
        else:
            paragraph.add_run(part)


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def add_table(document, rows: list[list[str]]) -> None:
    header, *body = rows

    table = document.add_table(rows=1, cols=len(header))
    table.style = "Light Grid Accent 1"

    for cell, text in zip(table.rows[0].cells, header):
        cell.text = ""
        run = cell.paragraphs[0].add_run(text)
        run.bold = True
        run.font.size = Pt(8.5)

    for row in body:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = ""
            run = cell.paragraphs[0].add_run(text)
            run.font.size = Pt(8.5)
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)


def add_image(document, path: Path, caption: str) -> None:
    if not path.exists():
        print(f"  ! missing figure: {path}")
        return

    document.add_picture(str(path), width=Inches(6.4))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    if caption:
        para = document.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(caption)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0x40, 0x40, 0x40)


def configure(document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(9.5)
    style.paragraph_format.space_after = Pt(3)
    style.paragraph_format.line_spacing = 1.0

    # Word's stock heading styles reserve a lot of vertical space before each
    # heading.  Across nineteen headings that alone costs the best part of a
    # page, so the spacing is tightened here rather than by cutting content.
    heading_sizes = {"Heading 1": 15, "Heading 2": 12, "Heading 3": 11, "Heading 4": 10}
    for name, size in heading_sizes.items():
        try:
            heading = document.styles[name]
        except KeyError:  # pragma: no cover
            continue
        heading.font.name = "Calibri"
        heading.font.size = Pt(size)
        heading.font.bold = True
        heading.paragraph_format.space_before = Pt(6)
        heading.paragraph_format.space_after = Pt(2)
        heading.paragraph_format.keep_with_next = True

    for section in document.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)


def convert(markdown_path: Path, output_path: Path) -> None:
    document = Document()
    configure(document)

    lines = markdown_path.read_text(encoding="utf-8").splitlines()

    i = 0
    in_code = False
    code_buffer: list[str] = []

    while i < len(lines):
        line = lines[i]

        # fenced code
        if line.strip().startswith("```"):
            if in_code:
                para = document.add_paragraph()
                run = para.add_run("\n".join(code_buffer))
                run.font.name = "Consolas"
                run.font.size = Pt(8.5)
                para.paragraph_format.left_indent = Inches(0.25)
                code_buffer = []
            in_code = not in_code
            i += 1
            continue

        if in_code:
            code_buffer.append(line)
            i += 1
            continue

        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            i += 1
            continue

        if stripped == "<PAGEBREAK>":
            document.add_page_break()
            i += 1
            continue

        image = IMAGE_RE.match(stripped)
        if image:
            raw = image.group("path")
            path = (markdown_path.parent / raw).resolve()
            add_image(document, path, image.group("alt"))
            i += 1
            continue

        heading = HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group("hashes"))
            text = heading.group("text").strip()
            if level == 1:
                para = document.add_heading(text, level=1)
            else:
                para = document.add_heading(text, level=min(level, 4))
            for run in para.runs:
                run.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
            i += 1
            continue

        # pipe table
        if stripped.startswith("|") and i + 1 < len(lines) and TABLE_SEP_RE.match(lines[i + 1]):
            rows = [split_row(stripped)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            add_table(document, rows)
            continue

        bullet = BULLET_RE.match(line)
        if bullet:
            para = document.add_paragraph(style="List Bullet")
            add_runs(para, bullet.group("text"))
            i += 1
            continue

        number = NUMBER_RE.match(line)
        if number:
            para = document.add_paragraph(style="List Number")
            add_runs(para, number.group("text"))
            i += 1
            continue

        if stripped.startswith(">"):
            para = document.add_paragraph()
            para.paragraph_format.left_indent = Inches(0.3)
            run_text = stripped.lstrip("> ").strip()
            add_runs(para, run_text)
            for run in para.runs:
                run.italic = True
            i += 1
            continue

        para = document.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(para, stripped)
        i += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)

    print(f"Report written to {output_path}")


def main() -> None:
    markdown_path = config.REPORT_DIR / "report.md"
    if not markdown_path.exists():
        raise SystemExit(f"{markdown_path} not found")

    convert(markdown_path, config.REPORT_DIR / "report.docx")


if __name__ == "__main__":
    main()
