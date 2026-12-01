"""Extract slide text, speaker notes, and optional slide PNGs from .pptx files."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


@dataclass(frozen=True)
class SlideContent:
    """Extracted text, speaker notes, and optional rendered PNG path for one slide."""

    source_file: str
    slide_number: int
    title: str
    body_lines: list[str]
    speaker_notes: str
    image_path: str | None = None


def _slide_index(member_name: str, prefix: str) -> int:
    match = re.search(rf"{re.escape(prefix)}(\d+)\.xml$", member_name)
    return int(match.group(1)) if match else 0


def _collect_xml_texts(xml_bytes: bytes) -> list[str]:
    root = ET.fromstring(xml_bytes)
    lines: list[str] = []
    for para in root.iter(f"{A_NS}p"):
        runs = [node.text for node in para.iter(f"{A_NS}t") if node.text]
        text = "".join(runs).strip()
        if text:
            lines.append(text)
    return lines


def extract_pptx_text(pptx_path: str | Path) -> list[SlideContent]:
    """Extract slides and speaker notes via python-pptx or stdlib OOXML fallback."""
    path = Path(pptx_path)
    try:
        from pptx import Presentation  # type: ignore

        prs = Presentation(str(path))
        slides: list[SlideContent] = []
        for idx, slide in enumerate(prs.slides, start=1):
            lines: list[str] = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if text:
                            lines.append(text)
            notes = ""
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
            title = lines[0] if lines else f"Slide {idx}"
            slides.append(
                SlideContent(
                    source_file=path.name,
                    slide_number=idx,
                    title=title,
                    body_lines=lines,
                    speaker_notes=notes,
                )
            )
        return slides
    except ImportError:
        pass

    # Pure-stdlib OOXML fallback so extraction and tests work without python-pptx
    with zipfile.ZipFile(path, "r") as zf:
        slide_files = sorted(
            (m for m in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", m)),
            key=lambda m: _slide_index(m, "slide"),
        )
        note_files = {
            _slide_index(m, "notesSlide"): m
            for m in zf.namelist()
            if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", m)
        }
        slides = []
        for idx, member in enumerate(slide_files, start=1):
            lines = _collect_xml_texts(zf.read(member))
            notes_member = note_files.get(idx)
            notes = "\n".join(_collect_xml_texts(zf.read(notes_member))) if notes_member else ""
            title = lines[0] if lines else f"Slide {idx}"
            slides.append(
                SlideContent(
                    source_file=path.name,
                    slide_number=idx,
                    title=title,
                    body_lines=lines,
                    speaker_notes=notes,
                )
            )
        return slides


def render_pptx_to_pngs(pptx_path: str | Path, output_dir: str | Path) -> list[Path]:
    """Render PPTX slides to PNGs via LibreOffice + pdftoppm when installed (e.g. Colab)."""
    soffice = shutil.which("libreoffice") or shutil.which("soffice")
    pdftoppm = shutil.which("pdftoppm")
    if not soffice or not pdftoppm:
        return []

    path = Path(pptx_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(path)],
            check=True,
            capture_output=True,
        )
        pdf_path = Path(tmp) / f"{path.stem}.pdf"
        if not pdf_path.is_file():
            return []
        prefix = out / f"{path.stem}_slide"
        subprocess.run(
            [pdftoppm, "-png", "-r", "150", str(pdf_path), str(prefix)],
            check=True,
            capture_output=True,
        )
    return sorted(out.glob(f"{path.stem}_slide-*.png"))
