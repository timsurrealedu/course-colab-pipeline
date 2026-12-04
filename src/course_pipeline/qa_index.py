"""Portable SQLite FTS5 course knowledge index for verbatim, GUI, and whiteboard Q&A."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


def build_course_index(bundle: dict[str, Any], db_path: str | Path) -> Path:
    """Index slides, verbatim transcript segments, GUI steps, and whiteboards into SQLite FTS5."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    conn = sqlite3.connect(str(target))
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE knowledge_fts USING fts5(
                kind,
                source,
                timestamp_sec,
                title,
                body,
                asset_path
            )
            """
        )

        rows: list[tuple[str, str, str, str, str, str]] = []
        for slide in bundle.get("slides", []):
            body = "\n".join(slide.get("body_lines", []))
            if slide.get("speaker_notes"):
                body = f"{body}\nNotes: {slide['speaker_notes']}".strip()
            rows.append((
                "slide",
                str(slide.get("source_file", "")),
                str(slide.get("slide_number", 0)),
                str(slide.get("title", "")),
                body,
                str(slide.get("image_path") or ""),
            ))

        for seg in bundle.get("transcript_segments", []):
            rows.append((
                "verbatim",
                str(seg.get("source_video", "")),
                str(seg.get("start_sec", 0)),
                f"t={seg.get('start_sec', 0)}s-{seg.get('end_sec', 0)}s",
                str(seg.get("text", "")),
                "",
            ))

        for gui in bundle.get("gui_steps", []):
            parts = [str(gui.get("instructions", ""))]
            if gui.get("cmd"):
                parts.append(f"Command: {gui['cmd']}")
            if gui.get("trap"):
                parts.append(f"Trap: {gui['trap']}")
            rows.append((
                "gui_step",
                str(gui.get("source_video", "")),
                str(gui.get("timestamp_sec", 0)),
                str(gui.get("app_name", "GUI")),
                "\n".join(p for p in parts if p),
                str(gui.get("image_path") or ""),
            ))

        for wb in bundle.get("whiteboards", []):
            parts = [str(wb.get("transcription", ""))]
            if wb.get("trap"):
                parts.append(f"Trap: {wb['trap']}")
            rows.append((
                "whiteboard",
                str(wb.get("source_video", "")),
                str(wb.get("timestamp_sec", 0)),
                str(wb.get("topic", "Whiteboard")),
                "\n".join(p for p in parts if p),
                str(wb.get("image_path") or ""),
            ))

        conn.executemany(
            "INSERT INTO knowledge_fts(kind, source, timestamp_sec, title, body, asset_path) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
        return target
    finally:
        conn.close()


def query_course_index(db_path: str | Path, query: str, limit: int = 8) -> list[dict[str, str]]:
    """Run full-text search across slides, verbatim lecture quotes, GUI steps, and whiteboards."""
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(
            """
            SELECT kind, source, timestamp_sec, title, body, asset_path
            FROM knowledge_fts
            WHERE knowledge_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        )
        cols = ["kind", "source", "timestamp_sec", "title", "body", "asset_path"]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or query a Course Knowledge SQLite FTS5 index.")
    parser.add_argument("--db", required=True, help="Path to course_kb.sqlite")
    parser.add_argument("--bundle", help="Optional bundle JSON to build the index from")
    parser.add_argument("--query", help="Search query")
    args = parser.parse_args()

    if args.bundle:
        bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
        build_course_index(bundle, args.db)
    if args.query:
        hits = query_course_index(args.db, args.query)
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
