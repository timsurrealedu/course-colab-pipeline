"""Google Drive folder discovery and structured course video downloader."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_DEST_ROOT = Path("/home/timsurreal/Documents/Workspace/University/BINUS/Sem3/uas")
DEFAULT_LAB_COURSES = frozenset({"comphys", "netpentest"})

COURSE_ALIASES: dict[str, str] = {
    "comptech": "comptech",
    "compilation techniques": "comptech",
    "compilation technique": "comptech",
    "compilers": "comptech",
    "comphys": "comphys",
    "computational physics": "comphys",
    "scie6063": "comphys",
    "netpentest": "netpentest",
    "network penetration testing": "netpentest",
    "pentest": "netpentest",
    "ai": "ai",
    "artificial intelligence": "ai",
    "ada": "ada",
    "algorithm design and analysis": "ada",
    "algorithm design": "ada",
    "pdm": "pdm",
    "program design methods": "pdm",
}

VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
SLIDE_EXTENSIONS = frozenset({".pptx", ".ppt", ".pdf"})


def extract_folder_id(url_or_id: str) -> str:
    """Extract a Google Drive folder or file ID from a URL or return raw ID."""
    value = url_or_id.strip()
    match = re.search(r"/folders/([a-zA-Z0-9_-]+)", value)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", value)
    if match:
        return match.group(1)
    return value


def normalize_course_name(raw_name: str, aliases: dict[str, str] | None = None) -> str:
    """Map a Drive folder name or code to a canonical lowercase course slug."""
    table = {**COURSE_ALIASES, **(aliases or {})}
    cleaned = re.sub(r"\s+", " ", raw_name).strip().lower()
    if cleaned in table:
        return table[cleaned]
    for key, slug in table.items():
        if key in cleaned:
            return slug
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")
    return slug or "course"


def classify_stream_kind(folder_name: str, course_slug: str, lab_courses: frozenset[str] = DEFAULT_LAB_COURSES) -> str:
    """Decide whether a subfolder maps to 'labvids' or 'classvids'."""
    lower = folder_name.strip().lower()
    if course_slug in lab_courses and any(tok in lower for tok in ("lab", "praktikum", "practicum", "labvid")):
        return "labvids"
    return "classvids"


def ensure_course_tree(
    dest_root: str | Path,
    courses: list[str] | tuple[str, ...] | set[str],
    lab_courses: frozenset[str] | set[str] = DEFAULT_LAB_COURSES,
) -> dict[str, dict[str, Path]]:
    """Create <dest_root>/<course>/classvids (and labvids for lab_courses)."""
    root = Path(dest_root)
    root.mkdir(parents=True, exist_ok=True)
    created: dict[str, dict[str, Path]] = {}
    for raw in sorted(set(courses)):
        slug = normalize_course_name(raw)
        course_dir = root / slug
        class_dir = course_dir / "classvids"
        class_dir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Path] = {"classvids": class_dir}
        if slug in lab_courses:
            lab_dir = course_dir / "labvids"
            lab_dir.mkdir(parents=True, exist_ok=True)
            entry["labvids"] = lab_dir
        created[slug] = entry
    return created


def _has_gdown() -> bool:
    try:
        import gdown  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def _run_gdown_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    if _has_gdown():
        cmd = [sys.executable, "-c", code, *args]
    elif shutil.which("uvx"):
        cmd = ["uvx", "--from", "gdown", "python", "-c", code, *args]
    else:
        raise RuntimeError("Neither gdown nor uvx is installed. Install gdown with: pip install gdown")
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def list_public_drive_folder(url_or_id: str) -> list[dict[str, str]]:
    """List files inside a link-shared Google Drive folder without downloading them."""
    folder_id = extract_folder_id(url_or_id)
    script = (
        "import json, sys, gdown\n"
        "url = f'https://drive.google.com/drive/folders/{sys.argv[1]}'\n"
        "items = gdown.download_folder(url=url, skip_download=True, quiet=True) or []\n"
        "print(json.dumps([{'id': f.id, 'path': f.path} for f in items]))\n"
    )
    proc = _run_gdown_python(script, folder_id)
    return json.loads(proc.stdout.strip() or "[]")


def sync_public_folder(
    url_or_id: str,
    target_dir: str | Path,
    *,
    extensions: frozenset[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download missing files from a public/link-shared Drive folder into target_dir."""
    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    items = list_public_drive_folder(url_or_id)

    downloaded: list[str] = []
    skipped: list[str] = []
    for item in items:
        rel_path = Path(item["path"])
        suffix = rel_path.suffix.lower()
        if extensions is not None and suffix not in extensions:
            skipped.append(item["path"])
            continue
        out_path = dest / rel_path
        if out_path.is_file() and out_path.stat().st_size > 0:
            skipped.append(str(out_path))
            continue
        if dry_run:
            downloaded.append(str(out_path))
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        script = (
            "import sys, gdown\n"
            "gdown.download(id=sys.argv[1], output=sys.argv[2], quiet=False, resume=True)\n"
        )
        _run_gdown_python(script, item["id"], str(out_path))
        downloaded.append(str(out_path))

    return {"target_dir": str(dest), "discovered": len(items), "downloaded": downloaded, "skipped": skipped}


def _build_drive_service(token_path: str | Path | None = None, client_secrets: str | Path | None = None) -> Any:
    """Create an authenticated Google Drive v3 service (Colab auth, ADC, or OAuth token)."""
    try:
        from googleapiclient.discovery import build  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Private Drive folders require google-api-python-client & google-auth-oauthlib "
            "(or running inside Colab / using rclone)."
        ) from exc

    # 1. Cached OAuth token (works both locally and headlessly inside Colab VMs)
    from google.auth.transport.requests import Request  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore

    scopes = ["https://www.googleapis.com/auth/drive"]
    tok_file = Path(token_path or Path.home() / ".config" / "course-colab-pipeline" / "gdrive_token.json")
    creds = Credentials.from_authorized_user_file(str(tok_file), scopes) if tok_file.is_file() else None
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        tok_file.write_text(creds.to_json(), encoding="utf-8")

    # 2. Non-interactive ADC
    if not creds or not creds.valid:
        try:
            import google.auth  # type: ignore

            adc_creds, _ = google.auth.default(scopes=scopes)
            if adc_creds and adc_creds.valid:
                creds = adc_creds
        except Exception:
            pass

    # 3. Interactive Colab notebook auth (only when no token_path/ADC is available)
    if not creds or not creds.valid:
        try:
            from google.colab import auth as colab_auth  # type: ignore
            import google.auth  # type: ignore

            colab_auth.authenticate_user()
            creds, _ = google.auth.default(scopes=scopes)
            return build("drive", "v3", credentials=creds)
        except ImportError:
            pass

    # 4. Local OAuth browser consent flow
    if not creds or not creds.valid:
        sec_file = Path(client_secrets or Path.home() / ".config" / "course-colab-pipeline" / "client_secrets.json")
        if not sec_file.is_file():
            raise RuntimeError(
                f"Google Drive API auth required (ADC with drive scope, or OAuth client_secrets at {sec_file}, "
                f"or rclone remote)."
            )
        from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore

        flow = InstalledAppFlow.from_client_secrets_file(str(sec_file), scopes)
        creds = flow.run_local_server(port=0)
        tok_file.parent.mkdir(parents=True, exist_ok=True)
        tok_file.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


def _drive_list_children(service: Any, parent_id: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        resp = (
            service.files()
            .list(
                q=f"'{parent_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name, mimeType, size)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                pageToken=page_token,
            )
            .execute()
        )
        results.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return results


def _ensure_drive_folder(service: Any, name: str, parent_id: str = "root") -> str:
    """Find (case-insensitively) or create a folder inside Google Drive under parent_id."""
    for child in _drive_list_children(service, parent_id):
        if child["mimeType"] == "application/vnd.google-apps.folder" and child["name"].strip().lower() == name.strip().lower():
            return str(child["id"])
    created = (
        service.files()
        .create(
            body={"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]},
            fields="id",
            supportsAllDrives=True,
        )
        .execute()
    )
    return str(created["id"])


def ensure_google_drive_course_tree(
    service: Any,
    drive_path_parts: tuple[str, ...] | list[str],
    courses: list[str] | tuple[str, ...] | set[str],
    lab_courses: frozenset[str] | set[str] = DEFAULT_LAB_COURSES,
) -> dict[str, dict[str, str]]:
    """Ensure <drive_path_parts>/<course>/{classvids,labvids} exists in Google Drive (reusing existing case variants)."""
    parent_id = "root"
    for part in drive_path_parts:
        parent_id = _ensure_drive_folder(service, part, parent_id)

    existing_by_slug = {
        normalize_course_name(c["name"]): str(c["id"])
        for c in _drive_list_children(service, parent_id)
        if c["mimeType"] == "application/vnd.google-apps.folder"
    }

    tree: dict[str, dict[str, str]] = {}
    for raw in sorted(set(courses)):
        slug = normalize_course_name(raw)
        c_id = existing_by_slug.get(slug) or _ensure_drive_folder(service, slug, parent_id)
        entry = {"classvids": _ensure_drive_folder(service, "classvids", c_id)}
        if slug in lab_courses:
            entry["labvids"] = _ensure_drive_folder(service, "labvids", c_id)
        tree[slug] = entry
    return tree


def _copy_drive_tree_server_side(
    service: Any,
    src_folder_id: str,
    dest_folder_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Server-side copy files/subfolders from src_folder_id to dest_folder_id inside Google Drive."""
    existing = (
        {}
        if dest_folder_id == "dry-run"
        else {item["name"]: item for item in _drive_list_children(service, dest_folder_id)}
    )
    copied: list[str] = []
    skipped: list[str] = []

    for item in _drive_list_children(service, src_folder_id):
        if item["mimeType"] == "application/vnd.google-apps.folder":
            sub_dest = existing[item["name"]]["id"] if item["name"] in existing else (
                "dry-run" if dry_run else _ensure_drive_folder(service, item["name"], dest_folder_id)
            )
            sub_res = _copy_drive_tree_server_side(service, item["id"], sub_dest, dry_run=dry_run)
            copied.extend(f"{item['name']}/{p}" for p in sub_res["copied"])
            skipped.extend(f"{item['name']}/{p}" for p in sub_res["skipped"])
            continue

        if item["name"] in existing:
            skipped.append(item["name"])
            continue
        if not dry_run:
            service.files().copy(
                fileId=item["id"],
                body={"name": item["name"], "parents": [dest_folder_id]},
                supportsAllDrives=True,
            ).execute()
        copied.append(item["name"])
    return {"copied": copied, "skipped": skipped}


def _upload_public_folder_to_drive(
    service: Any,
    url_or_id: str,
    dest_folder_id: str,
    *,
    extensions: frozenset[str] | None = None,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Try server-side Drive copy first; fall back to gdown -> MediaFileUpload into Drive."""
    folder_id = extract_folder_id(url_or_id)
    try:
        return _copy_drive_tree_server_side(service, folder_id, dest_folder_id, dry_run=dry_run)
    except Exception:
        pass

    import tempfile
    from googleapiclient.http import MediaFileUpload  # type: ignore

    items = list_public_drive_folder(url_or_id)
    copied: list[str] = []
    skipped: list[str] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for item in items:
            rel_path = Path(item["path"])
            if extensions is not None and rel_path.suffix.lower() not in extensions:
                skipped.append(item["path"])
                continue
            parent_id = dest_folder_id
            for part in rel_path.parent.parts:
                if part and part != ".":
                    parent_id = parent_id if dry_run else _ensure_drive_folder(service, part, parent_id)
            existing = {} if dry_run else {c["name"]: c for c in _drive_list_children(service, parent_id)}
            if rel_path.name in existing:
                skipped.append(item["path"])
                continue
            if not dry_run:
                local_file = tmp / rel_path.name
                _run_gdown_python(
                    "import sys, gdown; gdown.download(id=sys.argv[1], output=sys.argv[2], quiet=False)",
                    item["id"],
                    str(local_file),
                )
                media = MediaFileUpload(str(local_file), resumable=True)
                service.files().create(
                    body={"name": rel_path.name, "parents": [parent_id]},
                    media_body=media,
                    fields="id",
                ).execute()
            copied.append(item["path"])
    return {"copied": copied, "skipped": skipped}


def sync_manifest_to_google_drive(
    manifest_path: str | Path,
    *,
    drive_path: tuple[str, ...] | list[str] = ("sem3", "uas"),
    token_path: str | Path | None = None,
    client_secrets: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Mirror root + explicit Drive folders directly into MyDrive/<drive_path>/<course>/{classvids,labvids}."""
    cfg = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    lab_courses = frozenset(cfg.get("lab_courses") or DEFAULT_LAB_COURSES)
    aliases = cfg.get("aliases") or {}
    courses = cfg.get("courses") or sorted(lab_courses)
    path_parts = tuple(cfg.get("drive_dest_parts") or drive_path)

    service = _build_drive_service(token_path=token_path, client_secrets=client_secrets)
    tree = ensure_google_drive_course_tree(service, path_parts, courses, lab_courses=lab_courses)

    explicit_results: list[dict[str, Any]] = []
    for entry in cfg.get("explicit_folders", []):
        slug = normalize_course_name(entry["course"], aliases)
        kind = entry.get("kind") or "classvids"
        if slug not in tree:
            tree.update(ensure_google_drive_course_tree(service, path_parts, [slug], lab_courses=lab_courses))
        dest_id = tree[slug][kind]
        exts = frozenset(entry["extensions"]) if entry.get("extensions") else None
        res = _upload_public_folder_to_drive(service, entry["url"], dest_id, extensions=exts, dry_run=dry_run)
        explicit_results.append({"course": slug, "kind": kind, **res})

    root_results: list[dict[str, Any]] = []
    if cfg.get("root_folder"):
        root_id = extract_folder_id(cfg["root_folder"])
        for child in _drive_list_children(service, root_id):
            if child["mimeType"] != "application/vnd.google-apps.folder":
                continue
            slug = normalize_course_name(child["name"], aliases)
            if slug not in tree:
                tree.update(ensure_google_drive_course_tree(service, path_parts, [slug], lab_courses=lab_courses))
            sub_items = _drive_list_children(service, child["id"])
            has_subfolders = any(it["mimeType"] == "application/vnd.google-apps.folder" for it in sub_items)
            if slug in lab_courses and has_subfolders:
                for sub in sub_items:
                    if sub["mimeType"] == "application/vnd.google-apps.folder":
                        kind = classify_stream_kind(sub["name"], slug, lab_courses)
                        res = _copy_drive_tree_server_side(service, sub["id"], tree[slug][kind], dry_run=dry_run)
                        root_results.append({"course": slug, "kind": kind, "source": f"{child['name']}/{sub['name']}", **res})
            else:
                kind = classify_stream_kind(child["name"], slug, lab_courses)
                res = _copy_drive_tree_server_side(service, child["id"], tree[slug][kind], dry_run=dry_run)
                root_results.append({"course": slug, "kind": kind, "source": child["name"], **res})

    return {
        "drive_dest": "/".join(path_parts),
        "courses": sorted(tree.keys()),
        "explicit_results": explicit_results,
        "root_results": root_results,
    }


def sync_private_drive_root(
    root_url_or_id: str,
    dest_root: str | Path = DEFAULT_DEST_ROOT,
    *,
    lab_courses: frozenset[str] = DEFAULT_LAB_COURSES,
    aliases: dict[str, str] | None = None,
    token_path: str | Path | None = None,
    client_secrets: str | Path | None = None,
    rclone_remote: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Walk a private Drive root folder's subfolders and mirror videos into <dest_root>/<course>/{classvids,labvids}."""
    root_id = extract_folder_id(root_url_or_id)
    if rclone_remote:
        remote_spec = f"{rclone_remote}:"
        ls_cmd = ["rclone", "lsjson", "--dirs-only", "--drive-root-folder-id", root_id, remote_spec]
        dirs = json.loads(subprocess.check_output(ls_cmd, text=True))
        synced: list[dict[str, str]] = []
        for entry in dirs:
            name = entry["Name"]
            slug = normalize_course_name(name, aliases)
            stream_kind = classify_stream_kind(name, slug, lab_courses)
            target = Path(dest_root) / slug / stream_kind
            target.mkdir(parents=True, exist_ok=True)
            if not dry_run:
                subprocess.run(
                    ["rclone", "copy", "--drive-root-folder-id", entry["ID"], remote_spec, str(target)],
                    check=True,
                )
            synced.append({"drive_folder": name, "target_dir": str(target)})
        return {"backend": "rclone", "synced": synced}

    service = _build_drive_service(token_path=token_path, client_secrets=client_secrets)
    from googleapiclient.http import MediaIoBaseDownload  # type: ignore

    def list_children(parent_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            resp = (
                service.files()
                .list(
                    q=f"'{parent_id}' in parents and trashed = false",
                    fields="nextPageToken, files(id, name, mimeType, size)",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                    pageToken=page_token,
                )
                .execute()
            )
            results.extend(resp.get("files", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return results

    def download_tree(folder_id: str, target_dir: Path, rel_prefix: Path = Path(".")) -> list[str]:
        saved: list[str] = []
        for item in list_children(folder_id):
            if item["mimeType"] == "application/vnd.google-apps.folder":
                if item["name"] in ("_metro_export", "_cache"):
                    continue
                saved.extend(download_tree(item["id"], target_dir, rel_prefix / item["name"]))
                continue
            if item["mimeType"].startswith("application/vnd.google-apps."):
                continue
            out_path = target_dir / rel_prefix / item["name"]
            expected_size = int(item.get("size") or 0)
            if out_path.is_file() and (expected_size == 0 or out_path.stat().st_size == expected_size):
                continue
            if dry_run:
                saved.append(str(out_path))
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            req = service.files().get_media(fileId=item["id"], supportsAllDrives=True)
            with out_path.open("wb") as fh:
                downloader = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            print(f"  [drive] downloaded {rel_prefix / item['name']}", flush=True)
            saved.append(str(out_path))
        return saved

    synced_courses: list[dict[str, Any]] = []
    for child in list_children(root_id):
        if child["mimeType"] != "application/vnd.google-apps.folder":
            continue
        slug = normalize_course_name(child["name"], aliases)
        sub_items = list_children(child["id"])
        has_nested_folders = any(it["mimeType"] == "application/vnd.google-apps.folder" for it in sub_items)
        if slug in lab_courses and has_nested_folders:
            for sub in sub_items:
                if sub["mimeType"] == "application/vnd.google-apps.folder":
                    kind = classify_stream_kind(sub["name"], slug, lab_courses)
                    target = Path(dest_root) / slug / kind
                    target.mkdir(parents=True, exist_ok=True)
                    files = download_tree(sub["id"], target)
                    synced_courses.append({"drive_folder": f"{child['name']}/{sub['name']}", "target_dir": str(target), "files": files})
        else:
            kind = classify_stream_kind(child["name"], slug, lab_courses)
            target = Path(dest_root) / slug / kind
            target.mkdir(parents=True, exist_ok=True)
            files = download_tree(child["id"], target)
            synced_courses.append({"drive_folder": child["name"], "target_dir": str(target), "files": files})
    return {"backend": "drive_api", "synced": synced_courses}


def download_drive_folder_tree(
    folder_url_or_id: str,
    dest_dir: str | Path,
    *,
    token_path: str | Path | None = None,
    client_secrets: str | Path | None = None,
) -> list[str]:
    """Download all binary files and subfolders inside one Drive course folder into dest_dir."""
    folder_id = extract_folder_id(folder_url_or_id)
    service = _build_drive_service(token_path=token_path, client_secrets=client_secrets)
    from googleapiclient.http import MediaIoBaseDownload  # type: ignore

    target_root = Path(dest_dir)
    saved: list[str] = []

    def walk(parent_id: str, rel_prefix: Path = Path(".")) -> None:
        for item in _drive_list_children(service, parent_id):
            if item["mimeType"] == "application/vnd.google-apps.folder":
                if item["name"] in ("_metro_export", "_cache"):
                    continue
                walk(item["id"], rel_prefix / item["name"])
                continue
            if item["mimeType"].startswith("application/vnd.google-apps."):
                continue
            out_path = target_root / rel_prefix / item["name"]
            expected_size = int(item.get("size") or 0)
            if out_path.is_file() and (expected_size == 0 or out_path.stat().st_size == expected_size):
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            req = service.files().get_media(fileId=item["id"], supportsAllDrives=True)
            with out_path.open("wb") as fh:
                downloader = MediaIoBaseDownload(fh, req, chunksize=16 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            print(f"  [drive] downloaded {rel_prefix / item['name']}", flush=True)
            saved.append(str(out_path))

    walk(folder_id)
    return saved


def sync_from_manifest(
    manifest_path: str | Path,
    *,
    skip_private_on_missing_auth: bool = True,
    rclone_remote: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create the course folder layout and sync explicit + root Drive folders from a JSON manifest."""
    cfg = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    dest_root = Path(cfg.get("dest_root") or DEFAULT_DEST_ROOT)
    lab_courses = frozenset(cfg.get("lab_courses") or DEFAULT_LAB_COURSES)
    aliases = cfg.get("aliases") or {}
    courses = cfg.get("courses") or sorted(lab_courses)

    tree = ensure_course_tree(dest_root, courses, lab_courses=lab_courses)
    report: dict[str, Any] = {
        "dest_root": str(dest_root),
        "scaffolded_courses": sorted(tree.keys()),
        "explicit_results": [],
        "root_result": None,
    }

    for entry in cfg.get("explicit_folders", []):
        slug = normalize_course_name(entry["course"], aliases)
        kind = entry.get("kind") or "classvids"
        target_dir = dest_root / slug / kind
        exts = frozenset(entry["extensions"]) if entry.get("extensions") else None
        res = sync_public_folder(entry["url"], target_dir, extensions=exts, dry_run=dry_run)
        report["explicit_results"].append({"course": slug, "kind": kind, **res})

    root_url = cfg.get("root_folder")
    if root_url:
        try:
            report["root_result"] = sync_private_drive_root(
                root_url,
                dest_root,
                lab_courses=lab_courses,
                aliases=aliases,
                rclone_remote=rclone_remote,
                dry_run=dry_run,
            )
        except RuntimeError as exc:
            if not skip_private_on_missing_auth:
                raise
            report["root_result"] = {"status": "auth_required", "message": str(exc), "root_folder": root_url}

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Google Drive course videos into sem3/uas/<course>/{classvids,labvids}.")
    parser.add_argument("--manifest", help="Path to JSON sync manifest (e.g. configs/sem3_uas.json)")
    parser.add_argument("--url", help="Single Drive folder URL or ID to sync")
    parser.add_argument("--course", help="Course name/slug for --url (e.g. comphys, comptech)")
    parser.add_argument("--kind", choices=["classvids", "labvids"], default="classvids", help="Target subfolder for --url")
    parser.add_argument("--dest", choices=["local", "drive"], default="local", help="Sync destination: local folder or Google Drive MyDrive")
    parser.add_argument("--dest-root", default=str(DEFAULT_DEST_ROOT), help="Root course output directory (for --dest local)")
    parser.add_argument("--rclone-remote", help="Optional configured rclone remote name for private Drive root")
    parser.add_argument("--dry-run", action="store_true", help="List folders/files without downloading/copying")
    args = parser.parse_args()

    if args.manifest and args.dest == "drive":
        result = sync_manifest_to_google_drive(args.manifest, dry_run=args.dry_run)
    elif args.manifest:
        result = sync_from_manifest(args.manifest, rclone_remote=args.rclone_remote, dry_run=args.dry_run)
    elif args.url and args.course:
        slug = normalize_course_name(args.course)
        ensure_course_tree(args.dest_root, [slug])
        target = Path(args.dest_root) / slug / args.kind
        result = sync_public_folder(args.url, target, dry_run=args.dry_run)
    elif args.url:
        result = sync_private_drive_root(args.url, args.dest_root, rclone_remote=args.rclone_remote, dry_run=args.dry_run)
    else:
        parser.error("Provide --manifest or --url (optionally with --course and --kind).")
        return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
