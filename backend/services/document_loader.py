"""Document loading and text cleaning pipeline for the AgriGen AI knowledge base."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

DEFAULT_CATEGORY_MAP = {
    "01_crop_information": "Crop Information",
    "02_seed_selection": "Seed Selection",
    "03_soil_management": "Soil Management",
    "04_fertilizer_management": "Fertilizer Management",
    "05_irrigation_management": "Irrigation Management",
    "06_crop_diseases": "Crop Diseases",
    "07_pest_management": "Pest Management",
    "08_farming_practices": "Farming Practices",
    "09_seasonal_recommendations": "Seasonal Recommendations",
    "10_harvesting_information": "Harvesting Information",
}


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters from extracted text."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a document file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata_manifest(docs_dir: Path) -> dict[str, Any]:
    """Load optional metadata.json located beside the documents directory."""
    manifest_path = docs_dir.parent / "metadata.json"
    if not manifest_path.is_file():
        return {"categories": DEFAULT_CATEGORY_MAP, "documents": {}}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "categories": data.get("categories") or DEFAULT_CATEGORY_MAP,
                "documents": data.get("documents") or {},
            }
    except (OSError, json.JSONDecodeError):
        pass
    return {"categories": DEFAULT_CATEGORY_MAP, "documents": {}}


def _resolve_file_metadata(
    file_path: Path,
    docs_dir: Path,
    manifest: dict[str, Any],
    file_hash: str,
) -> dict[str, Any]:
    """Resolve bibliographic and category metadata for a source file."""
    rel_posix = file_path.relative_to(docs_dir).as_posix()
    categories = manifest.get("categories", DEFAULT_CATEGORY_MAP)
    doc_entries = manifest.get("documents", {})
    entry = doc_entries.get(rel_posix, {})

    parts = file_path.relative_to(docs_dir).parts
    folder_key = parts[0] if len(parts) > 1 else ""
    inferred_category = categories.get(
        folder_key,
        folder_key.replace("_", " ").title() if folder_key else "General Agriculture",
    )

    default_title = file_path.stem.replace("_", " ").replace("-", " ").title()
    return {
        "relative_path": rel_posix,
        "title": str(entry.get("title") or default_title),
        "category": str(entry.get("category") or inferred_category),
        "source": str(entry.get("source") or rel_posix),
        "publication": str(entry.get("publication") or "User / Local Knowledge Document"),
        "year": entry.get("year"),
        "is_illustrative": bool(entry.get("is_illustrative", False)),
        "file_type": file_path.suffix.lower().lstrip("."),
        "file_hash": file_hash,
    }


def discover_document_files(
    docs_dir: str | Path,
    target_paths: list[str] | None = None,
) -> list[Path]:
    """Discover supported document files under docs_dir safely."""
    base_dir = Path(docs_dir).resolve()
    if not base_dir.exists() or not base_dir.is_dir():
        return []

    if target_paths is not None:
        resolved_files: list[Path] = []
        for raw_path in target_paths:
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("Each path must be a non-empty string.")
            candidate = (base_dir / raw_path.strip()).resolve()
            try:
                candidate.relative_to(base_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Path '{raw_path}' must remain inside the knowledge base documents directory."
                ) from exc
            if not candidate.is_file():
                raise ValueError(f"Document file not found: '{raw_path}'.")
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"Unsupported file type for '{raw_path}'. Supported types: .pdf, .txt, .md."
                )
            resolved_files.append(candidate)
        return sorted(set(resolved_files))

    discovered = [
        path
        for path in base_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(discovered)


def _load_text_file(file_path: Path, base_meta: dict[str, Any]) -> list[Document]:
    """Load a plain text or markdown file as a cleaned LangChain Document."""
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []
    meta = dict(base_meta)
    meta["page"] = 1
    meta["total_pages"] = 1
    return [Document(page_content=cleaned, metadata=meta)]


def _load_pdf_file(file_path: Path, base_meta: dict[str, Any]) -> list[Document]:
    """Extract and clean text page-by-page from a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    total_pages = len(reader.pages)
    docs: list[Document] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = clean_text(extracted)
        if not cleaned:
            continue
        meta = dict(base_meta)
        meta["page"] = page_idx
        meta["total_pages"] = total_pages
        docs.append(Document(page_content=cleaned, metadata=meta))

    return docs


def load_documents(
    docs_dir: str | Path,
    target_paths: list[str] | None = None,
) -> list[Document]:
    """Load and clean supported agricultural PDF, TXT, and MD documents."""
    base_dir = Path(docs_dir).resolve()
    files = discover_document_files(base_dir, target_paths=target_paths)
    if not files:
        return []

    manifest = load_metadata_manifest(base_dir)
    loaded_docs: list[Document] = []

    for file_path in files:
        file_hash = _compute_file_hash(file_path)
        base_meta = _resolve_file_metadata(file_path, base_dir, manifest, file_hash)
        ext = file_path.suffix.lower()

        if ext in (".txt", ".md"):
            loaded_docs.extend(_load_text_file(file_path, base_meta))
        elif ext == ".pdf":
            loaded_docs.extend(_load_pdf_file(file_path, base_meta))

    return loaded_docs
