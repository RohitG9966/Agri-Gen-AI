"""Document chunking pipeline preserving agricultural document metadata."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split cleaned Documents into overlapping semantic chunks with metadata."""
    if not documents:
        return []

    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    split_chunks = splitter.split_documents(documents)
    enriched: list[Document] = []

    for idx, chunk in enumerate(split_chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        meta = dict(chunk.metadata)
        file_hash = str(meta.get("file_hash", "unknown"))[:12]
        page = meta.get("page", 1)
        meta["chunk_index"] = idx
        meta["chunk_id"] = f"{file_hash}_p{page}_c{idx}"
        enriched.append(Document(page_content=text, metadata=meta))

    return enriched
