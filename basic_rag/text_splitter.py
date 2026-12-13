import hashlib
import re
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from basic_rag.document_loader import load_hr_documents


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
CHUNKING_STRATEGY_VERSION = "section_aware_v1"

# Heading patterns: Markdown, multi-level numbered, single-level numbered, named/ALL-CAPS
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MULTI_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)+)[.)]?\s+([A-Za-z][^\n]{0,100})$")
_SINGLE_NUM_HEADING_RE = re.compile(r"^(\d+)[.)]\s+([A-Za-z][^\n]{0,90})$")
_NAMED_SECTION_RE = re.compile(
    r"^(?:SECTION|CHAPTER|PART|ARTICLE)\s+([A-Za-z0-9.]+)\s*[:.\-]\s*(.+?)\s*$",
    re.IGNORECASE,
)
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9\s,&/\-]{2,70}:?$")


def _slugify(text: str, max_len: int = 40) -> str:
    """Convert text into a stable lowercase identifier fragment."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned[:max_len] or "item"


def _compute_doc_id(source: str) -> str:
    """Create a deterministic document identifier from the source name/path."""
    name = Path(source).name if source else "unknown"
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    return f"doc_{_slugify(Path(name).stem, 28)}_{digest}"


def _derive_document_category(source: str) -> str:
    """Derive a readable document category from the filename."""
    if not source:
        return "General"
    stem = Path(source).stem.replace("_", " ").replace("-", " ").strip()
    return stem.title() if stem else "General"


def _detect_heading(
    line: str,
    prev_line_blank: bool,
    next_line_blank: bool,
    next_line_text: str = "",
) -> tuple[int, str, str, str] | None:
    """Detect whether a line is a section heading.

    Returns (level, section_id, section_title, raw_heading) or None.
    """
    stripped = line.strip()
    if not stripped:
        return None

    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        level = len(md_match.group(1))
        title = md_match.group(2).strip()
        num_prefix = re.match(r"^(\d+(?:\.\d+)*)[.)]?\s+(.+)$", title)
        if num_prefix:
            return level, num_prefix.group(1), num_prefix.group(2).strip(), stripped
        return level, _slugify(title, 24), title, stripped

    multi_match = _MULTI_NUM_HEADING_RE.match(stripped)
    if multi_match:
        sec_id = multi_match.group(1)
        title = multi_match.group(2).strip()
        if not title.endswith((".", "?", "!")) or title.isupper():
            level = sec_id.count(".") + 1
            return level, sec_id, title, stripped

    single_match = _SINGLE_NUM_HEADING_RE.match(stripped)
    if single_match:
        sec_id = single_match.group(1)
        title = single_match.group(2).strip()
        # Avoid mistaking inline numbered prose sentences for headings
        looks_like_heading = (
            not title.endswith((".", "?", "!"))
            and (title.isupper() or (prev_line_blank and (next_line_blank or len(title) <= 60)))
        )
        if looks_like_heading:
            return 1, sec_id, title, stripped

    named_match = _NAMED_SECTION_RE.match(stripped)
    if named_match:
        sec_id = named_match.group(1).strip()
        title = named_match.group(2).strip()
        return 1, sec_id, title, stripped

    # Standalone ALL-CAPS heading (ignore multi-line title banners like COMPANY NAME / POLICY TITLE)
    next_stripped = next_line_text.strip()
    next_is_also_all_caps = bool(next_stripped) and bool(_ALL_CAPS_HEADING_RE.match(next_stripped))
    if (
        prev_line_blank
        and _ALL_CAPS_HEADING_RE.match(stripped)
        and not stripped.endswith(".")
        and not next_is_also_all_caps
    ):
        title = stripped.rstrip(":").strip()
        return 1, _slugify(title, 24), title, stripped

    return None


def _parse_sections(text: str) -> tuple[str, list[dict]]:
    """Parse a document into optional heading-only preamble and structured sections.

    Returns (doc_header_prefix, sections) where each section dict has:
    level, section_id, section_title, heading_line, body_lines.
    """
    lines = text.splitlines()
    sections: list[dict] = []
    preamble_lines: list[str] = []
    current_section: dict | None = None

    for idx, line in enumerate(lines):
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx == len(lines) - 1 or not lines[idx + 1].strip()
        next_text = lines[idx + 1] if idx < len(lines) - 1 else ""
        heading = _detect_heading(line, prev_blank, next_blank, next_text)

        if heading is not None:
            level, sec_id, sec_title, raw_heading = heading
            if current_section is not None:
                sections.append(current_section)
            current_section = {
                "level": level,
                "section_id": sec_id,
                "section_title": sec_title,
                "heading_line": raw_heading,
                "body_lines": [],
            }
        else:
            if current_section is None:
                preamble_lines.append(line)
            else:
                current_section["body_lines"].append(line)

    if current_section is not None:
        sections.append(current_section)

    preamble_text = "\n".join(preamble_lines).strip()
    if not sections:
        return preamble_text, []

    # Check if preamble is only title/banner lines (e.g., COMPANY NAME / POLICY TITLE) or real prose
    preamble_non_empty = [ln.strip() for ln in preamble_lines if ln.strip()]
    preamble_is_only_titles = bool(preamble_non_empty) and all(
        len(ln) <= 75 and not ln.endswith(".") for ln in preamble_non_empty
    )

    if preamble_text and not preamble_is_only_titles:
        sections.insert(
            0,
            {
                "level": 1,
                "section_id": "intro",
                "section_title": "Introduction",
                "heading_line": "",
                "body_lines": preamble_lines,
            },
        )
        return "", sections

    return preamble_text, sections


def _merge_heading_only_sections(sections: list[dict]) -> list[dict]:
    """Merge heading-only sections downward into child/following content so no empty heading chunks emit."""
    merged: list[dict] = []
    pending_parent_headers: list[str] = []

    for sec in sections:
        body_text = "\n".join(sec["body_lines"]).strip()
        if not body_text:
            if sec["heading_line"]:
                pending_parent_headers.append(sec["heading_line"])
            continue

        sec_copy = dict(sec)
        if pending_parent_headers:
            sec_copy["parent_headers"] = list(pending_parent_headers)
            pending_parent_headers.clear()
        else:
            sec_copy["parent_headers"] = []
        merged.append(sec_copy)

    # Edge case: trailing heading with no body at EOF—attach to previous chunk if any, else drop empty heading
    if pending_parent_headers and merged:
        merged[-1]["body_lines"] = merged[-1]["body_lines"] + [""] + pending_parent_headers

    return merged


def _split_oversized_text(
    header_prefix: str,
    body_text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split an oversized section body while preserving its section header on each sub-chunk."""
    full_text = f"{header_prefix}\n\n{body_text}".strip() if header_prefix else body_text.strip()
    if len(full_text) <= chunk_size:
        return [full_text] if full_text else []

    prefix_block = f"{header_prefix}\n\n" if header_prefix else ""
    body_budget = chunk_size - len(prefix_block)

    if body_budget < 80:
        # Header itself consumes most of chunk_size; split full_text directly with RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=min(chunk_overlap, max(0, chunk_size // 4)),
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return [chunk.strip() for chunk in splitter.split_text(full_text) if chunk.strip()]

    effective_overlap = min(chunk_overlap, max(0, body_budget // 3))
    body_splitter = RecursiveCharacterTextSplitter(
        chunk_size=body_budget,
        chunk_overlap=effective_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    body_parts = [part.strip() for part in body_splitter.split_text(body_text) if part.strip()]
    return [f"{prefix_block}{part}".strip() for part in body_parts]


def _build_chunk_metadata(
    source_doc: Document,
    doc_id: str,
    source_name: str,
    doc_category: str,
    section_id: str,
    section_title: str,
    chunk_index: int,
    chunk_text: str,
) -> dict:
    """Construct ChromaDB- and BM25-compatible primitive metadata for a chunk."""
    metadata: dict[str, str | int] = {
        "source": str(source_doc.metadata.get("source", source_name)),
        "source_name": source_name,
        "doc_id": doc_id,
        "document_category": doc_category,
        "section_id": str(section_id),
        "section_title": str(section_title),
        "chunk_index": chunk_index,
    }

    # Include page_number only when available on source metadata (no None values for ChromaDB)
    raw_page = source_doc.metadata.get("page_number", source_doc.metadata.get("page"))
    if isinstance(raw_page, int) and not isinstance(raw_page, bool):
        metadata["page_number"] = raw_page + 1 if "page" in source_doc.metadata and "page_number" not in source_doc.metadata else raw_page

    content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:10]
    metadata["chunk_id"] = f"{doc_id}__sec_{_slugify(str(section_id), 20)}__c{chunk_index}_{content_hash}"
    return metadata


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split loaded LangChain Documents using section-aware chunking with fallback."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    all_chunks: list[Document] = []

    for doc in documents:
        raw_text = (doc.page_content or "").strip()
        if not raw_text:
            continue

        source = str(doc.metadata.get("source", "Unknown"))
        source_name = Path(source).name if source != "Unknown" else "Unknown"
        doc_id = _compute_doc_id(source)
        doc_category = _derive_document_category(source)

        doc_header_prefix, parsed_sections = _parse_sections(raw_text)

        chunk_index = 0
        if parsed_sections:
            merged_sections = _merge_heading_only_sections(parsed_sections)
            for sec_idx, sec in enumerate(merged_sections):
                body_text = "\n".join(sec["body_lines"]).strip()
                if not body_text:
                    continue

                header_parts: list[str] = []
                # Attach heading-only document banner once to the first section so no text is lost or duplicated
                if sec_idx == 0 and doc_header_prefix:
                    header_parts.append(doc_header_prefix)
                if sec.get("parent_headers"):
                    header_parts.extend(sec["parent_headers"])
                if sec["heading_line"]:
                    header_parts.append(sec["heading_line"])

                header_prefix = "\n\n".join(header_parts)
                chunk_texts = _split_oversized_text(
                    header_prefix=header_prefix,
                    body_text=body_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

                for text_part in chunk_texts:
                    if not text_part.strip():
                        continue
                    meta = _build_chunk_metadata(
                        source_doc=doc,
                        doc_id=doc_id,
                        source_name=source_name,
                        doc_category=doc_category,
                        section_id=sec["section_id"],
                        section_title=sec["section_title"],
                        chunk_index=chunk_index,
                        chunk_text=text_part,
                    )
                    all_chunks.append(Document(page_content=text_part, metadata=meta))
                    chunk_index += 1
        else:
            # Safe fallback to RecursiveCharacterTextSplitter when no section headings are detected
            fallback_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
            )
            fallback_texts = [t.strip() for t in fallback_splitter.split_text(raw_text) if t.strip()]
            for text_part in fallback_texts:
                meta = _build_chunk_metadata(
                    source_doc=doc,
                    doc_id=doc_id,
                    source_name=source_name,
                    doc_category=doc_category,
                    section_id="general",
                    section_title="General",
                    chunk_index=chunk_index,
                    chunk_text=text_part,
                )
                all_chunks.append(Document(page_content=text_part, metadata=meta))
                chunk_index += 1

    return all_chunks


def split_hr_documents(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Load HR policy documents from data/ and split them into section-aware chunks."""
    documents = load_hr_documents()
    return split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


if __name__ == "__main__":
    chunks = split_hr_documents()
    unique_sources = sorted({c.metadata.get("source_name", "Unknown") for c in chunks})

    print("=" * 60)
    print("SECTION-AWARE TEXT SPLITTING RESULTS")
    print("=" * 60)
    print(f"Original documents: {len(unique_sources)}")
    print(f"Total chunks generated: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nCHUNK {index}")
        print("Chunk ID:", chunk.metadata.get("chunk_id"))
        print("Source:", chunk.metadata.get("source_name"))
        print("Section:", chunk.metadata.get("section_id"), "-", chunk.metadata.get("section_title"))
        print("Characters:", len(chunk.page_content))
        print("Content:")
        print(chunk.page_content)
        print("-" * 60)
