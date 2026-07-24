from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Iterable

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pydantic import ValidationError
from pypdf import PdfReader

from metaware.rag.models import (
    ChildChunk,
    ChunkSet,
    DocumentSection,
    ParentChunk,
    ParsedDocument,
    SourceEntry,
    SourceRegistry,
)
from metaware.rag.security import scan_document
from metaware.rag.text import normalize_text, split_sentences, token_count


class IngestionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class IngestionPipeline:
    def __init__(self, source_root: Path) -> None:
        self.source_root = source_root.resolve()

    def load_registry(self, path: Path) -> SourceRegistry:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            registry = SourceRegistry.model_validate(payload)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise IngestionError("INVALID_REGISTRY", "source registry is invalid") from exc
        document_ids = [
            (source.document_id, source.version) for source in registry.sources
        ]
        if len(set(document_ids)) != len(document_ids):
            raise IngestionError(
                "DUPLICATE_SOURCE_VERSION",
                "source registry contains a duplicate document version",
            )
        return registry

    def ingest(self, source: SourceEntry) -> ParsedDocument:
        if not source.license_verified:
            raise IngestionError(
                "UNVERIFIED_LICENSE",
                "source license must be verified before ingestion",
            )
        path = self._resolve_source_path(source.source_path)
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise IngestionError("SOURCE_UNAVAILABLE", "source file is unavailable") from exc
        checksum_bytes = (
            _canonical_text_bytes(raw_bytes)
            if source.checksum_mode == "canonical_text"
            else raw_bytes
        )
        if source.checksum_mode == "canonical_text" and source.source_format == "pdf":
            raise IngestionError(
                "INVALID_CHECKSUM_MODE",
                "PDF sources require raw-byte checksums",
            )
        digest = sha256(checksum_bytes).hexdigest()
        if digest != source.sha256:
            raise IngestionError("CHECKSUM_MISMATCH", "source checksum does not match")

        parse_bytes = checksum_bytes if source.checksum_mode == "canonical_text" else raw_bytes
        sections, security_text = self._parse(source, path, parse_bytes)
        normalized = "\n\n".join(section.text for section in sections)
        report = scan_document(security_text)
        return ParsedDocument(
            source=source,
            normalized_sha256=sha256(normalized.encode("utf-8")).hexdigest(),
            sections=sections,
            security_status="safe" if report.safe else "quarantined",
            security_signals=list(report.signals),
        )

    def ingest_registry(self, registry: SourceRegistry) -> list[ParsedDocument]:
        return [self.ingest(source) for source in registry.sources]

    def _resolve_source_path(self, source_path: str) -> Path:
        candidate = (self.source_root / source_path).resolve()
        if not candidate.is_relative_to(self.source_root):
            raise IngestionError(
                "PATH_TRAVERSAL",
                "source path must remain inside the configured root",
            )
        if not candidate.is_file():
            raise IngestionError("SOURCE_UNAVAILABLE", "source file is unavailable")
        return candidate

    def _parse(
        self,
        source: SourceEntry,
        path: Path,
        raw_bytes: bytes,
    ) -> tuple[list[DocumentSection], str]:
        if source.source_format == "markdown":
            text = raw_bytes.decode("utf-8")
            return _parse_markdown(source.document_id, text), text
        if source.source_format == "html":
            text = raw_bytes.decode("utf-8")
            return _parse_html(source.document_id, text), text
        if source.source_format == "pdf":
            sections = _parse_pdf(source.document_id, path)
            return sections, "\n\n".join(section.text for section in sections)
        raise IngestionError("UNSUPPORTED_FORMAT", "source format is unsupported")


def _canonical_text_bytes(raw_bytes: bytes) -> bytes:
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestionError(
            "INVALID_ENCODING",
            "text sources must be valid UTF-8",
        ) from exc
    return text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


class ParentChildChunker:
    def __init__(
        self,
        *,
        parent_max_tokens: int = 1200,
        child_max_tokens: int = 450,
        child_overlap_tokens: int = 60,
    ) -> None:
        if parent_max_tokens < child_max_tokens:
            raise ValueError("parent_max_tokens must be at least child_max_tokens")
        if child_overlap_tokens >= child_max_tokens:
            raise ValueError("child overlap must be smaller than child size")
        self.parent_max_tokens = parent_max_tokens
        self.child_max_tokens = child_max_tokens
        self.child_overlap_tokens = child_overlap_tokens

    def chunk(self, documents: Iterable[ParsedDocument]) -> ChunkSet:
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        for document in documents:
            if (
                document.source.review_status != "published"
                or document.security_status != "safe"
            ):
                continue
            for section_number, section in enumerate(document.sections, start=1):
                parent_windows = _text_windows(
                    section.text,
                    max_tokens=self.parent_max_tokens,
                    overlap_tokens=0,
                )
                for parent_number, parent_text in enumerate(parent_windows, start=1):
                    parent_id = (
                        f"parent_{document.source.document_id}_v"
                        f"{document.source.version}_{section_number}_{parent_number}"
                    )
                    common = {
                        "document_id": document.source.document_id,
                        "version": document.source.version,
                        "section_id": section.section_id,
                        "heading_path": section.heading_path,
                        "location": section.location,
                        "title": document.source.title,
                        "publisher": document.source.publisher,
                        "source_url": document.source.source_url,
                        "language": document.source.language,
                        "region": document.source.region,
                        "content_type": document.source.content_type,
                        "review_status": "published",
                        "security_status": "safe",
                    }
                    parent = ParentChunk(
                        parent_id=parent_id,
                        text=parent_text,
                        token_count=token_count(parent_text),
                        **common,
                    )
                    parents.append(parent)
                    child_windows = _text_windows(
                        parent_text,
                        max_tokens=self.child_max_tokens,
                        overlap_tokens=self.child_overlap_tokens,
                    )
                    for child_number, child_text in enumerate(
                        child_windows,
                        start=1,
                    ):
                        children.append(
                            ChildChunk(
                                chunk_id=f"chunk_{parent_id}_{child_number}",
                                parent_id=parent_id,
                                text=child_text,
                                token_count=token_count(child_text),
                                **common,
                            )
                        )
        payload = "\n".join(
            f"{chunk.chunk_id}:{sha256(chunk.text.encode('utf-8')).hexdigest()}"
            for chunk in children
        )
        index_version = f"rag_{sha256(payload.encode('utf-8')).hexdigest()[:16]}"
        return ChunkSet(
            parents=parents,
            children=children,
            index_version=index_version,
        )


def _parse_markdown(document_id: str, text: str) -> list[DocumentSection]:
    tokens = MarkdownIt("commonmark").parse(text)
    heading_path: list[str] = []
    current_heading = ["Document"]
    current_blocks: list[str] = []
    sections: list[DocumentSection] = []
    skip_inline_at: set[int] = set()

    def flush() -> None:
        normalized = normalize_text("\n\n".join(current_blocks))
        if not normalized:
            return
        number = len(sections) + 1
        sections.append(
            DocumentSection(
                section_id=f"sec_{document_id}_{number}",
                heading_path=list(current_heading),
                text=normalized,
                location=f"markdown:section:{number}",
            )
        )
        current_blocks.clear()

    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            flush()
            level = int(token.tag[1])
            heading = (
                tokens[index + 1].content.strip()
                if index + 1 < len(tokens) and tokens[index + 1].type == "inline"
                else "Untitled"
            )
            skip_inline_at.add(index + 1)
            heading_path = heading_path[: level - 1]
            heading_path.append(heading)
            current_heading = list(heading_path)
        elif token.type == "inline" and index not in skip_inline_at:
            content = token.content.strip()
            if content:
                current_blocks.append(content)
        elif token.type in {"fence", "code_block"} and token.content.strip():
            current_blocks.append(token.content.strip())
    flush()
    if not sections:
        raise IngestionError("EMPTY_DOCUMENT", "parsed document contains no text")
    return sections


def _parse_html(document_id: str, text: str) -> list[DocumentSection]:
    soup = BeautifulSoup(text, "html.parser")
    for element in soup(["script", "style", "noscript"]):
        element.decompose()
    sections: list[DocumentSection] = []
    heading_path: list[str] = []
    blocks: list[str] = []

    def flush() -> None:
        normalized = normalize_text("\n\n".join(blocks))
        if not normalized:
            return
        number = len(sections) + 1
        sections.append(
            DocumentSection(
                section_id=f"sec_{document_id}_{number}",
                heading_path=heading_path or ["Document"],
                text=normalized,
                location=f"html:section:{number}",
            )
        )
        blocks.clear()

    for element in soup.find_all(re.compile(r"^h[1-6]$|^(p|li|blockquote)$")):
        if element.name and element.name.startswith("h"):
            flush()
            level = int(element.name[1])
            heading_path = heading_path[: level - 1]
            heading_path.append(element.get_text(" ", strip=True) or "Untitled")
        else:
            content = element.get_text(" ", strip=True)
            if content:
                blocks.append(content)
    flush()
    if not sections:
        raise IngestionError("EMPTY_DOCUMENT", "parsed document contains no text")
    return sections


def _parse_pdf(document_id: str, path: Path) -> list[DocumentSection]:
    try:
        reader = PdfReader(path)
    except Exception as exc:
        raise IngestionError("INVALID_PDF", "PDF parser rejected the source") from exc
    sections = []
    for page_number, page in enumerate(reader.pages, start=1):
        normalized = normalize_text(page.extract_text() or "")
        if normalized:
            sections.append(
                DocumentSection(
                    section_id=f"sec_{document_id}_{page_number}",
                    heading_path=[f"Page {page_number}"],
                    text=normalized,
                    location=f"pdf:page:{page_number}",
                )
            )
    if not sections:
        raise IngestionError("EMPTY_DOCUMENT", "parsed PDF contains no text")
    return sections


def _text_windows(
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    segments = _bounded_segments(text, max_tokens)
    if not segments:
        return []
    windows: list[str] = []
    current: list[str] = []
    for segment in segments:
        candidate = " ".join([*current, segment])
        if current and token_count(candidate) > max_tokens:
            windows.append(" ".join(current).strip())
            current = _overlap_tail(current, overlap_tokens)
            while (
                current
                and token_count(" ".join([*current, segment])) > max_tokens
            ):
                current.pop(0)
        current.append(segment)
    if current:
        windows.append(" ".join(current).strip())
    return windows


def _bounded_segments(text: str, max_tokens: int) -> list[str]:
    segments: list[str] = []
    for sentence in split_sentences(text):
        size = token_count(sentence)
        if size <= max_tokens:
            segments.append(sentence)
            continue
        parts = re.split(r"(?<=[,，:：])\s*", sentence)
        buffer = ""
        for part in parts:
            candidate = f"{buffer} {part}".strip()
            if buffer and token_count(candidate) > max_tokens:
                segments.append(buffer)
                buffer = part
            else:
                buffer = candidate
        if buffer:
            if token_count(buffer) <= max_tokens:
                segments.append(buffer)
            else:
                step = max(1, int(len(buffer) * max_tokens / token_count(buffer)))
                segments.extend(
                    buffer[index : index + step]
                    for index in range(0, len(buffer), step)
                    if buffer[index : index + step].strip()
                )
    return segments


def _overlap_tail(segments: list[str], overlap_tokens: int) -> list[str]:
    if overlap_tokens <= 0:
        return []
    tail: list[str] = []
    size = 0
    for segment in reversed(segments):
        segment_size = token_count(segment)
        if tail and size + segment_size > overlap_tokens:
            break
        tail.insert(0, segment)
        size += segment_size
    return tail
