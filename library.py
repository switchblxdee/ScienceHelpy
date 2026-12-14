"""Local PDF library, structured text extraction and previews."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import RLock

import pymupdf

from event_delivery import EventStore
import retrieval

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 300
PDF_LOCK = RLock()  # PyMuPDF does not support concurrent calls from threads.
EMPTY_METADATA = ("", "", "")


class InvalidPDF(ValueError):
    pass


@dataclass(frozen=True)
class Paper:
    file: str
    title: str
    authors: str
    page_count: int
    arxiv_id: str = ""


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class IndexedPaper:
    paper: Paper
    pages: tuple[Page, ...]
    content_version: str


def read_pdf(data: bytes, name: str, metadata: tuple[str, str, str] = EMPTY_METADATA, *, index: bool = True) -> IndexedPaper:
    if len(data) > MAX_PDF_BYTES or not data.startswith(b"%PDF-"):
        raise InvalidPDF("Нужен PDF размером до 25 МБ.")
    with PDF_LOCK:
        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass or not 0 < len(document) <= MAX_PAGES:
                    raise InvalidPDF("Нужен PDF без пароля, до 300 страниц.")
                meta = document.metadata or {}
                pages = []
                for number, page in enumerate(document if index else (), 1):
                    content = page_text(page)
                    if any(c.isalpha() for c in content):
                        pages.append(Page(number, content))
                title_hint, author_hint, arxiv_id = metadata
                title = title_hint or " ".join((meta.get("title") or "").split())
                if not title or title.lower().startswith("arxiv:"):
                    title = first_page_title(document[0])
                authors = author_hint or " ".join((meta.get("author") or "").split())
                paper = Paper(name, (title or Path(name).stem)[:240],
                              authors[:300], len(document), arxiv_id)
        except (pymupdf.FileDataError, RuntimeError) as error:
            raise InvalidPDF("Не удалось прочитать PDF.") from error
    return IndexedPaper(paper, tuple(pages), sha256(data).hexdigest() if index else "")


def page_text(page: pymupdf.Page) -> str:
    """Preserve native block order so two columns do not get read across rows."""
    flags = pymupdf.TEXTFLAGS_BLOCKS & ~pymupdf.TEXT_PRESERVE_LIGATURES & ~pymupdf.TEXT_PRESERVE_IMAGES
    paragraphs = []
    for block in page.get_text("blocks", flags=flags):
        if block[6] != 0:
            continue
        text = block[4].replace("\u200b", "").replace("\x00", " ")
        # Restore words split by a line break, keeping compound forms such as left-to-right.
        text = re.sub(r"(\w+-\w+-)\s*\n(?=\w)", r"\1", text)
        text = re.sub(r"(?<=[a-zа-яё])[-\u00ad][ \t]*\n(?=[a-zа-яё])", "", text)
        text = " ".join(text.split())
        if text and not (text.isdecimal() and block[1] > page.rect.height * 0.9):
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def first_page_title(page: pymupdf.Page) -> str:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            if abs(line["dir"][1]) > 0.1:
                continue
            y = line["bbox"][1]
            if y > page.rect.height * 0.42:
                continue
            text = "".join(span["text"] for span in line["spans"]).strip()
            if len(text) >= 4 and not text.lower().startswith("arxiv:"):
                size = max(span["size"] for span in line["spans"])
                lines.append((y, size, text))
    if not lines:
        return ""
    size = max(line[1] for line in lines)
    selected = sorted(line for line in lines if line[1] >= size - 0.15)
    top = selected[0][0]
    return " ".join(text for y, _, text in selected if y - top <= 4 * size)


class Library:
    def __init__(self, path: Path, events: EventStore, metadata: dict[str, tuple[str, str, str]] | None = None):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.events = events
        self.metadata = metadata or {}
        self._cache = {}
        self._paper_cache = {}
        self._lock = RLock()

    def pdf_path(self, name: str) -> Path | None:
        if not name or Path(name).name != name or not name.lower().endswith(".pdf"):
            return None
        path = self.path / name
        return path if path.is_file() and not path.is_symlink() else None

    def _metadata(self, path: Path) -> tuple[str, str, str]:
        if path.name in self.metadata:
            return self.metadata[path.name]
        sidecar = path.with_suffix(".meta.json")
        try:
            if sidecar.is_symlink() or sidecar.stat().st_size > 4096:
                return EMPTY_METADATA
            values = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(values, list) and len(values) == 3 and all(isinstance(value, str) for value in values):
                return tuple(values)
        except (OSError, ValueError):
            pass
        return EMPTY_METADATA

    @staticmethod
    def _version(path: Path):
        info = path.stat()
        try:
            meta = path.with_suffix(".meta.json").lstat()
            sidecar = (meta.st_ino, meta.st_mtime_ns, meta.st_size)
        except FileNotFoundError:
            sidecar = None
        return info.st_ino, info.st_mtime_ns, info.st_size, sidecar

    @staticmethod
    def opening_text(path: Path) -> str:
        with PDF_LOCK, pymupdf.open(path) as document:
            return " ".join(document[0].get_text(sort=True).replace("\x00", " ").split())[:3000]

    def get(self, name: str) -> IndexedPaper | None:
        with self._lock:
            path = self.pdf_path(name)
            if path is None:
                self._cache.pop(name, None)
                return None
            try:
                version = self._version(path)
            except OSError:
                return None
            cached = self._cache.get(name)
            if cached is not None and cached[0] == version:
                return cached[1]
            try:
                with path.open("rb") as file:
                    entry = read_pdf(file.read(MAX_PDF_BYTES + 1), name, self._metadata(path))
            except (InvalidPDF, OSError):
                self.events.publish("paperPreparationFailed", paper_file=name, reason="unreadable_pdf")
                entry = None
            else:
                self._record_preparation(entry)
            self._cache[name] = (version, entry)
            return entry

    def inspect(self, name: str) -> Paper | None:
        """Read catalog fields without extracting text from every page."""
        with self._lock:
            path = self.pdf_path(name)
            if path is None:
                return None
            try:
                version = self._version(path)
                indexed = self._cache.get(name)
                if indexed is not None and indexed[0] == version and indexed[1] is not None:
                    return indexed[1].paper
                cached = self._paper_cache.get(name)
                if cached is not None and cached[0] == version:
                    return cached[1]
                with path.open("rb") as file:
                    paper = read_pdf(file.read(MAX_PDF_BYTES + 1), name, self._metadata(path), index=False).paper
            except (InvalidPDF, OSError):
                return None
            self._paper_cache[name] = (version, paper)
            return paper

    def catalog(self) -> list[Paper]:
        with self._lock:
            names = sorted(path.name for path in self.path.iterdir() if self.pdf_path(path.name))
            for removed in self._paper_cache.keys() - set(names):
                del self._paper_cache[removed]
            return [paper for name in names if (paper := self.inspect(name)) is not None]

    def entries(self) -> list[IndexedPaper]:
        with self._lock:
            names = sorted(path.name for path in self.path.iterdir() if self.pdf_path(path.name))
            for removed in self._cache.keys() - set(names):
                del self._cache[removed]
            return [entry for name in names if (entry := self.get(name)) is not None]

    def _record_preparation(self, entry: IndexedPaper) -> None:
        fields = {"paper_file": entry.paper.file, "entity_version": entry.content_version}
        if entry.pages:
            self.events.publish("paperContentPrepared", **fields)
            self.events.publish("paperMadeSearchable", **fields)
        else:
            self.events.publish("paperPreparationFailed", **fields, reason="no_text")

    def add(self, data: bytes, name: str | None = None,
            metadata: tuple[str, str, str] | None = None) -> tuple[Paper, bool]:
        name = name or f"{sha256(data).hexdigest()[:24]}.pdf"
        if not re.fullmatch(r"[a-zA-Z0-9_-]+\.pdf", name):
            raise InvalidPDF("Недопустимое имя PDF.")
        with self._lock:
            path = self.path / name
            existing = self.get(name)
            if existing is not None:
                return existing.paper, False
            self.events.publish("paperImportRequested", paper_file=name)
            try:
                entry = read_pdf(data, name, metadata or self._metadata(path))
                if metadata:
                    atomic_write(path.with_suffix(".meta.json"), json.dumps(metadata).encode())
                atomic_write(path, data)
            except (InvalidPDF, OSError) as error:
                self.events.publish("paperImportFailed", paper_file=name, reason=type(error).__name__)
                raise
            self._cache[name] = (self._version(path), entry)
            self.events.publish("paperAddedToLibrary", paper_file=name, entity_version=entry.content_version)
            self._record_preparation(entry)
            return entry.paper, True

    def search(self, query: str | tuple[str, ...], file: str | None = None, limit: int = 5,
               *, remote=None) -> list[dict]:
        queries = (query,) if isinstance(query, str) else query
        if file:
            entry = self.get(file)
            return retrieval.search([entry], queries, limit, remote) if entry else []
        # Never pass the entire library to a remote service.
        return retrieval.search(self.entries(), queries, limit)

    def page_sizes(self, paper: Paper) -> list[tuple[int, int]]:
        """Reserve the right space for each sheet before loading any previews."""
        fallback = (700, 990)
        path = self.pdf_path(paper.file)
        if path is not None:
            try:
                with PDF_LOCK, pymupdf.open(path) as doc:
                    if len(doc) == paper.page_count and not doc.needs_pass:
                        sizes = []
                        for page in doc:
                            rect = page.rect
                            sizes.append((max(1, round(rect.width)), max(1, round(rect.height))))
                        return sizes
            except (OSError, RuntimeError, ValueError, OverflowError, pymupdf.FileDataError):
                pass
        return [fallback] * paper.page_count

    def page_preview(self, name: str, number: int) -> tuple[Path, str] | None:
        path = self.pdf_path(name)
        if path is None or not 1 <= number <= MAX_PAGES:
            return None
        try:
            info = path.stat()
        except OSError:
            return None
        return path, f"{info.st_ino:x}-{info.st_mtime_ns:x}-{info.st_size:x}-{number}"

    def overview(self, file: str) -> list[dict]:
        entry = self.get(file)
        if not entry:
            return []
        return [
            {"file": file, "title": entry.paper.title, "page": page.number,
             "text": page.text[:1600] + ("…" if len(page.text) > 1600 else "")}
            for page in entry.pages[:3]
        ]


@lru_cache(maxsize=32)
def render_pdf_page(path: Path, number: int, revision: str) -> bytes | None:
    """The revision in the cache key invalidates previews when the PDF changes."""
    return _render_page(path, number, 2, 1400)


@lru_cache(maxsize=4)
def render_pdf_detail(path: Path, number: int, revision: str) -> bytes | None:
    """Keep only a few enlarged pages without displacing normal previews."""
    return _render_page(path, number, 4, 3200)


def _render_page(path: Path, number: int, density: int, max_edge: int) -> bytes | None:
    try:
        with PDF_LOCK, pymupdf.open(path) as doc:
            if doc.needs_pass or number > len(doc):
                return None
            page = doc[number - 1]
            scale = min(density, max_edge / max(page.rect.width, page.rect.height, 1))
            return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
    except (OSError, RuntimeError, pymupdf.FileDataError):
        return None


def atomic_write(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
