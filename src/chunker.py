"""
chunker.py
──────────
Semantically-aware code chunking using tree-sitter.

Extracts function_definition and class_definition nodes from Python source,
preserving decorators, docstrings, and full signatures. Falls back to
sliding-window chunking for module-level code (imports, constants, etc.).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from tree_sitter import Language, Node, Parser
import tree_sitter_python as tspython


MAX_CHUNK_LINES = 150       # split oversized functions at this line count
OVERLAP_LINES = 10          # overlap when splitting large nodes
MIN_CHUNK_CHARS = 30        # ignore trivial nodes shorter than this
MODULE_WINDOW_LINES = 40    # window size for sliding fallback on module-level code

_EXTRACT_TYPES = frozenset({"function_definition", "async_function_definition"})
_CLASS_TYPE = "class_definition"


#Data model
@dataclass
class CodeChunk:
    """A semantically coherent piece of source code."""
    text: str
    filepath: str
    start_line: int
    end_line: int
    chunk_type: str          # "function" | "class" | "method" | "module"
    name: str                # function/class name, or "" for module-level
    parent_class: str = ""   # set for methods inside a class
    language: str = "python"
    metadata: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.filepath}:{self.start_line}:{self.name}"

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "filepath": self.filepath,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_type": self.chunk_type,
            "name": self.name,
            "parent_class": self.parent_class,
            "language": self.language,
        }


#zParser setup
def _make_parser() -> Parser:
    lang = Language(tspython.language())
    return Parser(lang)


_PARSER: Optional[Parser] = None

def get_parser() -> Parser:
    global _PARSER
    if _PARSER is None:
        _PARSER = _make_parser()
    return _PARSER


#
##
# Extraction  
def _node_name(node: Node, source: bytes) -> str:
    """Return the identifier child of a function/class definition node."""
    for child in node.children:
        if child.type == "identifier":
            return source[child.start_byte:child.end_byte].decode("utf-8", errors="replace")
    return "unknown"


def _node_text(node: Node, source: bytes) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _include_decorator(node: Node, source: bytes) -> tuple[Node, str]:
    """
    Walk backwards in sibling list to prepend decorators to a function node.
    Returns the effective start node and combined text.
    """
    # tree-sitter attaches decorators as siblings before the function node
    parent = node.parent
    if parent is None:
        return node, _node_text(node, source)

    siblings = list(parent.children)
    idx = siblings.index(node)
    decorator_nodes = []
    for sib in reversed(siblings[:idx]):
        if sib.type == "decorator":
            decorator_nodes.insert(0, sib)
        else:
            break

    if not decorator_nodes:
        return node, _node_text(node, source)

    start_byte = decorator_nodes[0].start_byte
    end_byte = node.end_byte
    text = source[start_byte:end_byte].decode("utf-8", errors="replace")
    return decorator_nodes[0], text


def _split_large_chunk(
        text: str,
            filepath: str,
            base_start_line: int,
            chunk_type: str,
            name: str,
            parent_class: str,
        ) -> list[CodeChunk]:
    """
    Split a chunk that exceeds MAX_CHUNK_LINES into overlapping sub-chunks.

    """
    lines = text.splitlines()
    if len(lines) <= MAX_CHUNK_LINES:
        return [CodeChunk(
            text=text,
            filepath=filepath,
            start_line=base_start_line,
            end_line=base_start_line + len(lines) - 1,
            chunk_type=chunk_type,
            name=name,
            parent_class=parent_class,
        )]

    # First line is always the signature (def/class line)
    signature_line = lines[0]
    chunks = []
    step = MAX_CHUNK_LINES - OVERLAP_LINES
    i = 1  # skip signature; it will be prepended

    while i < len(lines):
        window = lines[i: i + MAX_CHUNK_LINES - 1]
        chunk_text = signature_line + "\n" + "\n".join(window)
        abs_start = base_start_line + i
        chunks.append(CodeChunk(
            text=chunk_text,
            filepath=filepath,
            start_line=abs_start,
            end_line=abs_start + len(window) - 1,
            chunk_type=chunk_type,
            name=f"{name}[part{len(chunks)+1}]",
            parent_class=parent_class,
        ))
        i += step

    return chunks


def _extract_from_node(
    node: Node,
    source: bytes,
    filepath: str,
    parent_class: str = "",
) -> list[CodeChunk]:
    """
    Recursively walk the AST. Extract function and class nodes as chunks.

    For class nodes, also recurse to capture methods individually.
    """
    chunks: list[CodeChunk] = []

    if node.type in _EXTRACT_TYPES:
        effective_node, text = _include_decorator(node, source)
        if len(text) < MIN_CHUNK_CHARS:
            return chunks

        name = _node_name(node, source)
        chunk_type = "method" if parent_class else "function"
        base_line = effective_node.start_point[0]
        chunks.extend(_split_large_chunk(
            text=text,
            filepath=filepath,
            base_start_line=base_line,
            chunk_type=chunk_type,
            name=name,
            parent_class=parent_class,
        ))

    elif node.type == _CLASS_TYPE:
        name = _node_name(node, source)
        class_text = _node_text(node, source)
        base_line = node.start_point[0]
        # Add the full class as one chunk
        chunks.extend(_split_large_chunk(
            text=class_text,
            filepath=filepath,
            base_start_line=base_line,
            chunk_type="class",
            name=name,
            parent_class="",
        ))

        for child in node.children:
            chunks.extend(_extract_from_node(child, source, filepath, parent_class=name))

    else:
        for child in node.children:
            chunks.extend(_extract_from_node(child, source, filepath, parent_class))

    return chunks


def _extract_module_level(source: str, filepath: str) -> list[CodeChunk]:
    """
    Sliding window over module-level lines (imports, constants, top-level
    statements) that aren't captured by function/class extraction.
    """
    lines = source.splitlines()
    chunks = []
    for i in range(0, len(lines), MODULE_WINDOW_LINES):
        window = lines[i: i + MODULE_WINDOW_LINES]
        text = "\n".join(window).strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        chunks.append(CodeChunk(
            text=text,
            filepath=filepath,
            start_line=i,
            end_line=i + len(window) - 1,
            chunk_type="module",
            name="",
        ))
    return chunks


# Public API 

def chunk_file(filepath: str, source: Optional[str] = None) -> list[CodeChunk]:
    """
    Parse a single Python file and return all semantic chunks.

    Args:
        filepath: Path to the .py file (used as metadata even if source is provided).
        source:   Optional source string. If None, reads from filepath.

    Returns:
        List of CodeChunk objects, deduplicated by id.
    """
    if source is None:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()

    if not source.strip():
        return []

    parser = get_parser()
    tree = parser.parse(bytes(source, "utf-8"))

    chunks = _extract_from_node(tree.root_node, bytes(source, "utf-8"), filepath)

    if not chunks:
        chunks = _extract_module_level(source, filepath)

    seen: set[str] = set()
    deduped = []
    for c in chunks:
        if c.id not in seen:
            seen.add(c.id)
            deduped.append(c)

    return deduped


def chunk_repo(repo_path: str, extensions: tuple[str, ...] = (".py",)) -> list[CodeChunk]:
    """
    Walk a directory tree and chunk all matching source files.

    Args:
        repo_path:  Root directory to index.
        extensions: File extensions to process.

    Returns:
        Flat list of all CodeChunk objects across all files.
    """
    all_chunks: list[CodeChunk] = []
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in {
            ".git", "__pycache__", ".venv", "venv", "node_modules",
            ".tox", "dist", "build", "eggs", ".eggs",
        }]        # Skip common non-source directories

        for fname in files:
            if any(fname.endswith(ext) for ext in extensions):
                fpath = os.path.join(root, fname)
                try:
                    all_chunks.extend(chunk_file(fpath))
                except Exception as e:
                    print(f"  [warn] skipping {fpath}: {e}")

    return all_chunks
