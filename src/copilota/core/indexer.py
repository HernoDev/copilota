"""Indexador: orquesta parsing, chunking y embedding para almacenar código en la vector DB."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import git

from copilota.core.embedder import EmbeddingModel
from copilota.parser.registry import ParserRegistry
from copilota.storage.models import ASTNode, CodeChunk, NodeType
from copilota.storage.vector_db import VectorStore

CHUNKED_NODE_TYPES = (
    NodeType.FUNCTION,
    NodeType.METHOD,
    NodeType.CLASS,
    NodeType.INTERFACE,
    NodeType.STRUCT,
    NodeType.TRAIT,
    NodeType.ENUM,
    NodeType.SECTION,
    NodeType.IMPORT,
    NodeType.MODULE,
    NodeType.VARIABLE,
)


@dataclass
class IndexResult:
    repo_id: str
    files: int
    chunks: int


class Indexer:
    """Indexa repositorios Git en la vector DB, con un namespace por repo."""

    def __init__(self, vector_store: VectorStore, embedder: EmbeddingModel):
        self._store = vector_store
        self._embedder = embedder

    def index_repo(self, repo_path: str | Path, exclude: list[str] | None = None) -> IndexResult:
        repo_path = Path(repo_path).resolve()
        repo_id = str(repo_path)
        exclude = exclude or []

        # Intentar usar git (respetando .gitignore); si no hay repo, fallback a os.walk
        try:
            repo = git.Repo(str(repo_path), search_parent_directories=True)
            repo_path = Path(repo.working_tree_dir)
            repo_id = str(repo_path)
            file_iter = self._iter_files_git(repo, repo_path)
        except git.InvalidGitRepositoryError:
            file_iter = self._iter_files_walk(repo_path)

        self._store.delete_by_repo(repo_id)

        files = 0
        total_chunks = 0
        for rel_path in file_iter:
            if self._is_excluded(rel_path, exclude):
                continue
            if not ParserRegistry.has_parser_for_file(rel_path):
                continue
            try:
                total_chunks += self._index_file(repo_path, rel_path, repo_id)
                files += 1
            except Exception:
                continue

        return IndexResult(repo_id=repo_id, files=files, chunks=total_chunks)

    @staticmethod
    def _is_excluded(rel_path: Path, patterns: list[str]) -> bool:
        s = rel_path.as_posix()
        for pattern in patterns:
            if fnmatch(s, pattern):
                return True
            if fnmatch(s, pattern.rstrip("/") + "/*"):
                return True
        return False

    def _iter_files_git(self, repo: git.Repo, repo_path: Path):
        """Lista archivos usando git ls-files (respetando .gitignore)."""
        raw = repo.git.ls_files("--cached", "--others", "--exclude-standard")
        for rel in raw.splitlines():
            rel_path = Path(rel)
            if (repo_path / rel_path).is_file():
                yield rel_path

    # Directorios que nunca se indexan (equivalente a un .gitignore mínimo)
    _WALK_EXCLUDE_DIRS = {
        ".git", "node_modules", "vendor", "__pycache__", ".venv",
        "var", "dist", "build", ".idea", ".vscode", "target",
    }

    def _iter_files_walk(self, repo_path: Path):
        """Fallback sin git: os.walk + exclusión por directorio + .gitignore si existe."""
        gitignore_patterns = self._load_gitignore(repo_path)
        for dirpath, dirnames, filenames in os.walk(repo_path):
            dirnames[:] = [
                d for d in dirnames
                if d not in self._WALK_EXCLUDE_DIRS
                and not any(fnmatch(d, p) for p in gitignore_patterns)
            ]
            for fname in filenames:
                rel = Path(dirpath, fname).relative_to(repo_path)
                if any(fnmatch(rel.as_posix(), p) for p in gitignore_patterns):
                    continue
                if (repo_path / rel).is_file():
                    yield rel

    def _index_file(self, repo_path: Path, rel_path: Path, repo_id: str) -> int:
        source = (repo_path / rel_path).read_text(encoding="utf-8", errors="ignore")
        parser = ParserRegistry.get_for_file(rel_path)

        nodes = parser.parse_file(rel_path, source)
        if not nodes:
            return 0

        chunks = self._create_chunks(nodes, repo_id)
        if not chunks:
            return 0

        texts = [c.embedding_text for c in chunks]
        embeddings = self._embedder.encode(texts)
        self._store.add_chunks(chunks, embeddings)
        return len(chunks)

    def _create_chunks(self, nodes: list[ASTNode], repo_id: str) -> list[CodeChunk]:
        chunks = []
        for node in nodes:
            if node.node_type in CHUNKED_NODE_TYPES:
                parser = ParserRegistry.get_for_language(node.language)
                chunk_text = parser.get_chunk_text(node)
                chunk_id = self._make_chunk_id(repo_id, node)
                chunks.append(
                    CodeChunk(
                        id=chunk_id,
                        node=node,
                        embedding_text=chunk_text,
                        metadata={"repo": repo_id},
                    )
                )
        return chunks

    @staticmethod
    def _make_chunk_id(repo_id: str, node: ASTNode) -> str:
        raw = f"{repo_id}:{node.filepath}:{node.start_line}:{node.name}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def _load_gitignore(repo_path: Path) -> list[str]:
        """Lee .gitignore de la raíz del proyecto (si existe) y devuelve los patterns."""
        gi = repo_path / ".gitignore"
        if not gi.is_file():
            return []
        patterns = []
        for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("/"):
                line = line[1:]
            patterns.append(line)
        return patterns
