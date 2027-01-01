"""Read-only source navigation in an immutable Git snapshot."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


GRAMMARS = {".c": "c", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
            ".hh": "cpp", ".hpp": "cpp", ".hxx": "cpp", ".ipp": "cpp", ".inl": "cpp",
            ".java": "java", ".py": "python", ".pyi": "python"}
EXCLUDED = {"node_modules", "vendor", "third_party", "build", "dist", ".venv", "__pycache__"}
FUNCTIONS = {"function_definition", "method_declaration", "constructor_declaration"}
CALLS = {"call_expression", "method_invocation", "object_creation_expression", "call"}


def git(directory, *args, timeout=180, input_bytes=None):
    proc = subprocess.run(["git", *args], cwd=directory, input=input_bytes, capture_output=True,
                          timeout=timeout)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[-500:].strip() or "Git command failed")
    return proc.stdout


def repository_url(row):
    value = next((row[k] for k in ("repo_url", "repository_url", "project_url", "repository", "codeLink", "project")
                  if row.get(k)), "")
    if isinstance(value, dict):
        value = value.get("clone_url") or value.get("url") or value.get("html_url") or ""
    if not isinstance(value, str) or not value:
        raise ValueError("Repository mode requires a repository URL or owner/project")
    if Path(value).is_absolute() and Path(value).is_dir():
        return str(Path(value).resolve())
    if re.fullmatch(r"[\w.-]+/[\w.-]+", value) and ".." not in value.split("/"):
        value = "https://github.com/" + value
    url = urlsplit(value)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Expected an HTTPS repository URL, owner/project, or existing absolute local directory")
    if url.hostname == "github.com":
        commit_link = re.fullmatch(r"/([\w.-]+/[\w.-]+)/commit/[0-9a-fA-F]{7,64}/?", url.path)
        if commit_link:
            return "https://github.com/" + commit_link.group(1)
    return value


def snapshot(row, cache, timeout):
    url = repository_url(row)
    pinned = next((row[k] for k in ("parent_commit_id", "parent_commit", "parent_sha", "snapshot_sha")
                   if row.get(k)), None)
    revision = pinned or row.get("commit_id") or row.get("commit") or row.get("sha")
    if not isinstance(revision, str) or not re.fullmatch(r"(?:[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64})", revision):
        raise ValueError("Repository mode requires a Git commit ID or explicit snapshot SHA")
    directory = cache / hashlib.sha256(url.encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    if not directory.is_dir():
        with TemporaryDirectory(dir=cache) as tmp:
            clone = Path(tmp) / "repo"
            git(None, "clone", "--bare", "--no-tags", "--no-local", "--", url, str(clone), timeout=timeout)
            try:
                clone.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    try:
        git(directory, "rev-parse", "--verify", revision + "^{commit}", timeout=timeout)
    except ValueError:
        git(directory, "fetch", "--no-tags", "origin", revision, timeout=timeout)
    expression = revision + ("^{commit}" if pinned else "^1")
    sha = git(directory, "rev-parse", "--verify", expression, timeout=timeout).decode().strip()
    return directory, sha


@lru_cache(maxsize=4)
def parser(grammar):
    try:
        from tree_sitter import Language, Parser
        module = importlib.import_module("tree_sitter_" + grammar)
    except ImportError as exc:
        raise RuntimeError("Install the packages in requirements-repo.txt for repository lookup") from exc
    return Parser(Language(module.language()))


def symbol(node):
    while node is not None:
        if node.type in {"identifier", "type_identifier", "field_identifier", "operator_name", "destructor_name"}:
            return node.text.decode("utf-8", errors="replace")
        child = None
        for field in ("declarator", "name", "field", "attribute", "type"):
            child = node.child_by_field_name(field)
            if child is not None:
                break
        node = child
    return ""


@dataclass(frozen=True)
class Definition:
    name: str
    start: int
    end: int
    calls: tuple


def parse_definitions(source, language):
    root = parser(language).parse(source).root_node
    definitions = []
    stack = [(root, None)]
    while stack:
        node, owner = stack.pop()
        if node.type in FUNCTIONS:
            name = symbol(node.child_by_field_name("name") or node.child_by_field_name("declarator"))
            owner = []
            if name:
                definitions.append((name, node.start_point.row + 1, node.end_point.row + 1, owner))
        elif node.type in CALLS and owner is not None:
            target = (node.child_by_field_name("function") or node.child_by_field_name("name")
                      or node.child_by_field_name("type"))
            name = symbol(target)
            if name:
                owner.append((name, node.start_point.row + 1))
        stack.extend((child, owner) for child in reversed(node.named_children))
    return [Definition(name, start, end, tuple(calls)) for name, start, end, calls in definitions]


def grammar(path):
    suffix = PurePosixPath(path).suffix
    return "cpp" if suffix == ".C" else GRAMMARS.get(suffix.lower())


def family(path):
    lang = grammar(path)
    return "c/c++" if lang in {"c", "cpp"} else lang


class SourceIndex:
    def __init__(self, directory, sha, max_bytes, timeout):
        self.directory, self.sha, self.timeout = directory, sha, timeout
        listing = git(directory, "ls-tree", "-rlz", sha, timeout=timeout)
        self.blobs = {}
        for item in listing.split(b"\0"):
            if not item:
                continue
            header, raw_path = item.split(b"\t", 1)
            mode, _, oid, size = header.split()
            path = raw_path.decode("utf-8", errors="replace")
            parts = PurePosixPath(path)
            if (mode in (b"100644", b"100755") and grammar(path)
                    and not EXCLUDED.intersection(parts.parts) and int(size) <= max_bytes):
                self.blobs[path] = oid.decode("ascii")
        self.by_file = {}
        self.by_name = defaultdict(list)
        self.by_callee = defaultdict(list)
        # Stream blobs through one Git process, including files outside the target directory.
        with subprocess.Popen(["git", "cat-file", "--batch"], cwd=directory,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
            try:
                for path, oid in self.blobs.items():
                    batch.stdin.write((oid + "\n").encode())
                    batch.stdin.flush()
                    header = batch.stdout.readline().split()
                    if len(header) != 3 or header[1] != b"blob":
                        raise ValueError("Missing source blob for " + path)
                    raw = batch.stdout.read(int(header[2]))
                    if batch.stdout.read(1) != b"\n":
                        raise ValueError("Truncated source blob for " + path)
                    defs = parse_definitions(raw, grammar(path))
                    self.by_file[path] = defs
                    for d in defs:
                        self.by_name[family(path), d.name].append((path, d))
                        for name, line in d.calls:
                            self.by_callee[family(path), name].append((path, d, line))
            finally:
                batch.stdin.close()

    def source(self, path):
        if path not in self.blobs:
            raise ValueError(f"File outside indexed source snapshot: {path}")
        return git(self.directory, "cat-file", "blob", self.blobs[path], timeout=self.timeout).decode(
            "utf-8", errors="replace")

    def lookup(self, tool, path, name, start=None):
        if path not in self.by_file:
            raise ValueError(f"Unknown source path: {path}")
        selected = [d for d in self.by_file[path] if d.name == name and (start is None or start == d.start)]
        if not selected:
            raise ValueError(f"No definition of {name} in {path}")
        if tool == "find_callers":
            return [dict(file_path=p, function=d.name, start_line=d.start, call_line=line)
                    for p, d, line in self.by_callee.get((family(path), name), ())[:40]]
        if tool != "find_callees":
            raise ValueError(f"Unknown lookup tool: {tool}")
        return [dict(call_line=line, symbol=callee, candidates=[
            dict(file_path=p, start_line=other.start, end_line=other.end)
            for p, other in self.by_name.get((family(path), callee), ())[:12]])
                for d in selected for callee, line in d.calls][:40]


@lru_cache(maxsize=2)
def source_index(directory, sha, max_bytes, timeout):
    return SourceIndex(directory, sha, max_bytes, timeout)


class LookupSession:
    """Track which source lines OpenClaw has seen in this sample."""
    def __init__(self, index, target, max_related, max_chars):
        self.index, self.target = index, target
        self.max_related, self.max_chars = max_related, max_chars
        self.target_source = index.source(target)
        self.files = {target: self.target_source.splitlines()}
        self.visible = defaultdict(list)

    def read(self, path, start, end):
        if path not in self.files:
            if len(self.files) - 1 >= self.max_related:
                raise ValueError("Related file budget exhausted")
            self.files[path] = self.index.source(path).splitlines()
        lines = self.files[path]
        if type(start) is not int or type(end) is not int or not 1 <= start <= end or start > len(lines):
            raise ValueError("Expected a valid 1-based inclusive line range")
        end = min(end, len(lines))
        selected = []
        size = 0
        for line in lines[start - 1:end]:
            if size + len(line) + 1 > self.max_chars:
                break
            selected.append(line)
            size += len(line) + 1
        if not selected:
            raise ValueError("Requested line exceeds the source window budget")
        end = start + len(selected) - 1
        self.visible[path].append((start, end))
        return dict(file_path=path, start_line=start, end_line=end, code="\n".join(selected))

    def span(self, path, start, end):
        if (type(start) is not int or type(end) is not int or start > end or
                not any(a <= start <= end <= b for a, b in self.visible.get(path, ()))):
            raise ValueError(f"Read the complete span before citing it: {path} {start}-{end}")
        return "\n".join(self.files[path][start - 1:end])

    def dispatch(self, call):
        tool, path = call.get("tool"), call.get("file_path", self.target)
        if not isinstance(path, str) or path not in self.index.by_file:
            raise ValueError("Expected an indexed repository-relative file_path")
        if tool == "open_file":
            return self.read(path, call.get("start_line"), call.get("end_line"))
        if tool == "list_symbols":
            start = call.get("start_line", 1)
            if type(start) is not int or start < 1:
                raise ValueError("Expected a positive start_line")
            return [dict(name=d.name, start_line=d.start, end_line=d.end)
                    for d in self.index.by_file[path] if d.end >= start][:60]
        return self.index.lookup(tool, path, call.get("symbol"), call.get("start_line"))
