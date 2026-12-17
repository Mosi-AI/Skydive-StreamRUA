"""Audit a clean checkout or source archive of the seven-film presentation."""

from __future__ import annotations

import os
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

if __package__:
    from .verify import ROOT, check, check_docs, check_movies, check_study, sha
else:
    from verify import ROOT, check, check_docs, check_movies, check_study, sha

SKIP = {
    ".git",
    ".venv",
    ".local",
    ".ruff_cache",
    ".pytest_cache",
    "node_modules",
    "__pycache__",
    "runs",
    "logs",
    "browser-run",
    "dist",
    "build",
}
TEXT = {
    ".md",
    ".html",
    ".py",
    ".css",
    ".js",
    ".svg",
    ".yml",
    ".txt",
    ".json",
    ".csv",
    ".cff",
    ".vtt",
    ".sh",
    ".sha256",
}
PRIVATE = re.compile(
    r"(?<![\w.])/(?:home|Users|mnt|share|root)/[\w.-]+/"
    r"|GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{24,}"
    r"|(?:https?|ssh)://[^/\s]+:[^/\s]+@"
    r"|\b(?:sk|sk-proj)-[A-Za-z0-9_-]{30,}"
)
CHECKSUMS = "tools/showcase.sha256"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(
            val for key, val in attrs if val and key in ("src", "poster", "href")
        )


def paths(root):
    if (root / ".git").exists():
        listing = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
        return {Path(os.fsdecode(f)) for f in listing.split(b"\0") if f}
    result = set()
    for base, folders, files in os.walk(root):
        folders[:] = [name for name in folders if name not in SKIP]
        for name in folders:
            check(not (Path(base) / name).is_symlink(), name)
        result.update((Path(base) / name).relative_to(root) for name in files)
    return result


def check_links(root, rel, text, tracked):
    links = []
    if rel.suffix in {".html", ".md", ".svg"}:
        parser = Links()
        parser.feed(text)
        parser.close()
        links += parser.urls
    if rel.suffix == ".md":
        links += re.findall(r"\]\(([^)\s]+)\)", text)
    if rel.suffix == ".css":
        links += re.findall(r"""\burl\(['"]?([^)'"\s]+)""", text)
    for link in links:
        url = urlsplit(link)
        if url.scheme in {"http", "https", "mailto", "data"}:
            continue
        if not url.path and not url.netloc:
            continue
        target = (root / rel.parent / unquote(url.path)).resolve()
        valid = (
            not url.scheme
            and not url.netloc
            and target.is_relative_to(root)
            and target.exists()
            and target.relative_to(root) in tracked
        )
        if not valid:
            raise ValueError(f"Broken local link in {rel}: {link}")


def inspect_tree(root=ROOT):
    files = paths(root)
    tracked = files | {folder for f in files for folder in f.parents}
    for rel in sorted(files):
        file = root / rel
        check(
            not SKIP.intersection(rel.parts)
            and file.is_file()
            and not file.is_symlink()
            and file.resolve().is_relative_to(root),
            rel,
        )
        check(file.stat().st_size < 16 * 1024**2, rel)
        if rel.suffix in {".mp4", ".wav", ".webp", ".ttf"}:
            check(rel.parts[0] == "docs", rel)
            continue
        check(rel.suffix in TEXT or rel.name in {".gitignore", ".gitattributes"}, rel)
        body = file.read_text(encoding="utf-8")
        check(not PRIVATE.search(body), f"Possible private material in {rel}")
        check_links(root, rel, body, tracked)
        if rel.suffix == ".py":
            compile(body, str(rel), "exec")
    for required in (
        "README.md",
        "README.zh-CN.md",
        "README.en.md",
        "RUNTIME.md",
        "RUNTIME.zh-CN.md",
        "docs/v04/validation.md",
        "docs/v04/validation.zh.md",
        "docs/index.html",
        ".github/workflows/ci.yml",
        "run.sh",
        CHECKSUMS,
    ):
        check(Path(required) in files, required)
    table = {}
    for line in (root / CHECKSUMS).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        check(Path(name) not in table, name)
        table[Path(name)] = digest
    public = {f for f in files if f.parts[0] == "docs"}
    check(
        public == set(table),
        f"Unreviewed or missing published assets: {set(table) ^ public}",
    )
    for f in sorted(public):
        check(sha(root / f) == table[f], f)
    return len(files)


def main():
    print(
        f"{inspect_tree()} release files · tracked links and presentation checksums OK"
    )
    check_movies()
    check_study()
    check_docs()


if __name__ == "__main__":
    main()
