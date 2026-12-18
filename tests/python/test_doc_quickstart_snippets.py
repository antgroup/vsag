# Copyright 2024-present the vsag project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end execution smoke tests for canonical ``pyvsag`` documentation snippets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EN_DOCS_SRC = REPO_ROOT / "docs" / "docs" / "en" / "src"
ZH_DOCS_SRC = REPO_ROOT / "docs" / "docs" / "zh" / "src"

_OPEN_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([^\s`]*)")
_CLOSE_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*$")
_PYVSAG_IMPORT_RE = re.compile(
    r"^\s*(?:import\s+pyvsag\b|from\s+pyvsag\s+import\b)", re.MULTILINE
)


@dataclass(frozen=True)
class DocPythonSnippet:
    rel_path: str
    start_line: int
    body_line: int
    code: str


def extract_pyvsag_snippets(markdown_path: Path) -> list[DocPythonSnippet]:
    """Extract fenced ```python blocks that import ``pyvsag`` from ``markdown_path``."""
    assert markdown_path.is_file(), f"Missing documentation file: {markdown_path}"
    rel_path = markdown_path.relative_to(REPO_ROOT).as_posix()
    lines = markdown_path.read_text(encoding="utf-8").splitlines()

    snippets: list[DocPythonSnippet] = []
    open_fence: dict | None = None

    for idx, line in enumerate(lines, start=1):
        if open_fence is None:
            match = _OPEN_FENCE_RE.match(line)
            if match:
                lang = match.group(3).strip("{}").split(",")[0].lower()
                open_fence = {
                    "indent": len(match.group(1)),
                    "fence": match.group(2),
                    "lang": lang,
                    "start_line": idx,
                    "body": [],
                }
            continue

        close = _CLOSE_FENCE_RE.match(line)
        if (
            close
            and close.group(2)[0] == open_fence["fence"][0]
            and len(close.group(2)) >= len(open_fence["fence"])
        ):
            code = "\n".join(open_fence["body"]) + "\n"
            if open_fence["lang"] in {"python", "py", "python3"} and _PYVSAG_IMPORT_RE.search(
                code
            ):
                snippets.append(
                    DocPythonSnippet(
                        rel_path=rel_path,
                        start_line=open_fence["start_line"],
                        body_line=open_fence["start_line"] + 1,
                        code=code,
                    )
                )
            open_fence = None
            continue

        indent = open_fence["indent"]
        stripped = line[indent:] if line[:indent].strip() == "" else line
        open_fence["body"].append(stripped)

    return snippets


def _exec_snippet(snippet: DocPythonSnippet) -> dict:
    # Pad leading newlines so Python tracebacks report the exact Markdown line number.
    padded_source = ("\n" * (snippet.body_line - 1)) + snippet.code
    compiled = compile(padded_source, str(REPO_ROOT / snippet.rel_path), "exec")
    namespace: dict = {"__name__": "__doc_snippet__"}
    exec(compiled, namespace)
    return namespace


def test_quickstart_pyvsag_snippet_executes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pyvsag")
    np = pytest.importorskip("numpy")
    snippets = extract_pyvsag_snippets(EN_DOCS_SRC / "guide" / "quickstart.md")
    assert len(snippets) >= 1, "Expected runnable pyvsag snippet in guide/quickstart.md"

    monkeypatch.chdir(tmp_path)
    ns = _exec_snippet(snippets[0])

    assert (tmp_path / "hgraph.index").is_file()
    assert len(ns["neighbor_ids"]) == ns["k"]
    assert np.all(np.isfinite(ns["distances"]))
    assert np.array_equal(ns["neighbor_ids"], ns["reloaded_ids"])


def test_dense_search_pyvsag_snippets_execute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pyvsag")
    np = pytest.importorskip("numpy")
    snippets = extract_pyvsag_snippets(EN_DOCS_SRC / "scenarios" / "dense_search.md")
    assert len(snippets) >= 2, "Expected HGraph and IVF pyvsag snippets in scenarios/dense_search.md"

    for index, snippet in enumerate(snippets):
        run_dir = tmp_path / f"dense_{index}"
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        ns = _exec_snippet(snippet)
        assert len(ns["hit_ids"]) == 10
        assert len(ns["hit_dists"]) == 10
        assert np.all(np.isfinite(ns["hit_dists"]))

    # Second snippet queries IVF with vectors[0], so ID 0 should appear in top-10.
    assert 0 in set(np.asarray(ns["hit_ids"]).tolist())


def test_sparse_search_pyvsag_snippet_executes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pyvsag")
    np = pytest.importorskip("numpy")
    snippets = extract_pyvsag_snippets(EN_DOCS_SRC / "scenarios" / "sparse_search.md")
    assert len(snippets) >= 1, "Expected runnable sindi_v2 snippet in scenarios/sparse_search.md"

    monkeypatch.chdir(tmp_path)
    ns = _exec_snippet(snippets[0])

    assert (tmp_path / "sindi_v2.index").is_file()
    assert ns["res_ids"].shape == (2, 2)
    assert ns["res_dists"].shape == (2, 2)
    assert set(np.asarray(ns["res_ids"]).flatten().tolist()).issubset({1001, 1002, 1003})


@pytest.mark.parametrize(
    "rel_page",
    [
        Path("guide/quickstart.md"),
        Path("scenarios/dense_search.md"),
        Path("scenarios/sparse_search.md"),
    ],
)
def test_zh_mirror_pyvsag_snippets_compile_and_match_count(rel_page: Path):
    en_snippets = extract_pyvsag_snippets(EN_DOCS_SRC / rel_page)
    zh_snippets = extract_pyvsag_snippets(ZH_DOCS_SRC / rel_page)
    assert len(zh_snippets) == len(en_snippets)
    for snippet in zh_snippets:
        compile(snippet.code, snippet.rel_path, "exec")
