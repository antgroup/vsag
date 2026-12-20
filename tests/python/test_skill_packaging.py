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

"""Packaging, schema, and CLI tests for the bundled ``vsag-usage`` AI agent skill."""

import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import pyvsag

_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


def _parse_frontmatter(markdown_text: str) -> dict[str, str]:
    match = _FRONTMATTER_RE.match(markdown_text)
    assert match is not None, "SKILL.md must begin with YAML frontmatter delimited by ---"
    fields: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert ":" in line, f"Malformed frontmatter line: {raw_line!r}"
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip().strip("\"'")
    return fields


def _extract_json_blocks(markdown_path: Path) -> list[dict]:
    text = markdown_path.read_text(encoding="utf-8")
    raw_blocks = _JSON_FENCE_RE.findall(text)
    parsed = []
    for index, raw in enumerate(raw_blocks, start=1):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"Invalid JSON in {markdown_path.name} block #{index}: {exc}\n{raw}"
            ) from exc
        assert isinstance(obj, dict), f"Expected JSON object in {markdown_path.name} block #{index}"
        parsed.append(obj)
    return parsed


def test_get_skill_path_and_frontmatter():
    assert "get_skill_path" in pyvsag.__all__
    skill_dir = pyvsag.get_skill_path()
    assert isinstance(skill_dir, Path)
    assert skill_dir.is_dir()

    pkg_dir = Path(pyvsag.__file__).resolve().parent
    if pkg_dir.parent.name != "python":
        # When imported from an installed wheel in site-packages, the skill must be bundled inside pyvsag/.
        assert skill_dir == pkg_dir / "skills" / "vsag-usage"

    skill_md = skill_dir / "SKILL.md"
    recipes_md = skill_dir / "references" / "json-recipes.md"
    assert skill_md.is_file()
    assert recipes_md.is_file()

    content = skill_md.read_text(encoding="utf-8")
    frontmatter = _parse_frontmatter(content)
    assert frontmatter.get("name") == "vsag-usage"
    description = frontmatter.get("description", "")
    assert "pyvsag" in description and "VSAG" in description

    line_count = len(content.splitlines())
    assert 160 <= line_count <= 280, f"Expected concise SKILL.md (~180-260 lines), got {line_count}"

    required_tokens = (
        '"hgraph"',
        '"ivf"',
        '"sindi_v2"',
        '"simq"',
        '"pyramid"',
        '"lazy_hgraph"',
        '"brute_force"',
        '"rabitq"',
        "Owner(false)",
        "CheckValid",
        "SerializeStreaming",
        "Index::Load",
        "ef_search",
        "references/json-recipes.md",
        "https://vsag.io/llms-core.txt",
        "https://vsag.io/docs/schemas/",
    )
    for token in required_tokens:
        assert token in content, f"SKILL.md is missing required guidance token: {token}"


def test_skill_and_json_recipes_parse_cleanly():
    skill_dir = pyvsag.get_skill_path()
    _extract_json_blocks(skill_dir / "SKILL.md")
    blocks = _extract_json_blocks(skill_dir / "references" / "json-recipes.md")
    assert len(blocks) >= 16

    assert any(
        b.get("dtype") == "float32"
        and b.get("index_param", {}).get("base_quantization_type") == "sq8"
        and b.get("index_param", {}).get("use_reorder") is True
        for b in blocks
    )
    assert any(b.get("index_param", {}).get("partition_strategy_type") == "ivf" for b in blocks)
    assert any(
        b.get("dtype") == "sparse"
        and b.get("metric_type") == "ip"
        and b.get("index_param", {}).get("term_io", {}).get("type") == "memory_io"
        for b in blocks
    )
    assert any(
        b.get("metric_type") == "ip"
        and "coarse_k" in b.get("index_param", {})
        and "rerank_k" in b.get("index_param", {})
        for b in blocks
    )
    assert any(b.get("index_param", {}).get("no_build_levels") == [0] for b in blocks)
    assert any(
        "transition_threshold" in b.get("lazy_hgraph", {})
        and "hgraph" in b.get("lazy_hgraph", {})
        for b in blocks
    )
    assert any(set(b.keys()) == {"dtype", "metric_type", "dim"} for b in blocks)
    assert any(b.get("index_param", {}).get("precise_io_type") == "async_io" for b in blocks)
    assert any(
        b.get("index_param", {}).get("base_quantization_type") == "rabitq"
        and b.get("index_param", {}).get("precise_quantization_type") == "rabitq"
        and b.get("index_param", {}).get("rabitq_bits_per_dim_base") == 3
        and b.get("index_param", {}).get("rabitq_bits_per_dim_precise") == 5
        for b in blocks
    )
    assert any(b.get("index_param", {}).get("use_attribute_filter") is True for b in blocks)

    # Search envelopes
    assert any("hgraph" in b and "ef_search" in b["hgraph"] for b in blocks)
    assert any("ivf" in b and "scan_buckets_count" in b["ivf"] for b in blocks)
    assert any("sindi_v2" in b and "n_candidate" in b["sindi_v2"] for b in blocks)
    assert any("simq" in b and "coarse_k" in b["simq"] for b in blocks)
    assert any("pyramid" in b and "ef_search" in b["pyramid"] for b in blocks)
    assert any(b == {"parallelism": 4} for b in blocks)
    assert any(b.get("hgraph", {}).get("rabitq_one_bit_search") is True for b in blocks)


def test_in_memory_recipes_accepted_by_native_engine():
    skill_dir = pyvsag.get_skill_path()
    blocks = _extract_json_blocks(skill_dir / "references" / "json-recipes.md")

    def find_block(predicate):
        return copy.deepcopy(next(b for b in blocks if predicate(b)))

    dim = 32
    num_elements = 64
    rng = np.random.default_rng(17)
    vectors = np.ascontiguousarray(rng.random((num_elements, dim), dtype=np.float32))
    ids = np.arange(num_elements, dtype=np.int64)

    # 1. HGraph recipe
    hgraph_build = find_block(
        lambda b: b.get("dtype") == "float32"
        and b.get("index_param", {}).get("base_quantization_type") == "sq8"
        and "precise_io_type" not in b.get("index_param", {})
        and "use_attribute_filter" not in b.get("index_param", {})
        and "no_build_levels" not in b.get("index_param", {})
        and "partition_strategy_type" not in b.get("index_param", {})
    )
    hgraph_search = find_block(
        lambda b: "hgraph" in b
        and "enable_reorder" in b["hgraph"]
    )
    hgraph_build["dim"] = dim
    hgraph_index = pyvsag.Index("hgraph", json.dumps(hgraph_build))
    assert hgraph_index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim) == []
    hit_ids, _ = hgraph_index.knn_search(vectors[0], k=5, parameters=json.dumps(hgraph_search))
    assert len(hit_ids) == 5

    # 2. IVF recipe
    ivf_build = find_block(lambda b: b.get("index_param", {}).get("partition_strategy_type") == "ivf")
    ivf_search = find_block(lambda b: "ivf" in b and "scan_buckets_count" in b["ivf"])
    ivf_build["dim"] = dim
    ivf_build["index_param"]["buckets_count"] = 8
    ivf_search["ivf"]["scan_buckets_count"] = 4
    ivf_index = pyvsag.Index("ivf", json.dumps(ivf_build))
    assert ivf_index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim) == []
    hit_ids, _ = ivf_index.knn_search(vectors[0], k=5, parameters=json.dumps(ivf_search))
    assert len(hit_ids) == 5

    # 3. SINDI_V2 recipe
    sindi_build = find_block(
        lambda b: b.get("dtype") == "sparse"
        and b.get("index_param", {}).get("term_io", {}).get("type") == "memory_io"
    )
    sindi_search = find_block(lambda b: "sindi_v2" in b and "n_candidate" in b["sindi_v2"])
    sindi_index = pyvsag.Index("sindi_v2", json.dumps(sindi_build))
    ptrs = np.array([0, 3, 6, 9], dtype=np.uint32)
    cols = np.array([1, 5, 10, 2, 5, 12, 1, 2, 20], dtype=np.uint32)
    vals = np.array([1.0, 0.5, 2.0, 0.8, 1.2, 0.4, 1.5, 0.9, 1.1], dtype=np.float32)
    sparse_ids = np.array([10, 20, 30], dtype=np.int64)
    assert sindi_index.build(index_pointers=ptrs, indices=cols, values=vals, ids=sparse_ids) == []
    s_ids, _ = sindi_index.knn_search(
        np.array([0, 2], dtype=np.uint32),
        np.array([1, 5], dtype=np.uint32),
        np.array([1.0, 1.0], dtype=np.float32),
        k=2,
        parameters=json.dumps(sindi_search),
    )
    assert s_ids.shape == (1, 2)

    # 4. LazyHGraph recipe
    lazy_build = find_block(lambda b: "lazy_hgraph" in b)
    lazy_search = find_block(lambda b: b == {"hgraph": {"ef_search": 100}})
    lazy_build["dim"] = dim
    lazy_index = pyvsag.Index("lazy_hgraph", json.dumps(lazy_build))
    assert lazy_index.add(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim) == []
    hit_ids, _ = lazy_index.knn_search(vectors[0], k=5, parameters=json.dumps(lazy_search))
    assert len(hit_ids) == 5

    # 5. BruteForce recipe
    bf_build = find_block(lambda b: set(b.keys()) == {"dtype", "metric_type", "dim"})
    bf_search = find_block(lambda b: b == {"parallelism": 4})
    bf_build["dim"] = dim
    bf_index = pyvsag.Index("brute_force", json.dumps(bf_build))
    assert bf_index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim) == []
    hit_ids, _ = bf_index.knn_search(vectors[0], k=5, parameters=json.dumps(bf_search))
    assert len(hit_ids) == 5

    # 6. In-memory RaBitQ 3+5 split recipe
    rabitq_build = find_block(
        lambda b: b.get("index_param", {}).get("base_quantization_type") == "rabitq"
        and b.get("index_param", {}).get("precise_quantization_type") == "rabitq"
        and "base_supplement_io_type" not in b.get("index_param", {})
    )
    rabitq_search = find_block(
        lambda b: b.get("hgraph", {}).get("rabitq_one_bit_search") is True
    )
    rabitq_build["dim"] = dim
    rabitq_index = pyvsag.Index("hgraph", json.dumps(rabitq_build))
    assert rabitq_index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim) == []
    hit_ids, _ = rabitq_index.knn_search(vectors[0], k=5, parameters=json.dumps(rabitq_search))
    assert len(hit_ids) == 5


def test_get_skill_path_missing_raises(monkeypatch, tmp_path):
    fake_init = tmp_path / "isolated" / "site" / "pyvsag" / "__init__.py"
    fake_init.parent.mkdir(parents=True)
    fake_init.write_text("", encoding="utf-8")
    monkeypatch.setattr(pyvsag, "__file__", str(fake_init))
    with pytest.raises(FileNotFoundError, match="skills/vsag-usage/SKILL.md"):
        pyvsag.get_skill_path()


def test_pyvsag_skill_cli():
    skill_dir = pyvsag.get_skill_path()
    skill_text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")

    default_res = subprocess.run(
        [sys.executable, "-m", "pyvsag", "skill"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert default_res.returncode == 0, default_res.stderr
    assert Path(default_res.stdout.strip()) == skill_dir

    path_res = subprocess.run(
        [sys.executable, "-m", "pyvsag", "skill", "--path"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert path_res.returncode == 0, path_res.stderr
    assert Path(path_res.stdout.strip()) == skill_dir

    print_res = subprocess.run(
        [sys.executable, "-m", "pyvsag", "skill", "--print"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert print_res.returncode == 0, print_res.stderr
    assert print_res.stdout == skill_text

    help_res = subprocess.run(
        [sys.executable, "-m", "pyvsag", "skill", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert help_res.returncode == 0
    assert "usage: pyvsag skill" in help_res.stdout

    conflict_res = subprocess.run(
        [sys.executable, "-m", "pyvsag", "skill", "--path", "--print"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert conflict_res.returncode == 2
