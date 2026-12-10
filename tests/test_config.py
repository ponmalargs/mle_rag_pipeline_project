from pathlib import Path

import pytest

from src.config import load_config


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_loads_valid_config(tmp_path: Path):
    cfg = load_config(_write(tmp_path, """
paths: {knowledge_base: data/kb, artifacts: artifacts, calibration_set: c.json, final_set: q.json}
chunking: {max_chars: 400, min_chars: 100, sentence_overlap: 1}
"""))
    assert cfg.chunking.max_chars == 400
    assert cfg.paths.knowledge_base == Path("data/kb")


def test_typo_in_key_fails(tmp_path: Path):
    with pytest.raises(ValueError, match="max_char"):
        load_config(_write(tmp_path, """
paths: {knowledge_base: data/kb, artifacts: artifacts, calibration_set: c.json, final_set: q.json}
chunking: {max_char: 400, min_chars: 100, sentence_overlap: 1}
"""))


def test_missing_section_fails(tmp_path: Path):
    with pytest.raises(ValueError, match="chunking"):
        load_config(_write(tmp_path, "paths: {knowledge_base: d, artifacts: a}\n"))