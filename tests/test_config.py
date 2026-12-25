"""Unit tests for strict YAML config parsing (`v2:`, `v3:`, and `extra="forbid"`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pathology_ie.config import load_config
from pathology_ie.v3 import V3Options

ROOT = Path(__file__).resolve().parents[1]


def test_load_all_repo_configs_parse_v2_and_v3_blocks() -> None:
    c1 = load_config(ROOT / "configs" / "config.yaml")
    c8k = load_config(ROOT / "configs" / "config_8k.yaml")
    c2 = load_config(ROOT / "configs" / "config_v2.yaml")
    c3 = load_config(ROOT / "configs" / "config_v3.yaml")

    assert c1.ollama.inference.num_ctx == 4096
    assert c8k.ollama.inference.num_ctx == 8192
    assert c2.v2.snap_threshold == 94.0
    assert len(c2.v2.boilerplate_patterns) >= 5
    assert c3.v3.adaptive_num_ctx_tiers == [4096, 8192]
    assert c3.v3.num_predict_extraction == 768
    assert c3.v3.num_predict_repair_single == 224
    assert c3.v3.num_predict_repair_batch == 384
    assert c3.v3.max_batch_repair_fields == 3
    assert c3.v3.single_pass_missed_finding is True

    opts = V3Options.from_config(c3)
    assert opts.adaptive_num_ctx_tiers == (4096, 8192)
    assert opts.num_predict_extraction == 768
    assert opts.boilerplate_patterns == tuple(c3.v3.boilerplate_patterns)


def test_unknown_yaml_key_rejected_loudly(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs" / "config_v3.yaml").read_text(encoding="utf-8"))
    raw["v3"]["typo_option"] = 123
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(bad_cfg)
