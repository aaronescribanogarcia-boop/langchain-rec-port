"""Tiny smoke tests that verify the modules import and graphs build without
needing an API key. They do not call the model.
"""

import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent


def test_data_file_exists():
    assert (ROOT / "data" / "rec_brand_sample.md").exists()


def test_basic_chain_imports():
    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-fake-for-import-only")
    from src import basic_chain  # noqa: F401


def test_rag_module_imports():
    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-fake-for-import-only")
    from src import rag_brand_assistant  # noqa: F401


def test_multi_agent_graph_compiles():
    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-fake-for-import-only")
    from src.multi_agent_director import build_graph

    app = build_graph()
    assert app is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
