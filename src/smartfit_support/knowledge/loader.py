"""Loads the knowledge base that grounds the general support agent."""

from functools import lru_cache
from importlib.resources import files


@lru_cache
def load_faq() -> str:
    return files("smartfit_support.knowledge").joinpath("faq.md").read_text(encoding="utf-8")
