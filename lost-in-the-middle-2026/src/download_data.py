"""Download and cache the official SQuAD 2.0 dev split.

The file is downloaded once from the canonical Stanford URL and cached under
data/. Subsequent runs (including automated reproduction) reuse the cache.
"""

from __future__ import annotations

import json
import os
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"


def resolve_path(path: str) -> str:
    """Resolve a possibly relative path against the repository root."""
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def load_squad_v2_dev(cache_dir: str, url: str = DEFAULT_URL, verbose: bool = True) -> str:
    """Return the local path to dev-v2.json, downloading it if not cached."""
    cache_dir_abs = resolve_path(cache_dir)
    os.makedirs(cache_dir_abs, exist_ok=True)
    path = os.path.join(cache_dir_abs, "dev-v2.json")
    if not os.path.exists(path):
        if verbose:
            print(f"Downloading SQuAD v2 dev split from {url} ...")
        tmp = path + ".tmp"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
        if verbose:
            print(f"Saved to {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not raw.get("data"):
        raise ValueError(f"Cached file {path} does not look like SQuAD v2 dev.")
    return path


def main() -> None:
    import yaml

    with open(os.path.join(ROOT, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    path = load_squad_v2_dev(cfg["data"]["cache_dir"], cfg["data"]["squad_v2_dev_url"])
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    n_articles = len(raw["data"])
    n_paragraphs = sum(len(a["paragraphs"]) for a in raw["data"])
    n_answerable = sum(
        1
        for a in raw["data"]
        for p in a["paragraphs"]
        for qa in p["qas"]
        if not qa.get("is_impossible") and qa.get("answers")
    )
    print(f"dev-v2.json: {n_articles} articles, {n_paragraphs} paragraphs, {n_answerable} answerable questions")


if __name__ == "__main__":
    main()
