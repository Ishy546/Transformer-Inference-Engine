"""Download the training corpora into data/.

- data/shakespeare.txt : Tiny Shakespeare (pretraining corpus)
- data/alice.txt       : Alice's Adventures in Wonderland, Project Gutenberg (fine-tuning corpus)
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCES = {
    "shakespeare.txt": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "alice.txt": [  # gutenberg.org rate-limits scripts; fall back to mirrors
        "https://www.gutenberg.org/cache/epub/11/pg11.txt",
        "https://gutenberg.pglaf.org/1/11/11-0.txt",
        "https://raw.githubusercontent.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/master/11.txt",
    ],
}


def strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1 and end != -1:
        text = text[text.index("\n", start) + 1 : end]
    return text.replace("\r\n", "\n").strip() + "\n"


def fetch(urls: str | list[str]) -> str:
    errors = []
    for url in [urls] if isinstance(urls, str) else urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "transformer-inference-engine"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8-sig")
        except OSError as e:
            errors.append(f"{url}: {e}")
    raise RuntimeError("all downloads failed:\n" + "\n".join(errors))


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name, urls in SOURCES.items():
        path = DATA / name
        if path.exists():
            print(f"{path} already exists")
            continue
        text = strip_gutenberg(fetch(urls))
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} ({len(text):,} chars)")


if __name__ == "__main__":
    main()
