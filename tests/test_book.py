"""Run the book's marked Python examples in chapter order, one namespace per file."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "docs-book"
CHAPTERS = [BOOK / "index.qmd", *sorted(BOOK.glob("[0-9]*.qmd"))]


@pytest.mark.parametrize("path", CHAPTERS, ids=lambda p: p.stem)
def test_chapter_examples(path: Path):
    examples = re.findall(
        r"^```\{\.python \.book-example\}\n(.*?)^```$",
        path.read_text(),
        re.MULTILINE | re.DOTALL,
    )
    assert examples, f"No runnable examples in {path.name}"
    namespace = {}
    for index, source in enumerate(examples, 1):
        exec(compile(source, f"{path.name}#{index}", "exec"), namespace)


def test_quick_start():
    source = (ROOT / "README.md").read_text().split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(source, "README.md", "exec"), {})


@pytest.mark.parametrize("anchor", ["alg-forward", "alg-backward"])
def test_bilingual_pseudocode(anchor):
    chapter = (BOOK / "05-lazy.qmd").read_text()
    marker = "::: {#" + anchor + "}"
    assert chapter.count(marker) == 1
    block = chapter.split(marker)[1].split("\n:::\n:::", 1)[0]
    arrays = re.findall(
        r"::: \{\.lang-(zh|en)\}\n\$\$\n\\begin\{array\}\{rll\}\n(.*?)\n\\end\{array\}\n\$\$",
        block,
        re.DOTALL,
    )
    assert [lang for lang, _ in arrays] == ["zh", "en"]
    statements = []
    for _, body in arrays:
        assert r"\textcolor{#8a8f98}{//\;" in body
        lines = []
        for number, row in enumerate(body.split("\\\\\n"), 1):
            label, statement, _ = row.split("&")
            assert label.strip() == str(number)
            lines.append(statement.strip())
        statements.append(lines)
    assert statements[0] == statements[1]
