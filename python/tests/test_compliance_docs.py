"""The licence and the regulatory documents are generated, not written.

A document about the licence of a corpus that is edited by hand is a
document that goes out of date.  Both documents are generated from the
registries, and this test says so: it runs the generator into a
temporary folder and compares the result with the files in the
repository.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

SPEC = importlib.util.spec_from_file_location(
    "generate_compliance_docs",
    REPO_ROOT / "scripts" / "generate_compliance_docs.py",
)
generator = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(generator)


@pytest.mark.parametrize(
    "path,builder",
    [
        (generator.LICENSING, generator._licensing),
        (generator.REGULATORY, generator._regulatory),
    ],
)
def test_the_document_in_the_repository_is_the_one_the_script_writes(path, builder):
    expected = builder()
    actual = path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"{path.name} is out of date. Run "
        f"`python scripts/generate_compliance_docs.py`."
    )


def test_the_licence_document_names_every_corpus():
    text = generator.LICENSING.read_text(encoding="utf-8")
    from compliance import licences

    for item in licences.datasets():
        assert item.name in text, f"{item.name} is not in the licence audit"


def test_the_regulatory_document_names_every_feature():
    text = generator.REGULATORY.read_text(encoding="utf-8")
    from compliance import regulatory

    for item in regulatory.records():
        assert item.feature in text, f"{item.feature} is not in the regulatory map"


def test_neither_document_makes_a_claim_of_clearance():
    """The documents may not say that anything is cleared or proven.

    A phrase is allowed when the sentence that holds it is a denial:
    the documents may say that the marketing text does **not** claim FDA
    approval, and they may not say that it does.
    """
    denials = ("not ", "no ", "never", "neither", "without", "may not")
    for path in (generator.LICENSING, generator.REGULATORY):
        text = path.read_text(encoding="utf-8").lower()
        for phrase in ("fda-grade", "fda approved", "clinically proven", "is cleared"):
            for sentence in _sentences(text):
                if phrase in sentence:
                    assert any(word in sentence for word in denials), (
                        f"{path.name} makes the claim {phrase!r}: {sentence!r}"
                    )


def _sentences(text: str):
    """The sentences of a text, split on the stops."""
    for chunk in text.replace("\n", " ").replace("|", ". ").split("."):
        chunk = chunk.strip()
        if chunk:
            yield chunk.lower()


def test_the_regulatory_document_says_it_is_not_legal_advice():
    text = generator.REGULATORY.read_text(encoding="utf-8")
    assert "not legal advice" in text
