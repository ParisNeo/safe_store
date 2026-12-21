import pytest
import numpy as np
from safe_store.indexing.chunking import generate_chunks


SAMPLE_MARKDOWN = """# Architecture Overview

SafeStore is an ultra-fast local knowledge engine combining vectors and graphs.

## Storage Subsystem

The storage subsystem manages SQLite connections in WAL mode with robust file locks.

```python
import safe_store
store = safe_store.SafeStore("database.db")
```

### Table Layouts

| Table Name | Purpose |
| :--- | :--- |
| chunks | Stores chunk text and provenance |
| vectors | Stores raw binary embeddings |

## Search Subsystem

Combines BM25 and dense similarity with Reciprocal Rank Fusion.
"""


def test_fixed_size_character_chunking():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    chunks = generate_chunks(text, strategy="character", chunk_size=10, chunk_overlap=2)
    assert len(chunks) == 3
    assert chunks[0][0] == "ABCDEFGHIJ"
    assert chunks[1][0] == "IJKLMNOPQR"


def test_recursive_chunking_hierarchy():
    text = "Paragraph one with some text.\n\nParagraph two with different concepts.\n\nParagraph three."
    chunks = generate_chunks(text, strategy="recursive", chunk_size=40, chunk_overlap=5)
    assert len(chunks) >= 2
    for v_text, s_text in chunks:
        assert len(v_text) <= 50


def test_structure_aware_markdown_chunking():
    chunks = generate_chunks(SAMPLE_MARKDOWN, strategy="structure", chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= 3

    # Check breadcrumb presence
    has_breadcrumb = any("Architecture Overview" in c[0] for c in chunks)
    has_sub_breadcrumb = any("Storage Subsystem" in c[0] for c in chunks)
    assert has_breadcrumb
    assert has_sub_breadcrumb


class _WordTokenizer:
    """Deterministic word-count tokenizer (1 word == 1 token) for packing tests."""
    def encode(self, text):
        return text.split()


def _make_heading_heavy_markdown(num_sections: int = 50) -> str:
    """Builds a Markdown doc with `num_sections` small `##` sections (~14 words each)."""
    return "\n\n".join(
        f"## Section {i}\nThis section number {i} contains a short body text here."
        for i in range(num_sections)
    )


def test_structure_aware_packs_small_sections_up_to_chunk_size():
    """Regression: small heading sections must be MERGED up toward chunk_size,
    not emitted one-per-section (which produced hundreds of tiny fragments on
    heading-heavy transcripts/manuals)."""
    import math

    chunk_size = 200
    md = _make_heading_heavy_markdown(50)
    tok = _WordTokenizer()
    chunks = generate_chunks(
        md, strategy="structure", chunk_size=chunk_size, chunk_overlap=20, tokenizer=tok
    )

    lengths = sorted(len(v.split()) for v, _ in chunks)
    total_tokens = len(md.split())

    # 1. Sections must pack near chunk_size: median >= 60% of chunk_size.
    median = lengths[len(lengths) // 2]
    assert median >= 0.60 * chunk_size, (
        f"Median chunk too small ({median} tokens) — small sections were not merged"
    )

    # 2. Chunk count must be close to the theoretical minimum.
    assert len(chunks) <= math.ceil(total_tokens / chunk_size) + 2, (
        f"Too many chunks ({len(chunks)}) for {total_tokens} tokens @ {chunk_size}"
    )

    # 3. Breadcrumbs preserved on every chunk.
    assert all(v.startswith("[Section") for v, _ in chunks)
    assert all(s.startswith("[Section") for _, s in chunks)

    # 4. No chunk should grossly exceed the configured size.
    assert max(lengths) <= chunk_size + 10


def test_structure_aware_oversized_section_is_recursively_split():
    """A single huge section must still be recursively split (and every sub-chunk
    keeps the breadcrumb), even after the small-section merge pass was added."""
    chunk_size = 200
    tok = _WordTokenizer()
    huge_section = "## Big\n" + " ".join(f"word{i}" for i in range(1500))
    chunks = generate_chunks(
        huge_section, strategy="structure", chunk_size=chunk_size, chunk_overlap=10, tokenizer=tok
    )
    assert len(chunks) > 1, "Oversized section should be recursively split"
    assert max(len(v.split()) for v, _ in chunks) <= chunk_size + 10
    assert all(v.startswith("[Big]") for v, _ in chunks)


def test_semantic_chunking_with_similarity_valleys():
    text = (
        "The quick brown fox jumps over the lazy dog. "
        "Canines and foxes belong to the Canidae animal family. "
        "Quantum computing relies on superposition and entanglement. "
        "Qubits allow exponential parallel state representations."
    )

    # Mock vectorizer simulating semantic shift
    def mock_embed(sentences):
        vecs = []
        for s in sentences:
            if "fox" in s or "Canidae" in s:
                vecs.append(np.array([1.0, 0.0]))
            else:
                vecs.append(np.array([0.0, 1.0]))
        return np.array(vecs)

    chunks = generate_chunks(
        text,
        strategy="semantic",
        chunk_size=200,
        vectorizer_fn=mock_embed,
        similarity_threshold=0.5
    )
    assert len(chunks) == 2
    assert "fox" in chunks[0][0]
    assert "Quantum" in chunks[1][0]


def test_contextual_retrieval_chunking():
    text = "Revenue grew by 15% in Q3 due to cloud migrations."
    doc = "Acme Corp Financial Report 2026. Detailed quarterly earnings."

    def mock_enricher(full_doc, chunk):
        return f"Document: {full_doc[:25]}..."

    chunks = generate_chunks(
        text,
        strategy="contextual",
        chunk_size=150,
        chunk_overlap=0,
        context_enricher=mock_enricher,
        full_document_text=doc
    )
    assert len(chunks) == 1
    assert "--- Context ---" in chunks[0][0]
    assert "Acme Corp" in chunks[0][0]


def test_late_chunking_boundaries():
    text = "Sentence one. Sentence two. Sentence three. Sentence four."
    chunks = generate_chunks(text, strategy="late", chunk_size=30, chunk_overlap=5)
    assert len(chunks) >= 2


def test_context_expansion_before_and_after():
    text = "CHUNK_A. CHUNK_B. CHUNK_C."
    chunks = generate_chunks(text, strategy="character", chunk_size=8, chunk_overlap=0, expand_before=5, expand_after=5)
    assert len(chunks) >= 2
    # Storage text should have more context than vector text
    assert len(chunks[1][1]) >= len(chunks[1][0])