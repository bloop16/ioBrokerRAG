"""Rebuild after a failed test: an interrupted staging build is resumed, a finished one that was rejected is not (#25)."""
import json
import sqlite3
import sys

import numpy as np
import pytest

from iobroker_rag import build, store


class Embedder:
    """Counts the embedded texts; stops like a killed build when `crash` is set."""
    dim, calls, crash = 4, 0, False

    def encode(self, texts):
        if Embedder.crash:
            raise KeyboardInterrupt
        Embedder.calls += len(texts)
        return np.asarray([[float(len(t)), 1.0, 0.0, 0.0] for t in texts], dtype=np.float32)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """run(texts, *flags): one build without switch, as rebuild.sh starts it, with `texts` as the upstream content.
    Returns the number of newly embedded chunks."""
    from iobroker_rag import models
    monkeypatch.setattr(models, "Embedder", Embedder)
    monkeypatch.setattr(models, "EMBED_MODEL", "fake")
    monkeypatch.setattr(build, "BATCH", 2)
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.sources, "load_config", lambda path: {"repos": []})
    monkeypatch.setattr(Embedder, "calls", 0)
    monkeypatch.setattr(Embedder, "crash", False)
    monkeypatch.delenv("IOB_RAG_OLLAMA", raising=False)

    def start(texts, *flags):
        def write_chunks(config, repos_dir, staging, *_):
            con = store.create(staging / "chunks.db")
            con.executemany("INSERT INTO chunks(id, repo, path, commit_sha, heading, text) VALUES (?,'r','p','c','',?)",
                            enumerate(texts, 1))
            con.commit()
            con.close()
            return len(texts)

        monkeypatch.setattr(build, "write_chunks", write_chunks)
        monkeypatch.setattr(sys, "argv", ["build", "--no-switch", *flags])
        before = Embedder.calls
        build.main()
        return Embedder.calls - before

    return start


def texts_of(index):
    con = sqlite3.connect(index / "chunks.db")
    try:
        return [t for t, in con.execute("SELECT text FROM chunks ORDER BY id")]
    finally:
        con.close()


def test_rejected_staging_is_built_again_and_its_vectors_are_reused(run, tmp_path):
    index = tmp_path / "index"
    assert run(["a", "bb"]) == 2
    build.switch(index, index / "staging")
    assert run(["a", "bb", "ccc"]) == 1                          # tested, rejected: rebuild.sh stops before the switch
    assert run(["a", "ccc", "dddd"], "--resume") == 1            # only the new text; "ccc" comes from the rejected index
    assert texts_of(index / "staging") == ["a", "ccc", "dddd"]
    vectors = np.fromfile(index / "staging" / "vectors.f32", dtype=np.float32).reshape(3, 4)
    assert vectors[:, 0].tolist() == [1.0, 3.0, 4.0]
    assert run(["a", "ccc", "dddd"], "--resume") == 0            # rejected twice: still nothing embedded again
    build.switch(index, index / "staging")
    assert texts_of(index / "live") == ["a", "ccc", "dddd"]
    assert sorted(p.name for p in index.iterdir()) == ["live", "previous"]


def test_interrupted_staging_is_resumed(run, tmp_path, monkeypatch):
    staging = tmp_path / "index" / "staging"
    encode = Embedder.encode

    def crash_later(self, texts):
        result = encode(self, texts)
        Embedder.crash = True
        return result

    monkeypatch.setattr(Embedder, "encode", crash_later)
    with pytest.raises(KeyboardInterrupt):
        run(["a", "bb", "ccc"])
    assert not build.is_finished(staging) and Embedder.calls == 2
    monkeypatch.setattr(Embedder, "crash", False)
    monkeypatch.setattr(Embedder, "encode", encode)
    assert run(["changed upstream"], "--resume") == 1            # the rest of the old build, without a new sync
    assert texts_of(staging) == ["a", "bb", "ccc"] and build.is_finished(staging)


def test_rejected_vectors_survive_an_interrupted_rebuild(run, tmp_path):
    assert run(["a", "bb"]) == 2
    Embedder.crash = True
    with pytest.raises(KeyboardInterrupt):
        run(["new", "a", "bb"], "--resume")
    Embedder.crash = False
    assert run(["ignored"], "--resume") == 1                     # resumed: "a" and "bb" still from the rejected index
    assert texts_of(tmp_path / "index" / "staging") == ["new", "a", "bb"]


def test_full_embeds_everything_after_a_rejected_build(run):
    assert run(["a", "bb"]) == 2
    assert run(["a", "bb"], "--resume", "--full") == 2


def test_is_finished_without_a_usable_database(tmp_path):
    assert not build.is_finished(tmp_path / "missing")
    (tmp_path / "chunks.db").write_text("no database, but long enough to be read as one" * 20)
    assert not build.is_finished(tmp_path)
    (tmp_path / "chunks.db").unlink()
    store.create(tmp_path / "chunks.db").close()
    assert not build.is_finished(tmp_path)
    con = sqlite3.connect(tmp_path / "chunks.db")
    con.execute("INSERT INTO meta VALUES ('built_at', ?)", (json.dumps("2026-12-27T00:00:00+0100"),))
    con.commit()
    con.close()
    assert build.is_finished(tmp_path)
