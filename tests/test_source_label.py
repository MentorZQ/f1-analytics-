"""The prompt shows each chunk's source on its header line; it must name the provider the data really came from."""
import os
import sys
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from events_and_chunking.chunk_types import Chunk
from events_and_chunking.pipeline import apply_data_source


def _chunk(source):
    return Chunk(chunk_id="x", chunk_type="driver_lap_summary", text="t", source=source)


def test_loader_source_replaces_the_hard_coded_label():
    chunks = [_chunk("fastf1"), _chunk("openf1"), _chunk("tumftm")]
    apply_data_source(chunks, {"source": "openf1"})
    assert [c.source for c in chunks] == ["openf1", "openf1", "tumftm"]


def test_no_reported_source_changes_nothing():
    chunks = [_chunk("fastf1")]
    apply_data_source(chunks, {"year": 2026})
    apply_data_source(chunks, None)
    assert chunks[0].source == "fastf1"


def test_openf1_loader_reports_its_source():
    assert '"source": "openf1"' in (ROOT / "RAG_data_layers/F1 Project Thoughts/load_qualifying_openf1.py").read_text()


def test_no_stored_chunk_credits_fastf1():
    """Run scripts/relabel_source.py --apply if this fails: the store was built before the label was fixed."""
    client = chromadb.PersistentClient(path=os.environ.get("CHROMA_PATH") or str(ROOT / "RAG_data_layers/chroma_store"))
    stale = {c.name: len(client.get_collection(c.name).get(where={"source": "fastf1"}, include=[])["ids"])
             for c in client.list_collections()}
    assert not any(stale.values()), stale


def test_on_demand_pair_sections_do_not_credit_fastf1():
    import query
    chunks = query.pair_chunks("barcelona", "RUS", "HAM")
    assert chunks, "expected pair sections from the Barcelona snapshot"
    assert {c["metadata"]["source"] for c in chunks} == {"openf1"}
