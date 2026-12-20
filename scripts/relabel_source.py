#!/usr/bin/env python3
"""Relabel stored chunks whose `source` is the stale "fastf1" as "openf1", without re-embedding anything.

The driver and telemetry chunk builders used to hard-code source="fastf1"; the data has come from OpenF1 since the rebuild, and
the prompt shows each chunk's source on its header line. New ingests now carry the loader's real source (events_and_chunking/
pipeline.py); this fixes the chunks already in the store. Only the metadata field changes: ids, text and vectors are untouched.

    python scripts/relabel_source.py             # report only
    python scripts/relabel_source.py --apply     # write the change
    python scripts/relabel_source.py --apply --path /some/copy/of/chroma_store
"""
import argparse
import os
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
OLD, NEW = "fastf1", "openf1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--path", default=os.environ.get("CHROMA_PATH") or str(ROOT / "RAG_data_layers" / "chroma_store"))
    args = ap.parse_args()
    client = chromadb.PersistentClient(path=args.path)
    for info in client.list_collections():
        col = client.get_collection(info.name)
        ids = col.get(where={"source": OLD}, include=[])["ids"]
        print(f"{info.name}: {len(ids)} chunks labelled {OLD!r}")
        if args.apply:
            for i in range(0, len(ids), 200):
                col.update(ids=ids[i:i + 200], metadatas=[{"source": NEW}] * len(ids[i:i + 200]))
    if not args.apply:
        print("(report only: pass --apply to write)")


if __name__ == "__main__":
    main()
