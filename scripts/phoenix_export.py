#!/usr/bin/env python3
"""Export Phoenix datasets, experiment results, and trace summaries to local files.

Run this on the machine where Phoenix is running (default http://localhost:6006).
Nothing leaves your machine: output is plain JSON + a README under ./phoenix_export/.

Requires the Phoenix client, which a local Phoenix install already provides:
    pip install arize-phoenix-client

Defaults are set for the F1 RAG project; override with flags, e.g.
    python scripts/phoenix_export.py --datasets spotcheck-v1 --project f1-rag-retrieval
    python scripts/phoenix_export.py --datasets all          # every dataset
    python scripts/phoenix_export.py --full-traces           # include raw span attributes
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATASET = "spotcheck-v1"
DEFAULT_PROJECT = "f1-rag-retrieval"

# Credential-looking keys are redacted everywhere, including in --full-traces output. Redaction is by field name, not by
# value, so a key pasted into a question's text would pass through: the output folder is gitignored, so commit only files you
# have read.
SECRET_HINTS = ("api_key", "apikey", "secret", "authorization", "password", "credential", "access_token", "refresh_token", "bearer")

# Attribute keys copied into trace summaries when present (everything else is
# left out unless --full-traces is given).
SUMMARY_ATTR_KEYS = (
    "llm.model_name",
    "llm.token_count.prompt",
    "llm.token_count.completion",
    "llm.token_count.total",
    "openinference.span.kind",
)


def _get(obj, key, default=None):
    """Read key from a TypedDict/dict or an attribute from an object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _scrub(value):
    """Recursively redact credential-looking keys."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if any(h in str(k).lower() for h in SECRET_HINTS):
                out[k] = "[redacted]"
            else:
                out[k] = _scrub(v)
        return out
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _safe_name(name):
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in str(name))[:80]


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")
    print(f"  wrote {path}")


def export_dataset(client, name, out_dir):
    ds = client.datasets.get_dataset(dataset=name)
    examples = []
    for ex in getattr(ds, "examples", []):
        examples.append({
            "id": _get(ex, "id"),
            "input": _get(ex, "input"),
            "output": _get(ex, "output"),
            "metadata": _get(ex, "metadata"),
            "updated_at": _get(ex, "updated_at"),
        })
    info = {
        "id": getattr(ds, "id", None),
        "name": getattr(ds, "name", name),
        "description": getattr(ds, "description", None),
        "example_count": len(examples),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "examples": examples,
    }
    _write_json(out_dir / "datasets" / f"{_safe_name(name)}.json", _scrub(info))
    return info


def export_experiments(client, dataset_info, out_dir):
    ds_id = dataset_info["id"]
    ds_name = dataset_info["name"]
    question_by_example = {
        ex["id"]: (_get(ex, "input") or {}) for ex in dataset_info["examples"]
    }
    experiments = client.experiments.list(dataset_id=ds_id)
    print(f"  {len(experiments)} experiment(s) on dataset '{ds_name}'")
    for exp in experiments:
        exp_id = _get(exp, "id")
        ran = client.experiments.get_experiment(experiment_id=exp_id)

        # evaluation runs grouped by the task run they evaluate
        evals_by_run = {}
        for ev in _get(ran, "evaluation_runs", []) or []:
            run_id = _get(ev, "experiment_run_id")
            result = _get(ev, "result") or {}
            evals_by_run.setdefault(run_id, {})[_get(ev, "name") or "evaluation"] = {
                "label": _get(result, "label"),
                "score": _get(result, "score"),
                "explanation": _get(result, "explanation"),
                "error": _get(ev, "error"),
            }

        per_question = []
        for run in _get(ran, "task_runs", []) or []:
            ex_id = _get(run, "dataset_example_id")
            per_question.append({
                "example_id": ex_id,
                "input": question_by_example.get(ex_id),
                "output": _get(run, "output"),
                "error": _get(run, "error"),
                "repetition_number": _get(run, "repetition_number"),
                "trace_id": _get(run, "trace_id"),
                "start_time": _get(run, "start_time"),
                "end_time": _get(run, "end_time"),
                "evaluations": evals_by_run.get(_get(run, "id"), {}),
            })

        record = {
            "experiment_id": exp_id,
            "name": _get(exp, "name"),
            "description": _get(exp, "description"),
            "dataset_id": ds_id,
            "dataset_name": ds_name,
            "dataset_version_id": _get(ran, "dataset_version_id"),
            "project_name": _get(ran, "project_name") or _get(exp, "project_name"),
            "created_at": _get(exp, "created_at"),
            "run_counts": {
                "successful": _get(exp, "successful_run_count"),
                "failed": _get(exp, "failed_run_count"),
                "missing": _get(exp, "missing_run_count"),
            },
            "experiment_metadata": _get(ran, "experiment_metadata") or _get(exp, "metadata"),
            "results": per_question,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }
        # These experiments carry their name in the experiment metadata, not in the name field.
        real_name = _get(exp, "name") or (record["experiment_metadata"] or {}).get("name")
        record["name"] = record["name"] or real_name
        label = _safe_name(real_name or exp_id)
        _write_json(out_dir / "experiments" / _safe_name(ds_name) / f"{label}-{str(exp_id)[:8]}.json",
                    _scrub(record))


def export_trace_summaries(client, project, limit, full, out_dir):
    spans = client.spans.get_spans(project_identifier=project, limit=limit)
    summaries = []
    for sp in spans:
        attrs = _get(sp, "attributes") or {}
        entry = {
            "span_id": _get(sp, "id"),
            "parent_id": _get(sp, "parent_id"),
            "trace_id": _get(_get(sp, "context") or {}, "trace_id"),
            "name": _get(sp, "name"),
            "span_kind": _get(sp, "span_kind"),
            "status_code": _get(sp, "status_code"),
            "status_message": _get(sp, "status_message"),
            "start_time": _get(sp, "start_time"),
            "end_time": _get(sp, "end_time"),
        }
        if full:
            entry["attributes"] = attrs
            entry["events"] = _get(sp, "events")
        else:
            entry["metrics"] = {k: attrs[k] for k in SUMMARY_ATTR_KEYS if k in attrs}
        summaries.append(entry)
    _write_json(out_dir / "traces" / f"{_safe_name(project)}-span-summaries.json",
                _scrub({"project": project, "span_count": len(summaries),
                        "full_attributes": full,
                        "exported_at": datetime.now(timezone.utc).isoformat(),
                        "spans": summaries}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("PHOENIX_ENDPOINT", "http://localhost:6006"),
                    help="Phoenix base URL (default: $PHOENIX_ENDPOINT or http://localhost:6006)")
    ap.add_argument("--out", default="phoenix_export", help="output directory (default: ./phoenix_export)")
    ap.add_argument("--datasets", default=DEFAULT_DATASET,
                    help=f"comma-separated dataset names, or 'all' (default: {DEFAULT_DATASET})")
    ap.add_argument("--project", default=DEFAULT_PROJECT,
                    help=f"tracing project for span summaries (default: {DEFAULT_PROJECT})")
    ap.add_argument("--spans-limit", type=int, default=1000, help="max spans to export (default: 1000)")
    ap.add_argument("--full-traces", action="store_true",
                    help="include full span attributes/events instead of summaries")
    ap.add_argument("--skip-traces", action="store_true", help="only export datasets and experiments")
    args = ap.parse_args()

    try:
        from phoenix.client import Client
    except ImportError:
        sys.exit("Missing dependency: pip install arize-phoenix-client")

    client = Client(base_url=args.base_url)
    out_dir = Path(args.out)

    try:
        available = client.datasets.list()
    except Exception as e:
        sys.exit(f"Could not reach Phoenix at {args.base_url} - is it running? ({type(e).__name__}: {e})")

    known = {_get(d, "name") for d in available}
    if args.datasets.strip().lower() == "all":
        names = sorted(known)
    else:
        names = [n.strip() for n in args.datasets.split(",") if n.strip()]
        missing = [n for n in names if n not in known]
        if missing:
            sys.exit(f"Dataset(s) not found: {missing}. Available: {sorted(known)}")

    print(f"Exporting from {args.base_url} into {out_dir.resolve()}/")
    for name in names:
        print(f"dataset: {name}")
        info = export_dataset(client, name, out_dir)
        export_experiments(client, info, out_dir)

    other = sorted(known - set(names))
    if other:
        print(f"note: {len(other)} other dataset(s) not exported: {', '.join(other)}")
        print("rerun with --datasets all to include them and their experiments")

    if not args.skip_traces:
        print(f"trace summaries: project '{args.project}'")
        try:
            export_trace_summaries(client, args.project, args.spans_limit, args.full_traces, out_dir)
        except Exception as e:
            print(f"  (skipped: {type(e).__name__}: {e})")

    readme = out_dir / "README.md"
    readme.write_text(
        "# Phoenix export\n\n"
        f"Exported {datetime.now(timezone.utc).isoformat()} from {args.base_url}.\n\n"
        "- `datasets/` - one JSON per dataset: metadata plus every example's input/output/metadata.\n"
        "- `experiments/<dataset>/` - one JSON per experiment: run counts plus per-question\n"
        "  results (input, output, error, trace_id) with each check's label/score/explanation.\n"
        "- `traces/` - span summaries (name, kind, timing, status, token counts) for the\n"
        "  tracing project. Rerun with `--full-traces` to include raw attributes.\n\n"
        "Regenerate: `python scripts/phoenix_export.py --datasets all` or see `python scripts/phoenix_export.py --help`.\n"
    )
    print(f"  wrote {readme}\nDone.")


if __name__ == "__main__":
    main()
