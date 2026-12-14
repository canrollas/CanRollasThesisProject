#!/usr/bin/env python3
"""Generate structured visual-concept descriptions for every wound image
using MedGemma (served locally via Ollama) -- a qualitative complement to
this project's Grad-CAM/occlusion work: what does a medically-tuned
vision-language model report *seeing*, independent of this project's own
CNN, for the same held-out images?

Runs fully locally against a local Ollama server (no Colab, no cloud
upload of the dataset). Default model is medgemma:4b (a few GB,
practical on a laptop); medgemma:27b is also usable via --model if the
machine can afford its ~17GB quantized footprint, but is not the
default, since that model's own RAM footprint caused a real problem in
this project's local deep-learning runs earlier in this session.

The prompt deliberately never asks for a pressure-injury *stage* -- only
for descriptive tissue/wound-bed findings (the same kind of clinical
vocabulary pressure-injury staging criteria are actually built from).
Asking the model to output a stage number would make any later
correlation with the classifier's stage decisions circular rather than
informative.

Images, labels and fold membership come from task_3's own
src.dataset.list_samples / src.splits.build_folds (same historical split
and CLASS_ORDER used everywhere else in this repo) -- not a separate zip
or ad hoc file list. Resumable: already-generated images are skipped on
rerun. Results are a single JSONL (one row per image) plus a provenance
JSON recording the exact model, prompt and dataset identity used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(REPO_ROOT / "task_3"))

from src.dataset import CLASS_ORDER, list_samples  # noqa: E402
from src.splits import build_folds  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "datasets/wound-stage-classification"
PROTOCOL_PATH = REPO_ROOT / "task_3/configs/mit_b1_corn_baseline_protocol.json"
DEFAULT_RESULTS_DIR = EXP_DIR / "results"

DEFAULT_MODEL = "medgemma:4b"
MAX_RETRIES = 1
# Backstop for runaway output without commas. Keep Ollama's default sampling.
NUM_PREDICT = 256
MAX_CONCEPT_COUNT = 30

PROMPT = """Inspect the attached photograph and extract short visual concepts
describing the main skin region and any visible surface abnormality.

Base every concept on visible evidence in this photograph. Do not assume
that the skin is broken or that an open wound is present.

Describe concrete visual attributes: color, texture, shape, boundaries,
spatial distribution, surface continuity, and visible structural details.
These are optional dimensions, not a checklist to complete.

Rules:
- Each concept must state an actual observed attribute, not merely name
  a category or anatomical region.
- Describe visible appearance before interpreting it.
- Use a clinical tissue term only when its appearance is clearly
  distinguishable. Otherwise describe its visible color and texture.
- Mention a wound bed, wound edge, or cavity only when a skin opening
  is clearly visible.
- Do not infer hidden structures, physical properties requiring touch,
  patient history, diagnosis, cause, or pressure-injury stage.
- Omit uncertain findings instead of adding "possible" or "suspected".
- Do not turn poor visibility into a claim that a finding is absent.
- Each concept must add distinct information. Do not repeat the same
  finding using synonyms or split it into artificial fragments.
- Ignore background objects, labels, and photographic artifacts.

Return up to 30 concepts. Aim for 25-30 ONLY when that many distinct
observations are supported by the image. There is no minimum count.
Never invent or repeat findings to reach a target.

Use short English phrases.
Return ONLY a comma-separated list of concepts on a single line. Do not
use numbering, bullet points, JSON, quotation marks, brackets, or any
other text.
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, default=None, help="debug: stop after N new images")
    parser.add_argument("--timeout", type=int, default=180, help="socket timeout and generation time budget checked on each chunk, seconds")
    parser.add_argument("--sample-per-stage", type=int, default=None,
                        help="only the first N images per stage (deterministic), instead of all 1091 -- "
                             "for a small, fast cross-model quality comparison (e.g. with medgemma:27b)")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="defaults to <repo>/datasets/wound-stage-classification; override on Colab")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="defaults to this experiment's own results/ dir; point at a Drive-backed "
                             "path on Colab so a disconnected session loses no progress")
    return parser.parse_args()


def model_tag(model):
    return model.replace(":", "_").replace("/", "_")


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_done(path):
    done = set()
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    done.add(json.loads(line)["path"])
    return done


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_concepts(client, model, image_path, timeout):
    """Stop at the delimiter after the last requested phrase, even without EOS."""
    start = time.monotonic()
    stream = client.generate(model=model, prompt=PROMPT, images=[str(image_path)],
                             stream=True, options={"num_predict": NUM_PREDICT})
    raw = ""
    with closing(stream):
        for chunk in stream:
            if time.monotonic() - start > timeout:
                raise TimeoutError(f"generation exceeded {timeout}s")
            raw += chunk.response
            if "," in chunk.response:
                complete = raw.split(",")[:-1]
                if sum(bool(c.strip()) for c in complete) >= MAX_CONCEPT_COUNT:
                    return validate_concepts(",".join(complete)), "concept_limit"
            if chunk.done:
                if chunk.done_reason == "length":
                    # A token cap can cut the last phrase mid-word.
                    raw = raw.rpartition(",")[0]
                return validate_concepts(raw), chunk.done_reason or "stop"
    raise ValueError("Ollama stream ended before completion")


def validate_concepts(raw_text):
    """Keep up to 30 nonempty phrases, then remove exact repeats ignoring case and spacing."""
    concepts = [c.strip() for c in raw_text.strip().split(",") if c.strip()]
    if len(concepts) < 1:
        raise ValueError("no concepts parsed from model output")
    concepts = concepts[:MAX_CONCEPT_COUNT]
    seen, unique = set(), []
    for concept in concepts:
        key = " ".join(concept.strip().lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(concept.strip())
    return {"concepts": unique, "n_raw": len(concepts), "n_unique": len(unique)}


def fold_lookup(protocol, data_root):
    folds = build_folds(data_root, protocol["num_folds"], protocol["val_fraction"], protocol["split_seed"])
    lookup = {}
    for fold_idx, fold in enumerate(folds):
        for split_name, samples in fold.items():
            for relative, _label in samples:
                lookup[relative] = {"fold": fold_idx, "split": split_name}
    return lookup


def select_samples(samples, per_stage):
    if per_stage is None:
        return samples
    counts, selected = {}, []
    for relative, label in samples:
        if counts.get(label, 0) < per_stage:
            selected.append((relative, label))
            counts[label] = counts.get(label, 0) + 1
    return selected


def main():
    args = parse_args()
    import ollama

    data_root = args.data_root or DEFAULT_DATA_ROOT
    results_dir = args.results_dir or DEFAULT_RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = model_tag(args.model)
    results_path = results_dir / f"concepts__{tag}.jsonl"
    failures_path = results_dir / f"failures__{tag}.jsonl"
    provenance_path = results_dir / f"run_provenance__{tag}.json"

    client = ollama.Client(host=args.host, timeout=args.timeout)
    model_info = client.show(args.model)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    samples = list_samples(data_root)
    if len(samples) != protocol["n_images"]:
        raise ValueError(f"Expected {protocol['n_images']} images, found {len(samples)}")
    folds_by_path = fold_lookup(protocol, data_root)
    samples = select_samples(samples, args.sample_per_stage)

    done = load_done(results_path)
    provenance_path.write_text(json.dumps({
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model, "model_digest": getattr(model_info, "digest", None),
        "prompt_sha256": sha256_text(PROMPT), "n_images_in_scope": len(samples),
        "num_predict": NUM_PREDICT, "max_concepts": MAX_CONCEPT_COUNT,
        "sample_per_stage": args.sample_per_stage,
        "n_already_done": len(done), "dataset_protocol": str(PROTOCOL_PATH.relative_to(REPO_ROOT)),
        "note": "This generation never asks the model for a pressure-injury stage number -- "
                "only descriptive tissue/wound-bed findings -- to keep any later comparison "
                "with this project's own stage classifier non-circular.",
    }, indent=2), encoding="utf-8")

    pending = [(relative, label) for relative, label in samples if relative not in done]
    if args.limit:
        pending = pending[:args.limit]
    print(f"model={args.model} -> {results_path.name} | in_scope={len(samples)} "
         f"already_done={len(done)} pending_this_run={len(pending)}", flush=True)

    for index, (relative, label) in enumerate(pending):
        image_path = data_root / relative
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                t0 = time.monotonic()
                payload, reason = generate_concepts(client, args.model, image_path, args.timeout)
                elapsed = time.monotonic() - t0
                append_jsonl(results_path, {
                    "path": relative, "true_label": label, "true_stage": CLASS_ORDER[label],
                    **folds_by_path.get(relative, {"fold": None, "split": None}),
                    "concepts": payload, "stop_reason": reason, "model": args.model, "elapsed_s": round(elapsed, 2),
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                })
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - one bad/slow image must not stop the whole run
                last_error = exc
                # No backoff, MAX_RETRIES=1: a failure here is logged to failures.jsonl
                # and moved past rather than retried in-line.
        if last_error is not None:
            append_jsonl(failures_path, {"path": relative, "error": f"{type(last_error).__name__}: {last_error}",
                                        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            print(f"  [{index + 1}/{len(pending)}] FAILED {relative}: {last_error}", flush=True)
        else:
            print(f"  [{index + 1}/{len(pending)}] {relative} ok "
                  f"{payload['n_unique']} concepts in {elapsed:.1f}s ({reason})", flush=True)

    print(f"Done. {len(load_done(results_path))}/{len(samples)} images have concepts.", flush=True)


if __name__ == "__main__":
    main()
