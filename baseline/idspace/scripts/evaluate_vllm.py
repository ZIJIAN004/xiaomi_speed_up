#!/usr/bin/env python3
"""Run the IDSpace task through baseline.harness.run_benchmark's full vLLM instrumentation."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from baseline.harness.metrics import dump_json
from baseline.harness.run_benchmark import main as run_benchmark, parse_args as parse_benchmark_args

REPO = Path(__file__).resolve().parents[3]

PROMPT = """Extract identity information from this ID card.

Instructions:
1. Extract only information visible in the image.
2. Do not infer missing information.
3. Preserve original names and identification numbers.
4. Normalize unambiguous dates to YYYY-MM-DD.
5. Return null for missing or unreadable fields.
6. Return only valid JSON.

Required fields:
{
  \"document_type\": null,
  \"issuing_country\": null,
  \"given_name\": null,
  \"surname\": null,
  \"date_of_birth\": null,
  \"gender\": null,
  \"nationality\": null,
  \"personal_identification_number\": null,
  \"document_number\": null,
  \"issue_date\": null,
  \"expiry_date\": null,
  \"place_of_issue\": null
}"""


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_rows(manifest: Path, split: str, max_samples: int):
    path = manifest / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_samples:
        rows = rows[:max_samples]
    return rows


def task_settings(task: str) -> dict:
    """Prompt, client pixel budget, processor options and scored fields of one IDSpace task.

    idspace: the earlier baseline (12-field prompt, full image capped at MAX_IMAGE_SIDE, checkpoint processor
    defaults). whole_card: the MiniCPM-OCR whole-card LoRA and its DSpark drafts exactly as trained
    (specdec/dspark/kie_task.py: 16-field prompt, <=262144 px LANCZOS, max_slice_nums=1) on the rectified
    whole_card_v2 cache.
    """
    if task == "idspace":
        return {"prompt": PROMPT, "max_pixels": None, "mm_processor_kwargs": None, "score_task": "idspace"}
    import sys
    sys.path.insert(0, str(REPO / "specdec" / "dspark"))
    from kie_task import KIE_MAX_PIXELS, KIE_MAX_SLICE_NUMS, KIE_PROMPT
    return {"prompt": KIE_PROMPT, "max_pixels": KIE_MAX_PIXELS,
            "mm_processor_kwargs": {"max_slice_nums": KIE_MAX_SLICE_NUMS}, "score_task": "whole_card"}


def make_benchmark_manifest(rows, image_root: Path, output: Path, settings: dict | None = None):
    settings = settings or task_settings("idspace")
    samples = []
    for index, row in enumerate(rows):
        image_path = Path(row["image"])
        image = (image_path if image_path.is_absolute() else image_root / image_path).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        sample_id = f"idspace_{index:08d}"
        samples.append({
            "sample_id": sample_id,
            "dataset": "idspace",
            "benchmark_version": "idspace",
            # `region` selects the runner's text-preserving output path; this is
            # an internal storage mode, not a change to the IDSpace task.
            "request_unit": "region",
            "images": [str(image)],
            "relative_path": row["image"],
            "country": row.get("country"),
            "modality": row.get("modality"),
            "template_id": row.get("template_id"),
            "document_id": row.get("document_id"),
            "prompt": settings["prompt"],
            "ground_truth_fields": row["target"],
            **({"max_pixels": settings["max_pixels"]} if settings["max_pixels"] is not None else {}),
        })
    write_jsonl(output, samples)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=Path("/home/mr_jiang/Lora/runs/idspace_e3/prepared"),
                        help="IDSpace prepared directory (default: /home/mr_jiang/Lora/runs/idspace_e3/prepared)")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark result directory")
    parser.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    parser.add_argument("--input-jsonl", type=Path,
                        default=Path("/home/mr_jiang/Lora/runs/idspace_e3/prepared/validation.jsonl"),
                        help="Input JSONL (default: /home/mr_jiang/Lora/runs/idspace_e3/prepared/validation.jsonl)")
    parser.add_argument("--image-root", type=Path,
                        default=Path("/home/mr_jiang/Lora/runs/idspace_e3/prepared"),
                        help="Root that JSONL image paths (images/...) are relative to")
    parser.add_argument("--task", choices=("idspace", "whole_card"), default="idspace",
                        help="idspace: 12-field prompt, earlier baseline; whole_card: the whole-card LoRA's training "
                             "input (16-field prompt, 262144 px, max_slice_nums=1) and 16-field scoring")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--representatives", type=int, default=50)
    parser.add_argument("--profile-max-iterations", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--monitor-interval", type=float, default=1.0)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--skip-processor-audit", action="store_true")
    parser.add_argument("--output-retention", choices=("sampled", "all"), default="all")
    parser.add_argument("--speculative-config", default=None,
                        help='JSON vLLM speculative_config passed to the offline benchmark, e.g. '
                             '{"method":"dspark","model":...,"num_speculative_tokens":15}')
    parser.add_argument("--engine-overrides", default=None,
                        help='JSON object of extra vLLM AsyncEngineArgs passed to the offline benchmark, e.g. '
                             '{"enable_prefix_caching":false,"max_num_seqs":8}')
    args = parser.parse_args()
    if args.workers < 1 or args.max_samples < 0 or (args.max_tokens is not None and args.max_tokens < 1):
        parser.error("workers must be positive; max-samples nonnegative; max-tokens positive when provided")
    if args.representatives < 3:
        parser.error("representatives must be at least 3")
    if args.output.exists():
        parser.error("output must be a new directory")
    if not args.gpu.isdecimal():
        parser.error("gpu must be numeric")

    input_jsonl = args.input_jsonl.resolve() if args.input_jsonl else args.manifest / f"{args.split}.jsonl"
    image_root = args.image_root.resolve()
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_samples:
        rows = rows[:args.max_samples]
    if not rows:
        parser.error("selected split is empty")
    args.output.mkdir(parents=True)
    benchmark_manifest = args.output / "idspace_manifest.jsonl"
    settings = task_settings(args.task)
    samples = make_benchmark_manifest(rows, image_root, benchmark_manifest, settings)
    dump_json(args.output / "task_settings.json", {"task": args.task, **settings})
    targets = {sample["sample_id"]: row["target"] for sample, row in zip(samples, rows)}
    dump_json(args.output / "idspace_targets.json", targets)

    argv = [
        "--manifest", str(benchmark_manifest), "--output", str(args.output / "inference"),
        "--model", str(args.model),  # served name resolves from the checkpoint's model profile
        "--backend", "offline", "--gpu", args.gpu, "--workers", str(args.workers),
        "--warmup", str(args.warmup), "--representatives", str(min(args.representatives, len(samples))),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--profile-max-iterations", str(args.profile_max_iterations),
        "--output-retention", args.output_retention,
        "--quality-command", json.dumps([
            os.environ.get("IDSPACE_SCORER_PYTHON", os.sys.executable),
            str(Path(__file__).with_name("score_json.py")),
            "--manifest", "{manifest}", "--predictions", "{predictions}", "--output", "{output}",
            "--task", settings["score_task"],
        ]),
    ]
    if settings["mm_processor_kwargs"]:
        argv.extend(["--mm-processor-kwargs", json.dumps(settings["mm_processor_kwargs"])])
    if args.max_tokens is not None:
        argv.extend(["--max-tokens", str(args.max_tokens)])
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    if args.skip_processor_audit:
        argv.append("--skip-processor-audit")
    if args.speculative_config is not None:
        argv.extend(["--speculative-config", args.speculative_config])
    if args.engine_overrides is not None:
        argv.extend(["--engine-overrides", args.engine_overrides])
    if args.output_retention == "all":
        argv.extend(["--retain-samples", "0", "--retain-worst", "0"])
    else:
        argv.extend(["--retain-samples", "10", "--retain-worst", "10"])

    benchmark_args = parse_benchmark_args(argv)
    run_benchmark(benchmark_args)
    inference = args.output / "inference"
    quality = inference / "quality.json"
    if quality.is_file():
        shutil.copy2(quality, args.output / "quality.json")
    summary = inference / "summary.json"
    if summary.is_file():
        shutil.copy2(summary, args.output / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
