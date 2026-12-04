#!/usr/bin/env python3
"""Yakkan-Calc held-out PDF pages through the official page pipeline, with the recognizer served by vLLM.

The page logic is the official evaluator's (code/validation/evaluate_yakkan_official.py, imported as shipped):
PP-DocLayoutV3 blocks (precomputed by baseline/yakkan/run_prep.sh, stage C) -> SDK _execute_block per block with
the SDK prompt map (Text/Table Recognition, per-label max_new_tokens, slice_nums 9) -> OfficialEngine's fallback
(a `content` block that hits the length cap or repeats one punctuation mark >= 16 times is re-read as <= 3-row
strips, slice_nums 4, max_new_tokens 512) -> SDK _finalize_page (Markdown) -> region-aligned CER against the
official annotations, plus page-level table structure. Only the recognizer changes: the official HF generate()
becomes an offline vLLM AsyncLLM (baseline/harness/offline_backend.py, the engine of the whole_card WA/WB/WG runs)
with greedy decoding, the checkpoint's chat template (image first, enable_thinking=False) and the official per-call
max_slice_nums passed per request.

Concurrency: --workers is the number of in-flight vLLM requests (an asyncio semaphore at the engine). Pages run
in a pool of --workers threads and each page submits all its blocks at once, so the engine stays loaded across
page boundaries; fallback strips go through the same semaphore.

Instrumentation (the parts of baseline.harness.run_benchmark that apply to a multi-request page pipeline):
warmup pages (not scored, not timed), GPU/process Monitor, vLLM Prometheus counters before/after the steady window
(speculative-decoding acceptance), worker memory snapshots, the server-side processor log, a per-request log
(queue wait, TTFT, latency, tokens, finish reason, fallback flag) and a per-page log. Not included: the bounded
torch-profiler pass over representative samples and the client processor audit.

Output (all under --output): config.json, slice_check.json, requests.jsonl, pages.jsonl, regions.jsonl,
output/<page>.md, results_json/, monitor/, metrics_{before,after}.prom, summary.json.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import statistics
import sys
import threading
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_CODE = Path("/home/mr_jiang/speed_up/jp_ocr/code")
DEFAULT_DATA = Path("/home/mr_jiang/speed_up/jp_ocr/pdf_validation_layout")


def import_official(code_root: Path):
    """The official evaluator module, unchanged. Its HF-only imports are stubbed only when they are absent.

    `recognition` (LocalRecognizer, the HF generate() wrapper) and `common` live in the original training tree,
    which this host does not have; wandb is not installed in the vLLM environment. The evaluator uses
    LocalRecognizer only for its `name` and `common`/`wandb` only inside run(), which is not called here.
    """
    for path in (code_root / "sdk", code_root / "validation"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if importlib.util.find_spec("recognition") is None:
        module = types.ModuleType("recognition")
        module.LocalRecognizer = type("LocalRecognizer", (), {"name": "vllm"})
        sys.modules["recognition"] = module
    if importlib.util.find_spec("common") is None:
        module = types.ModuleType("common")
        module.read_jsonl = read_jsonl
        module.write_json = write_json
        module.require_native_kernels = lambda: {}
        sys.modules["common"] = module
    if importlib.util.find_spec("wandb") is None:
        sys.modules["wandb"] = types.ModuleType("wandb")
    import evaluate_yakkan_official as official
    return official


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def percentiles(values):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    pick = lambda q: values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]
    return {"n": len(values), "mean": statistics.fmean(values), "p50": statistics.median(values),
            "p90": pick(.90), "p95": pick(.95), "p99": pick(.99), "max": values[-1]}


def spec_summary(before_text: str, after_text: str) -> dict:
    """Speculative-decoding acceptance over the steady window, from vLLM's Prometheus counter deltas."""
    from baseline.harness.collect_results import SPEC_COUNTERS, SPEC_PER_POSITION, read_prometheus, \
        speculative_decoding_summary
    before, after = read_prometheus(before_text), read_prometheus(after_text)
    rows = [{"metric": name, "labels": labels, "delta": value - before.get((name, labels), 0.0)}
            for (name, labels), value in after.items() if name in SPEC_COUNTERS or name == SPEC_PER_POSITION]
    return speculative_decoding_summary(rows)


def safe_rpc(rpc, method, *values):
    try:
        return {"status": "measured", "results": rpc("offline://single", method, values)}
    except Exception as exc:
        return {"status": "unavailable", "reason": str(exc)}


class LockedMetrics:
    """The official InferenceMetrics, shared by concurrent blocks."""

    def __init__(self, cls):
        self.inner, self.lock = cls(), threading.Lock()

    def generation(self, record):
        with self.lock:
            self.inner.generation(record)

    def add(self, key, value):
        with self.lock:
            self.inner.add(key, value)

    def report(self):
        with self.lock:
            return self.inner.report()


class VllmRecognizer:
    """recognize_batch() with the official LocalRecognizer's contract, served by the offline AsyncLLM."""

    def __init__(self, backend, workers: int, request_log: Path, timeout: float, problem):
        self.backend, self.timeout, self.problem = backend, timeout, problem
        self.semaphore = backend.call(self._make_semaphore(workers))
        self.lock = threading.Lock()
        self.log = request_log.open("a", encoding="utf-8")
        self.counter = 0
        self.phase = "init"

    @staticmethod
    async def _make_semaphore(workers):
        return asyncio.Semaphore(workers)

    async def _generate(self, image, prompt, request_id, max_new_tokens, slice_nums):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from baseline.harness.model_profiles import user_content
        from baseline.harness.offline_backend import collect_stream
        backend = self.backend
        messages = [{"role": "user", "content": user_content(prompt, image, backend.image_first)}]
        text = backend.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
        # Same sampling as the harness's offline backend (greedy); the cap is the official per-label one.
        params = SamplingParams(temperature=0, top_p=0.8, repetition_penalty=1.0, max_tokens=int(max_new_tokens),
                                output_kind=RequestOutputKind.DELTA)
        request = {"prompt": text, "multi_modal_data": {"image": image},
                   "mm_processor_kwargs": {"max_slice_nums": int(slice_nums)}}
        queued = time.perf_counter()
        async with self.semaphore:
            submitted = time.perf_counter()
            try:
                result = await asyncio.wait_for(collect_stream(backend.engine.generate(
                    request, params, request_id, tokenization_kwargs={"add_special_tokens": False}), request_id),
                    timeout=self.timeout)
            except BaseException:
                await backend.engine.abort(request_id)
                raise
        result.update(queued_s=queued, submitted_s=submitted, end_s=time.perf_counter())
        return result

    def recognize_batch(self, images, prompts, ids, stages, max_new_tokens, slice_nums):
        with self.lock:
            base = self.counter
            self.counter += len(images)
        request_ids = [f"{self.phase}-{base + i}-{ids[i]}" for i in range(len(images))]

        async def run():
            return await asyncio.gather(*(self._generate(image, prompt, rid, max_new_tokens, slice_nums)
                                          for image, prompt, rid in zip(images, prompts, request_ids)))

        results = self.backend.call(run(), timeout=self.timeout * len(images) + 60)
        outputs = []
        for result, rid, block_id, prompt, stage in zip(results, request_ids, ids, prompts, stages):
            first, last = result["first_content_time_s"], result["last_content_time_s"]
            n = result["usage"]["completion_tokens"]
            prompt_tokens = result["usage"]["prompt_tokens"]
            decode = (last - first) if first is not None else None
            metrics = {"prompt_tokens": prompt_tokens, "completion_tokens": n,
                       "queue_wait_sec": result["submitted_s"] - result["queued_s"],
                       "time_to_first_token_sec": (first - result["submitted_s"]) if first is not None else None,
                       "infer_sec": result["end_s"] - result["submitted_s"],
                       "decode_time_sec": decode,
                       "decode_speed_tps": (n - 1) / decode if decode and n > 1 else None}
            kind = "retry" if "::retry-" in block_id else "block"
            generation = {"image_id": block_id, "stage": stage, "prompt": prompt, "slice_nums": int(slice_nums),
                          "max_new_tokens": int(max_new_tokens), "finish_reason": result["finish_reason"],
                          "metrics": metrics, "kind": kind,
                          "problem": bool(self.problem(result["text"], result["finish_reason"]))}
            with self.lock:
                self.log.write(json.dumps({"phase": self.phase, "request_id": rid, **generation,
                                           "submitted_s": result["submitted_s"], "end_s": result["end_s"],
                                           "text": result["text"]}, ensure_ascii=False) + "\n")
            outputs.append({"text": result["text"], "generation": generation, "output_token_count": n,
                            "request_metrics": {"prompt_tokens": prompt_tokens, "completion_tokens": n}})
        return outputs

    def close(self):
        with self.lock:
            self.log.close()


def count_fallback(official):
    """Wrap the official recognize_parts (looked up as a module global at call time) to count its outcomes.

    Returns {phase: Counter(attempted=, recovered=)}; `recovered` = the strips replaced the block's text.
    """
    original = official.recognize_parts
    counts, lock = {}, threading.Lock()

    def recognize_parts(recognizer, image, row):
        result = original(recognizer, image, row)
        with lock:
            phase = counts.setdefault(recognizer.phase, Counter())
            phase["attempted"] += 1
            phase["recovered"] += result is not None
        return result

    official.recognize_parts = recognize_parts
    return counts


def run_pages(rows, data_dir, run_dir, official, recognizer, metrics, workers, page_log=False):
    """Every page through the official block/finalize path; returns {image_id: finalized} and wall seconds."""
    prompt_map = official.copy.deepcopy(official.DEFAULT_PROMPT_MAP)
    run_dir.mkdir(parents=True, exist_ok=True)
    crops_link = run_dir / "crops"
    if not crops_link.exists():
        crops_link.symlink_to((data_dir / "crops").resolve(), target_is_directory=True)
    finalized = {}
    lock = threading.Lock()

    def page(row, block_pool):
        page_started = time.time()
        image_id, layout = row["image_id"], row["layout"]
        blocks, crop_dir = layout["blocks"], data_dir / "crops" / image_id

        def one(block):
            engine = official.OfficialEngine(recognizer, metrics)  # one per block: it holds the block id
            engine.set_block(image_id, block)
            return official._execute_block(engine, prompt_map, image_id, crop_dir, block)

        outputs = list(block_pool.map(one, blocks))
        result = official._finalize_page(run_dir=run_dir, image_id=image_id, layout=layout, blocks=blocks,
                                         block_outputs=outputs, prompt_map=prompt_map, page_started=page_started,
                                         layout_stage_sec=row.get("layout_seconds", 0.0))
        stats = result["page_row"]
        if stats["num_vlm_blocks"] and stats["num_failed_blocks"] == stats["num_vlm_blocks"]:
            raise RuntimeError(f"All regions failed for {image_id}: {result['crop_rows'][0]}")
        with lock:
            finalized[image_id] = result
            if page_log:
                print(f"page {len(finalized)}/{len(rows)} {image_id} blocks={stats['num_blocks']} "
                      f"wall={stats['page_total_wall_sec']:.2f}s", flush=True)
        return result

    started = time.perf_counter()
    # Block threads only wait on the engine semaphore, so 4x workers keeps every in-flight slot filled.
    with ThreadPoolExecutor(max_workers=4 * workers, thread_name_prefix="block") as block_pool, \
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="page") as page_pool:
        futures = [page_pool.submit(page, row, block_pool) for row in rows]
        try:
            for future in futures:
                future.result()
        except BaseException:
            page_pool.shutdown(cancel_futures=True)
            block_pool.shutdown(cancel_futures=True)
            raise
    return finalized, time.perf_counter() - started


def slice_check(backend, recognizer, data_dir, rows):
    """vLLM must honor the per-request max_slice_nums (the fallback strips use 4, every block 9).

    The largest crop is read with max_slice_nums 9 and 1 (one output token each); the prompt lengths must differ.
    """
    from PIL import Image
    best = max(((row, block) for row in rows for block in row["layout"]["blocks"] if not block.get("skip_vlm")),
               key=lambda item: item[1]["crop_width"] * item[1]["crop_height"])
    path = data_dir / "crops" / best[0]["image_id"] / best[1]["crop_filename"]
    with Image.open(path) as source:
        image = source.convert("RGB")
    tokens = {}
    for slices in (9, 1):
        out = recognizer.recognize_batch([image], ["Text Recognition:"], [f"slice-check-{slices}"], ["check"],
                                         max_new_tokens=1, slice_nums=slices)[0]
        tokens[slices] = out["request_metrics"]["prompt_tokens"]
    image.close()
    result = {"crop": str(path), "size": [best[1]["crop_width"], best[1]["crop_height"]],
              "prompt_tokens_by_max_slice_nums": tokens, "per_request_slices_honored": tokens[9] != tokens[1]}
    if not result["per_request_slices_honored"]:
        raise RuntimeError(f"vLLM ignored per-request max_slice_nums: {result}")
    return result


def score_pages(rows, finalized, run_dir, official):
    """The official per-page scoring (evaluate_yakkan_official.run), in data order."""
    aligned, structure = Counter(), Counter()
    records, empty, failed_blocks = [], 0, 0
    for index, row in enumerate(rows, start=1):
        image_id = row["image_id"]
        result = finalized[image_id]
        stats, blocks = result["page_row"], row["layout"]["blocks"]
        predicted = (run_dir / "output" / f"{image_id}.md").read_text(encoding="utf-8")
        page_result = json.loads((run_dir / "results_json" / f"{image_id}.json").read_text(encoding="utf-8"))
        detected_by_crop = {block["crop_filename"]: block for block in blocks}
        for block in page_result["crop_blocks"]:
            if block.get("bbox"):
                detection = detected_by_crop[block["crop_filename"]]
                block["regions"] = detection.get("regions") or [detection["bbox"]]
        counts = official.score_region_ocr(page_result, row["source_layout"], row["page_num"], official.distance)
        aligned.update(counts)
        pred_tables, malformed = official.table_stats(predicted)
        empty += not predicted.strip()
        failed_blocks += stats["num_failed_blocks"]
        record = {**stats, "pages_done": index, "pages_total": len(rows), "source_pdf": row["source_pdf"],
                  "page_num": row["page_num"], **counts, "empty": not bool(predicted.strip()),
                  "malformed_table": malformed, "gold_tables": row["gold_tables"], "predicted_tables": pred_tables,
                  "detected_tables": row["detected_tables"],
                  "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in result["crop_rows"]),
                  "completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in result["crop_rows"])}
        official.update_page_structure(structure, record)
        records.append(record)
    quality = {"pages": len(rows), **official.aligned_summary(aligned), "nonempty_pages_rate": 1 - empty / len(rows),
               "empty_pages": empty, "failed_blocks": failed_blocks, **official.page_structure_report(structure)}
    return records, quality


def request_summary(requests, elapsed):
    blocks = [r for r in requests if r["kind"] == "block"]
    retries = [r for r in requests if r["kind"] == "retry"]
    out_tokens = sum(r["metrics"]["completion_tokens"] for r in requests)
    in_tokens = sum(r["metrics"]["prompt_tokens"] or 0 for r in requests)
    by_label = {}
    for label in sorted({r["stage"] for r in blocks}):
        rows = [r for r in blocks if r["stage"] == label]
        by_label[label] = {"requests": len(rows),
                           "completion_tokens": percentiles([r["metrics"]["completion_tokens"] for r in rows]),
                           "latency_sec": percentiles([r["metrics"]["infer_sec"] for r in rows]),
                           "length_limited": sum(r["finish_reason"] == "length" for r in rows)}
    return {"requests": len(requests), "block_requests": len(blocks), "retry_requests": len(retries),
            "prompt_tokens": in_tokens, "completion_tokens": out_tokens,
            "retry_completion_tokens": sum(r["metrics"]["completion_tokens"] for r in retries),
            "output_tokens_per_second": out_tokens / elapsed, "requests_per_second": len(requests) / elapsed,
            "length_limited_requests": sum(r["finish_reason"] == "length" for r in requests),
            "ttft_sec": percentiles([r["metrics"]["time_to_first_token_sec"] for r in requests]),
            "latency_sec": percentiles([r["metrics"]["infer_sec"] for r in requests]),
            "queue_wait_sec": percentiles([r["metrics"]["queue_wait_sec"] for r in requests]),
            "decode_tokens_per_second_per_request": percentiles([r["metrics"]["decode_speed_tps"] for r in requests]),
            "completion_tokens_per_block": percentiles([r["metrics"]["completion_tokens"] for r in blocks]),
            "by_label": by_label}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="merged Yakkan-Calc MiniCPM-OCR checkpoint")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA, help="PP-V3 page data (test.jsonl, crops/)")
    p.add_argument("--official-code", type=Path, default=DEFAULT_CODE, help="dir holding validation/ and sdk/")
    p.add_argument("--output", type=Path, required=True, help="new result directory")
    p.add_argument("--gpu", default="1")
    p.add_argument("--workers", type=int, default=8, help="in-flight vLLM requests")
    p.add_argument("--warmup-pages", type=int, default=3, help="first pages run once before timing; not scored")
    p.add_argument("--max-pages", type=int, default=0, help=">0: only the first N pages (smoke test)")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--request-timeout", type=float, default=600)
    p.add_argument("--monitor-interval", type=float, default=1.0)
    p.add_argument("--speculative-config", default=None, help='JSON vLLM speculative_config, e.g. '
                   '{"method":"dspark","model":...,"num_speculative_tokens":15}')
    p.add_argument("--engine-overrides", default=None, help="JSON object of extra AsyncEngineArgs")
    args = p.parse_args(argv)
    if args.workers < 1 or args.warmup_pages < 0 or args.max_pages < 0:
        p.error("workers must be positive; warmup-pages and max-pages nonnegative")
    if args.output.exists():
        p.error("output must be a new directory")
    if not args.gpu.isdecimal():
        p.error("gpu must be one numeric index")
    if args.gpu == "0" and os.environ.get("ALLOW_GPU0") != "1":
        p.error("refusing GPU 0 (host rule: <=15GB jobs only)")
    for text in (args.speculative_config, args.engine_overrides):
        if text is not None:
            json.loads(text)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True)
    # Same process setup as run_benchmark.main for the offline backend (before anything imports torch).
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    bootstrap = REPO / "baseline" / "harness" / "server_bootstrap"
    os.environ["PYTHONPATH"] = os.pathsep.join([str(bootstrap), str(REPO), os.environ.get("PYTHONPATH", "")])
    (output / "processor_raw").mkdir()
    os.environ["VLLM_BENCHMARK_PROCESSOR_DIR"] = str(output / "processor_raw")
    official = import_official(args.official_code.resolve())
    fallback = count_fallback(official)
    rows = read_jsonl(args.data / "test.jsonl")
    prep = json.loads((args.data / "prepare.completed.json").read_text())
    if len(rows) != prep["split_pages"]["test"] or not rows:
        raise RuntimeError("test page count does not match prepare.completed.json")
    if args.max_pages:
        rows = rows[:args.max_pages]
    warmup_rows = rows[:args.warmup_pages]
    from baseline.harness.model_profiles import profile_for, preprocessor_settings
    from baseline.harness.monitor import Monitor, rpc
    from baseline.harness.offline_backend import OfflineBackend
    profile = profile_for(args.model)
    backend_args = types.SimpleNamespace(
        model=str(args.model), served_model_name=profile["name"], max_model_len=args.max_model_len, dtype="auto",
        gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=False,
        speculative_config=args.speculative_config, engine_overrides=args.engine_overrides,
        mm_processor_kwargs=None, profiler_dir=output / "profiler_raw", profile_max_iterations=64,
        workers=args.workers)
    backend_args.profiler_dir.mkdir()

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(pages=len(rows), warmup_page_ids=[r["image_id"] for r in warmup_rows],
                  model_profile=profile, model_preprocessing=preprocessor_settings(args.model, profile),
                  gdn_static_capture=os.environ.get("VLLM_GDN_STATIC_CAPTURE") == "1",
                  prompt_map=official.DEFAULT_PROMPT_MAP["element_prompts"],
                  fallback="official OfficialEngine: content blocks, finish=length or 16x repeated punctuation -> "
                           "<=3-row strips, slice_nums min(9,4), max_new_tokens 512",
                  sampling="greedy (temperature 0); max_tokens = official per-label max_new_tokens")
    started_init = time.perf_counter()
    with OfflineBackend(backend_args) as backend:
        config["engine_init_sec"] = time.perf_counter() - started_init
        config["offline_engine"] = backend.metadata
        config["speculative_config_effective"] = str(backend.engine.vllm_config.speculative_config)
        config["compilation_config"] = str(backend.engine.vllm_config.compilation_config)
        write_json(output / "config.json", config)
        metrics = LockedMetrics(official.InferenceMetrics)
        recognizer = VllmRecognizer(backend, args.workers, output / "requests.jsonl", args.request_timeout,
                                    official.problem)
        try:
            recognizer.phase = "check"
            write_json(output / "slice_check.json", slice_check(backend, recognizer, args.data, rows))
            with Monitor(output / "monitor", "offline://single", args.gpu, os.getpid(), args.monitor_interval) \
                    as monitor:
                monitor.phase = recognizer.phase = "warmup"
                if warmup_rows:
                    _, warm_sec = run_pages(warmup_rows, args.data, output / "warmup", official, recognizer,
                                            LockedMetrics(official.InferenceMetrics), args.workers)
                    print(f"warmup {len(warmup_rows)} pages {warm_sec:.1f}s", flush=True)
                memory_before = safe_rpc(rpc, "benchmark_snapshot", "true")
                prom_before = backend.get("metrics")
                (output / "metrics_before.prom").write_text(prom_before, encoding="utf-8")
                monitor.phase = recognizer.phase = "steady"
                finalized, elapsed = run_pages(rows, args.data, output, official, recognizer, metrics,
                                               args.workers, page_log=True)
                monitor.phase = "steady_finalize"
                prom_after = backend.get("metrics")
                (output / "metrics_after.prom").write_text(prom_after, encoding="utf-8")
                memory_after = safe_rpc(rpc, "benchmark_snapshot", "false")
                monitor_errors = list(monitor.errors)
        finally:
            recognizer.close()

    requests = [r for r in read_jsonl(output / "requests.jsonl") if r["phase"] == "steady"]
    with (output / "regions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            for region in finalized[row["image_id"]]["crop_rows"]:
                stream.write(json.dumps(region, ensure_ascii=False) + "\n")
    records, quality = score_pages(rows, finalized, output, official)
    with (output / "pages.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    blocks_total = sum(r["num_blocks"] for r in records)
    vlm_blocks = sum(r["num_vlm_blocks"] for r in records)
    triggered = [r for r in requests if r["kind"] == "block" and r["stage"] == "content" and r["problem"]]
    summary = {
        "pages": len(rows), "blocks": blocks_total, "vlm_blocks": vlm_blocks, "workers": args.workers,
        "speculative_config": args.speculative_config, "engine_overrides": args.engine_overrides,
        "gdn_static_capture": config["gdn_static_capture"],
        "throughput": {"steady_elapsed_sec": elapsed, "pages_per_second": len(rows) / elapsed,
                       "vlm_blocks_per_second": vlm_blocks / elapsed,
                       "page_wall_sec": percentiles([r["page_total_wall_sec"] for r in records])},
        "requests": request_summary(requests, elapsed),
        "fallback": {"content_blocks": sum(r["kind"] == "block" and r["stage"] == "content" for r in requests),
                     "triggered": len(triggered), **dict(fallback.get("steady", Counter())),
                     "retry_requests": sum(r["kind"] == "retry" for r in requests),
                     "retry_sec_sum": sum(r["metrics"]["infer_sec"] for r in requests if r["kind"] == "retry"),
                     "trigger_rate_over_vlm_blocks": len(triggered) / vlm_blocks if vlm_blocks else None},
        "speculative_decoding": spec_summary(prom_before, prom_after),
        "quality": quality,
        "official_inference_metrics": metrics.report(),
        "worker_memory": {"before": memory_before, "after": memory_after},
        "monitor_errors": monitor_errors, "engine_init_sec": config["engine_init_sec"],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("pages", "throughput", "speculative_decoding")}, default=str)[:3000])
    print(json.dumps({k: quality.get(k) for k in ("recognition_cer", "recognition_coverage", "table_ocr_cer",
                                                  "recognition_exact_match")}))
    print(f"Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
