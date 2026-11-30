"""Diagnostic: per-request, per-verify-step DSpark acceptance trace from vLLM (offline AsyncLLM).

Same engine path as baseline/harness/offline_backend.py (same processor patches, prompt, image prep,
sampling), plus vLLM's per_request_spec_decode_metrics="detailed". Extra engine overrides come from
DIAG_ENGINE_OVERRIDES (JSON), e.g. {"enable_prefix_caching": false}. DIAG_BOOTSTRAP overrides the
sitecustomize directory put on the engine processes' PYTHONPATH (default: baseline/harness/server_bootstrap).
Launch it with that directory on PYTHONPATH too, so opt-in vLLM overlays (vllm_patches/) also apply in this
process, which builds the engine config.

Usage: python diag_spec_trace.py <repo> <manifest> <out_dir> <model> <spec_json> <workers> <n_samples> <gpu>
Writes <out_dir>/info.json (throughput, latency/TTFT percentiles, acceptance length) and trace.jsonl
(per-request token ids, text, per-step accepted/drafted counts). spec_json "none" runs plain decoding.
"""
import asyncio
import functools
import json
import os
import sys
import time
from pathlib import Path



def main():
    global be_ref
    repo, manifest, out_dir, model, spec, workers, n, gpu = sys.argv[1:9]
    workers, n = int(workers), int(n)
    sys.path.insert(0, repo)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    bootstrap = os.environ.get("DIAG_BOOTSTRAP") or str(Path(repo) / "baseline" / "harness" / "server_bootstrap")
    os.environ["PYTHONPATH"] = bootstrap + os.pathsep + repo + os.pathsep + os.environ.get("PYTHONPATH", "")
    (out / "proc").mkdir()
    os.environ["VLLM_BENCHMARK_PROCESSOR_DIR"] = str((out / "proc").resolve())

    from baseline.harness.run_benchmark import parse_args, load_jsonl  # noqa: E402
    from baseline.harness.processor_audit import prepare_image  # noqa: E402
    import vllm.engine.arg_utils as arg_utils  # noqa: E402

    overrides = json.loads(os.environ.get("DIAG_ENGINE_OVERRIDES", "{}"))
    _orig = arg_utils.AsyncEngineArgs


    def patched(*a, **kw):
        if kw.get("speculative_config"):
            kw["per_request_spec_decode_metrics"] = "detailed"
        kw.update(overrides)
        return _orig(*a, **kw)


    arg_utils.AsyncEngineArgs = patched

    args = parse_args([
        "--manifest", manifest, "--output", str(out / "unused"), "--model", model, "--backend", "offline",
        "--gpu", gpu, "--workers", str(workers), "--warmup", "3", "--representatives", "3",
        "--max-model-len", "16384", "--gpu-memory-utilization", "0.9",
        "--mm-processor-kwargs", json.dumps({"max_slice_nums": 1})] + ([] if spec == "none" else ["--speculative-config", spec]))
    args.profiler_dir = out / "prof"
    args.profiler_dir.mkdir()
    args.server_pid = os.getpid()

    samples = load_jsonl(Path(manifest))[:n]

    from baseline.harness.offline_backend import OfflineBackend  # noqa: E402


    async def one(be, sample, sem, rows):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        from baseline.harness.model_profiles import user_content
        async with sem:
            image, _ = prepare_image(sample["images"][0], bbox_2d=sample.get("bbox_2d"), max_pixels=sample.get("max_pixels"))
            messages = [{"role": "user", "content": user_content(sample["prompt"], image, be.image_first)}]
            prompt = be.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            params = SamplingParams(temperature=0, top_p=0.8, repetition_penalty=1.0, max_tokens=None,
                                    output_kind=RequestOutputKind.DELTA)
            t0 = time.perf_counter()
            t_first = None
            ids, text, m, plen = [], [], None, None
            async for o in be.engine.generate({"prompt": prompt, "multi_modal_data": {"image": image}}, params,
                                              "diag-" + sample["sample_id"], tokenization_kwargs={"add_special_tokens": False}):
                c = o.outputs[0]
                if c.token_ids and t_first is None:
                    t_first = time.perf_counter()
                ids.extend(c.token_ids); text.append(c.text)
                if o.prompt_token_ids is not None:
                    plen = len(o.prompt_token_ids)
                if getattr(c, "spec_decode_metrics", None) is not None:
                    m = c.spec_decode_metrics
            t_end = time.perf_counter()
            image.close()
            rows.append({"sample_id": sample["sample_id"], "latency_ms": (t_end - t0) * 1000,
                         "ttft_ms": (t_first - t0) * 1000, "token_ids": ids, "text": "".join(text), "prompt_len": plen,
                         "per_step_accepted": list(m.per_step_accepted) if m else None,
                         "per_step_drafted": list(m.per_step_drafted) if m else None})


    async def run_all(be):
        sem = asyncio.Semaphore(workers)
        warm = []
        await asyncio.gather(*(one(be, s, sem, warm) for s in samples[:3]))  # warmup, discarded
        rows = []
        t0 = time.perf_counter()
        await asyncio.gather(*(one(be, s, sem, rows) for s in samples))
        return rows, time.perf_counter() - t0


    with OfflineBackend(args) as be:
        rows, elapsed = be.call(run_all(be), timeout=7200)

    with open(out / "trace.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import statistics as stt
    def pct(v, q):
        v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
    lat = [r["latency_ms"] for r in rows]; tt = [r["ttft_ms"] for r in rows]
    info = {"overrides": overrides, "spec": spec != "none", "workers": workers, "n": len(rows), "elapsed_s": elapsed,
            "req_per_s": len(rows) / elapsed, "lat_mean": stt.mean(lat), "lat_p50": pct(lat, .5), "lat_p99": pct(lat, .99),
            "ttft_mean": stt.mean(tt), "ttft_p50": pct(tt, .5), "ttft_p99": pct(tt, .99),
            "decode_mean": stt.mean(a - b for a, b in zip(lat, tt))}
    if rows[0]["per_step_accepted"] is not None:
        acc = sum(sum(r["per_step_accepted"]) for r in rows); steps = sum(len(r["per_step_accepted"]) for r in rows)
        info.update(mean_acceptance_length=1 + acc / steps, steps_per_req=steps / len(rows))
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print("DIAG_DONE", json.dumps(info))


if __name__ == "__main__":
    main()
