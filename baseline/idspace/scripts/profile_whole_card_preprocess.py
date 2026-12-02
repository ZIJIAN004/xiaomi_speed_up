"""Stage-level timing of the whole_card_v2 preprocessing (IDextract/idcard_correction).

Reuses the production geometry (whole_card.locate_card / rectify_card) and the PP-LCNet
orientation model unchanged, and splits every stage the production loop lumps together:

  per sample (worker threads): file read | JPEG/PNG decode | locate | rectify
  per batch  (main thread)   : geometry wall | orientation predict | 180-degree rotate | PNG encode + write wall
  background sampler         : process CPU %, GPU utilization / memory every 0.5 s

--mode serial reproduces prepare_whole_card.py (geometry -> orientation -> save, one batch at a time).
--mode pipelined overlaps the next batch's geometry and the previous batch's save with the
current orientation call, to measure how much of the serial wall is idle waiting.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q / 100 * (len(ordered) - 1))))]


def describe(values):
    if not values:
        return dict(count=0)
    return dict(count=len(values), mean=statistics.fmean(values), p50=percentile(values, 50),
                p90=percentile(values, 90), p99=percentile(values, 99), max=max(values), sum=sum(values))


class Sampler(threading.Thread):
    """Process CPU % from /proc/self/stat and GPU utilization from nvidia-smi."""

    def __init__(self, gpu_index, interval=0.5):
        super().__init__(daemon=True)
        self.gpu_index = gpu_index
        self.interval = interval
        self.samples = []
        self.stopped = threading.Event()
        self.tick = os.sysconf('SC_CLK_TCK')

    def cpu_seconds(self):
        fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / self.tick

    def run(self):
        last_wall, last_cpu = time.perf_counter(), self.cpu_seconds()
        while not self.stopped.wait(self.interval):
            wall, cpu = time.perf_counter(), self.cpu_seconds()
            row = dict(t=wall, cpu_percent=100 * (cpu - last_cpu) / (wall - last_wall))
            last_wall, last_cpu = wall, cpu
            try:
                output = subprocess.run(['nvidia-smi', '-i', str(self.gpu_index),
                    '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5).stdout.strip()
                util, memory = (float(x) for x in output.split(','))
                row.update(gpu_util_percent=util, gpu_memory_mib=memory)
            except (subprocess.SubprocessError, ValueError):
                pass
            self.samples.append(row)

    def stop(self):
        self.stopped.set()
        self.join()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-dir', type=Path, default=Path('/home/mr_jiang/Lora/IDextract/idcard_correction'))
    p.add_argument('--source', type=Path, default=Path('/home/mr_jiang/Lora/runs/idspace_e3/prepared_schema_v2'))
    p.add_argument('--split', default='validation')
    p.add_argument('--orientation-model', type=Path, default=Path('/home/mr_jiang/Lora/models/PP-LCNet_x1_0_doc_ori'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--mode', choices=('serial', 'pipelined'), default='serial')
    p.add_argument('--physical-gpu', type=int, default=1, help='nvidia-smi index; CUDA_VISIBLE_DEVICES must map it to gpu:0')
    p.add_argument('--keep-images', action='store_true')
    a = p.parse_args()

    sys.path.insert(0, str(a.code_dir))
    import cv2
    import numpy as np
    from paddlex import create_model
    from whole_card import locate_card, rectify_card

    cv2.setNumThreads(1)
    rows = [json.loads(line) for line in (a.source / f'{a.split}.jsonl').open(encoding='utf8') if line.strip()]
    rows = [r for r in rows if r['modality'] in ('template', 'scan')]
    random.Random(42).shuffle(rows)
    rows = rows[:a.limit]
    output = a.output
    output.mkdir(parents=True, exist_ok=False)
    images = output / 'images'
    images.mkdir()

    started = time.perf_counter()
    model = create_model(model_name='PP-LCNet_x1_0_doc_ori', model_dir=str(a.orientation_model), device='gpu:0')
    model_load = time.perf_counter() - started
    warm = np.full((407, 643, 3), 255, np.uint8)
    tick = time.perf_counter()
    list(model.predict([warm] * a.batch_size, batch_size=a.batch_size))
    warmup = time.perf_counter() - tick

    def geometry(row):
        path = a.source / row['image']
        t0 = time.perf_counter()
        data = np.fromfile(str(path), dtype=np.uint8)
        t1 = time.perf_counter()
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        t2 = time.perf_counter()
        quad, evidence = locate_card(image, 384)
        t3 = time.perf_counter()
        corrected, warp = rectify_card(image, quad, 262144, .025)
        t4 = time.perf_counter()
        return corrected, dict(modality=row['modality'], ext=path.suffix, source_size=[image.shape[1], image.shape[0]],
            file_bytes=int(data.size), read=t1 - t0, decode=t2 - t1, locate=t3 - t2, rectify=t4 - t3,
            method=evidence['method'], output_size=warp['output_size'])

    def save(item):
        name, array = item
        t0 = time.perf_counter()
        ok, encoded = cv2.imencode('.png', array, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        t1 = time.perf_counter()
        if not ok:
            raise OSError('PNG encode failed')
        encoded.tofile(str(images / name))
        t2 = time.perf_counter()
        return dict(encode=t1 - t0, write=t2 - t1, png_bytes=int(encoded.size))

    def orient(arrays):
        predictions = list(model.predict(arrays, batch_size=len(arrays)))
        result, degrees = [], []
        for array, prediction in zip(arrays, predictions, strict=True):
            d = int(prediction['label_names'][0])
            degrees.append(d)
            result.append(cv2.rotate(array, cv2.ROTATE_180) if d == 180 else array)
        return result, degrees

    geometry_pool = ThreadPoolExecutor(max_workers=a.workers)
    save_pool = ThreadPoolExecutor(max_workers=a.workers)
    batches = [rows[i:i + a.batch_size] for i in range(0, len(rows), a.batch_size)]
    per_sample, per_batch = [], []
    sampler = Sampler(a.physical_gpu)
    sampler.start()
    run_start = time.perf_counter()

    def finish_save(futures, offset, record):
        tick = time.perf_counter()
        stats = [f.result() for f in futures]
        record['save_wait'] = time.perf_counter() - tick
        for i, s in enumerate(stats):
            per_sample[offset + i].update(s)

    if a.mode == 'serial':
        for b, group in enumerate(batches):
            record = dict(batch=b, samples=len(group))
            t0 = time.perf_counter()
            results = list(geometry_pool.map(geometry, group))
            t1 = time.perf_counter()
            arrays, degrees = orient([r[0] for r in results])
            t2 = time.perf_counter()
            offset = len(per_sample)
            for (_, info), d in zip(results, degrees):
                per_sample.append(dict(info, orientation=d))
            names = [f'{offset + i:06d}.png' for i in range(len(group))]
            stats = list(save_pool.map(save, zip(names, arrays)))
            t3 = time.perf_counter()
            for i, s in enumerate(stats):
                per_sample[offset + i].update(s)
            record.update(geometry_wall=t1 - t0, orientation_wall=t2 - t1, save_wall=t3 - t2, batch_wall=t3 - t0)
            per_batch.append(record)
    else:
        pending_geometry = [geometry_pool.submit(geometry, r) for r in batches[0]]
        pending_save = None
        for b, group in enumerate(batches):
            record = dict(batch=b, samples=len(group))
            t0 = time.perf_counter()
            results = [f.result() for f in pending_geometry]
            t1 = time.perf_counter()
            if b + 1 < len(batches):
                pending_geometry = [geometry_pool.submit(geometry, r) for r in batches[b + 1]]
            arrays, degrees = orient([r[0] for r in results])
            t2 = time.perf_counter()
            if pending_save is not None:
                finish_save(*pending_save)
            offset = len(per_sample)
            for (_, info), d in zip(results, degrees):
                per_sample.append(dict(info, orientation=d))
            names = [f'{offset + i:06d}.png' for i in range(len(group))]
            pending_save = ([save_pool.submit(save, item) for item in zip(names, arrays)], offset, record)
            t3 = time.perf_counter()
            record.update(geometry_wait=t1 - t0, orientation_wall=t2 - t1, batch_wall=t3 - t0)
            per_batch.append(record)
        finish_save(*pending_save)
    wall = time.perf_counter() - run_start
    sampler.stop()
    geometry_pool.shutdown()
    save_pool.shutdown()

    def stage(name, subset=None):
        return describe([s[name] * 1e3 for s in per_sample if subset is None or s['modality'] == subset])

    stages = ('read', 'decode', 'locate', 'rectify', 'encode', 'write')
    thread_seconds = {k: sum(s[k] for s in per_sample) for k in stages}
    batch_keys = [k for k in ('geometry_wall', 'geometry_wait', 'orientation_wall', 'save_wall', 'save_wait') if k in per_batch[0]]
    batch_totals = {k: sum(b.get(k, 0) for b in per_batch) for k in batch_keys}
    summary = dict(
        config=dict(mode=a.mode, workers=a.workers, batch_size=a.batch_size, samples=len(per_sample), split=a.split,
                    cpu_count=os.cpu_count(), opencv_threads=cv2.getNumThreads()),
        startup_seconds=dict(model_load=model_load, orientation_warmup=warmup),
        wall_seconds=wall, images_per_second=len(per_sample) / wall,
        main_thread_wall_share={k: v / wall for k, v in batch_totals.items()},
        main_thread_wall_seconds=batch_totals,
        worker_thread_seconds=thread_seconds,
        worker_thread_share={k: v / sum(thread_seconds.values()) for k, v in thread_seconds.items()},
        per_sample_ms={m or 'all': {k: stage(k, m) for k in stages} for m in (None, 'template', 'scan')},
        modality_counts=dict(collections.Counter(s['modality'] for s in per_sample)),
        source_size_counts={str(k): v for k, v in collections.Counter(tuple(s['source_size']) for s in per_sample).most_common(8)},
        orientation_180=sum(s['orientation'] == 180 for s in per_sample),
        locate_methods=dict(collections.Counter(s['method'] for s in per_sample)),
        batch_ms={k: describe([b[k] * 1e3 for b in per_batch if k in b]) for k in batch_keys + ['batch_wall']},
        monitor=dict(cpu_percent=describe([s['cpu_percent'] for s in sampler.samples]),
                     gpu_util_percent=describe([s['gpu_util_percent'] for s in sampler.samples if 'gpu_util_percent' in s]),
                     gpu_memory_mib=describe([s['gpu_memory_mib'] for s in sampler.samples if 'gpu_memory_mib' in s])),
    )
    with (output / 'per_sample.jsonl').open('w') as stream:
        for s in per_sample:
            stream.write(json.dumps(s) + '\n')
    with (output / 'per_batch.jsonl').open('w') as stream:
        for b in per_batch:
            stream.write(json.dumps(b) + '\n')
    (output / 'monitor.json').write_text(json.dumps(sampler.samples))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    if not a.keep_images:
        shutil.rmtree(images)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
