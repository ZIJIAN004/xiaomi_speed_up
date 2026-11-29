"""The whole_card IDSpace task in the vLLM harness matches the MiniCPM-OCR whole-card LoRA's training input.

Run:  python -m unittest baseline/tests/test_whole_card_task.py   (needs Pillow; no GPU, no vLLM)
Covers: the client pixel budget is pixel-identical to specdec/dspark/kie_task.open_image, the manifest
carries the 16-field prompt and the budget, --mm-processor-kwargs parsing, and 16-field scoring.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "specdec" / "dspark"))


class PixelBudgetTest(unittest.TestCase):
    def test_same_pixels_as_lora_open_image(self):
        from PIL import Image
        from baseline.harness.processor_audit import prepare_image
        from kie_task import KIE_MAX_PIXELS, open_image

        with tempfile.TemporaryDirectory() as tmp:
            for size in ((1203, 761), (400, 300), (2600, 1700)):
                path = Path(tmp) / f"{size[0]}x{size[1]}.png"
                image = Image.effect_noise(size, 64).convert("RGB")
                image.save(path)
                ours, metrics = prepare_image(path, max_pixels=KIE_MAX_PIXELS)
                lora = open_image(path, KIE_MAX_PIXELS)
                self.assertEqual(ours.size, lora.size)
                self.assertEqual(ours.tobytes(), lora.tobytes())
                self.assertLessEqual(ours.width * ours.height, KIE_MAX_PIXELS)
                self.assertEqual(metrics["client_pixel_budget"], KIE_MAX_PIXELS)
            plain, metrics = prepare_image(Path(tmp) / "1203x761.png")
            self.assertEqual(plain.size, (1203, 761))          # no budget: unchanged below MAX_IMAGE_SIDE
            self.assertIsNone(metrics["client_pixel_budget"])


class ManifestTest(unittest.TestCase):
    def test_whole_card_manifest(self):
        from baseline.idspace.scripts.evaluate_vllm import PROMPT, make_benchmark_manifest, task_settings
        from kie_task import KIE_PROMPT

        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "a.png"
            image.write_bytes(b"x")
            rows = [{"image": str(image), "target": {"surname": "A"}, "country": "ALB"}]
            card = task_settings("whole_card")
            self.assertEqual(card["mm_processor_kwargs"], {"max_slice_nums": 1})
            sample = make_benchmark_manifest(rows, Path(tmp), Path(tmp) / "m.jsonl", card)[0]
            self.assertEqual(sample["prompt"], KIE_PROMPT)
            self.assertEqual(sample["max_pixels"], 262144)
            legacy = make_benchmark_manifest(rows, Path(tmp), Path(tmp) / "l.jsonl")[0]
            self.assertEqual(legacy["prompt"], PROMPT)
            self.assertNotIn("max_pixels", legacy)


class ArgsTest(unittest.TestCase):
    def test_mm_processor_kwargs(self):
        from baseline.harness.run_benchmark import parse_args
        with tempfile.TemporaryDirectory() as tmp:
            base = ["--manifest", "m", "--output", str(Path(tmp) / "out"), "--model", tmp]
            self.assertEqual(json.loads(parse_args(base + ["--mm-processor-kwargs", '{"max_slice_nums":1}'])
                                        .mm_processor_kwargs), {"max_slice_nums": 1})
            self.assertIsNone(parse_args(base).mm_processor_kwargs)
            for bad in ("[1]", "nope"):
                with self.assertRaises(SystemExit):
                    parse_args(base + ["--mm-processor-kwargs", bad])


class ScoreTest(unittest.TestCase):
    def test_whole_card_scoring(self):
        script = REPO / "baseline" / "idspace" / "scripts" / "score_json.py"
        target = {"surname": "Doe", "date_of_issue": "2021-01-26", "issuing_country": "ALB",
                  "document_type": "identity_card", "place_of_birth": None}
        prediction = {"surname": "Doe", "date_of_issue": "26.01.2021", "issuing_country": "ALB",
                      "document_type": "ID"}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "pred").mkdir()
            (tmp / "pred" / "s0.md").write_text(json.dumps(prediction), encoding="utf-8")
            (tmp / "m.jsonl").write_text(json.dumps({"sample_id": "s0", "images": ["a.png"],
                                                     "ground_truth_fields": target}) + "\n", encoding="utf-8")
            for task, total, correct in (("whole_card", 4, 3), ("idspace", 1, 1)):
                out = tmp / f"{task}.json"
                subprocess.run([sys.executable, str(script), "--manifest", str(tmp / "m.jsonl"),
                                "--predictions", str(tmp / "pred"), "--output", str(out), "--task", task], check=True)
                metrics = json.loads(out.read_text(encoding="utf-8"))["metrics"]["counts"]
                # whole_card: surname, date_of_issue (day-first normalized), issuing_country right; document_type
                # wrong; null place_of_birth not scored. idspace: only surname is a scored key here.
                self.assertEqual((metrics["ground_truth_fields"], metrics["correct_fields"]), (total, correct), task)


if __name__ == "__main__":
    unittest.main()
