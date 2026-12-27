import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import model_fit as mf

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "model_fit.py"

BASE = dict(params_b=8.0, bits=16, layers=32, hidden=4096, heads=32,
            context=8192, vram_gb=24.0)


def run_cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True, timeout=30)


def results(**changes):
    return mf.estimate(**{**BASE, **changes})["results"]


class MathTests(unittest.TestCase):
    def test_weights_at_different_bits(self):
        self.assertAlmostEqual(mf.weights_gb(8, 16), 16.0)
        self.assertAlmostEqual(mf.weights_gb(8, 8), 8.0)
        self.assertAlmostEqual(mf.weights_gb(8, 4.5), 4.5)

    def test_kv_cache(self):
        self.assertEqual(mf.kv_cache_bytes(32, 32, 128, 8192), 4294967296)
        self.assertAlmostEqual(results()["kv_cache_gb"], 4.294967296)

    def test_batch_and_kv_bytes_scale_kv(self):
        one = results()["kv_cache_gb"]
        self.assertAlmostEqual(results(batch=4)["kv_cache_gb"], 4 * one)
        self.assertAlmostEqual(results(kv_bytes=1)["kv_cache_gb"], one / 2)

    def test_gqa_shrinks_kv_only(self):
        full, gqa = results(), results(kv_heads=8)
        self.assertAlmostEqual(gqa["kv_cache_gb"], full["kv_cache_gb"] / 4)
        self.assertEqual(gqa["head_dim"], full["head_dim"])
        self.assertEqual(gqa["weights_gb"], full["weights_gb"])

    def test_overhead_applies_to_weights_and_kv(self):
        r = results(overhead_pct=10)
        base = r["weights_gb"] + r["kv_cache_gb"]
        self.assertAlmostEqual(r["total_gb"], base * 1.10)
        self.assertAlmostEqual(r["overhead_gb"], base * 0.10)
        self.assertAlmostEqual(r["headroom_gb"], 24.0 - r["total_gb"])

    def test_max_context_boundary(self):
        for changes in ({}, {"batch": 3}, {"overhead_pct": 0}, {"kv_heads": 8},
                        {"vram_gb": 80.0, "kv_bytes": 1}):
            with self.subTest(**changes):
                longest = results(**changes)["max_context"]
                self.assertGreater(longest, 0)
                self.assertTrue(results(**changes, context=longest)["fits"])
                self.assertFalse(results(**changes, context=longest + 1)["fits"])

    def test_max_context_when_limit_is_exactly_the_total(self):
        for context in (1, 7, 4096, 8191, 100003):
            with self.subTest(context=context):
                total = results(context=context)["total_gb"]
                r = results(context=context, vram_gb=total)
                self.assertTrue(r["fits"])
                self.assertEqual(r["max_context"], context)

    def test_max_context_is_zero_when_weights_do_not_fit(self):
        r = results(vram_gb=10.0)
        self.assertFalse(r["fits"])
        self.assertEqual(r["max_context"], 0)
        self.assertLess(r["headroom_gb"], 0)

    def test_head_dim_must_divide_evenly(self):
        with self.assertRaisesRegex(ValueError, "not divisible"):
            results(hidden=4097)

    def test_bad_values_raise(self):
        for changes in ({"params_b": 0}, {"bits": -1}, {"context": 0},
                        {"batch": 0}, {"heads": 0}, {"kv_heads": 0},
                        {"kv_heads": 64}, {"overhead_pct": -5},
                        {"vram_gb": float("nan")}, {"params_b": float("inf")},
                        {"context": 10 ** 400}):
            with self.subTest(changes=list(changes)):
                with self.assertRaises(ValueError):
                    results(**changes)


class CliTests(unittest.TestCase):
    def report(self, *args):
        proc = run_cli(*args, "--json")
        self.assertIn(proc.returncode, (0, 1), proc.stderr)
        return proc.returncode, json.loads(proc.stdout)

    def test_presets_fill_architecture(self):
        for name, preset in mf.PRESETS.items():
            with self.subTest(preset=name):
                _, out = self.report("--preset", name, "--bits", "4.5",
                                     "--context", "4096", "--vram-gb", "48")
                for key, value in preset.items():
                    self.assertEqual(out["inputs"][key], value)
                self.assertEqual(out["inputs"]["kv_heads"], preset.get("kv_heads", preset["heads"]))

    def test_explicit_flags_override_preset(self):
        _, out = self.report("--preset", "llm-jp-8b", "--layers", "10",
                             "--kv-heads", "8", "--bits", "8",
                             "--context", "1000", "--vram-gb", "24")
        self.assertEqual(out["inputs"]["layers"], 10)
        self.assertEqual(out["inputs"]["kv_heads"], 8)
        self.assertEqual(out["inputs"]["hidden"], 4096)

    def test_json_shape(self):
        code, out = self.report("--preset", "llm-jp-8b", "--bits", "16",
                                "--context", "8192", "--vram-gb", "24")
        self.assertEqual(code, 0)
        self.assertEqual(set(out), {"inputs", "results"})
        self.assertEqual(set(out["inputs"]), {
            "params_b", "bits", "layers", "hidden", "heads", "kv_heads",
            "context", "batch", "kv_bytes", "overhead_pct", "vram_gb"})
        self.assertEqual(set(out["results"]), {
            "head_dim", "weights_gb", "kv_cache_gb", "overhead_gb",
            "total_gb", "headroom_gb", "fits", "max_context"})

    def test_exit_codes(self):
        common = ["--preset", "llm-jp-8b", "--bits", "16", "--context", "8192"]
        fit = run_cli(*common, "--vram-gb", "24")
        self.assertEqual(fit.returncode, 0)
        self.assertIn("Verdict:      FIT", fit.stdout)
        no_fit = run_cli(*common, "--vram-gb", "16")
        self.assertEqual(no_fit.returncode, 1)
        self.assertIn("DOES NOT FIT", no_fit.stdout)

    def test_bad_input_exits_2(self):
        cases = {
            "uneven head dim": ["--preset", "llm-jp-8b", "--hidden", "4097",
                                "--bits", "16", "--context", "8", "--vram-gb", "24"],
            "missing arch": ["--bits", "16", "--context", "8", "--vram-gb", "24"],
            "not a number": ["--preset", "llm-jp-8b", "--bits", "x",
                             "--context", "8", "--vram-gb", "24"],
        }
        for name, args in cases.items():
            with self.subTest(name):
                proc = run_cli(*args)
                self.assertEqual(proc.returncode, 2)
                self.assertNotIn("Traceback", proc.stderr)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class PageParityTests(unittest.TestCase):
    def test_javascript_matches_python(self):
        page = (HERE / "index.html").read_text(encoding="utf-8")
        block = page.split("// MATH-START", 1)[1].split("// MATH-END", 1)[0]
        block = block.split("\n", 1)[1]  # drop the rest of the marker line
        cases = []
        for preset in mf.PRESETS.values():
            for bits in (16, 8, 4.5):
                for vram in (4.0, 24.0, 80.0):
                    for batch, kv_heads in ((1, preset["heads"]), (4, 8)):
                        cases.append(dict(preset, bits=bits, vram_gb=vram,
                                          batch=batch, kv_heads=kv_heads,
                                          context=8192, kv_bytes=2,
                                          overhead_pct=5))
        script = (block + "\nconsole.log(JSON.stringify({presets: PRESETS, out: "
                  + json.dumps(cases) + ".map(estimate)}));")
        proc = subprocess.run(["node", "-"], input=script, capture_output=True,
                              text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["presets"], mf.PRESETS)
        for case, js in zip(cases, data["out"]):
            py = mf.estimate(**case)["results"]
            for key, value in py.items():
                with self.subTest(case=case, key=key):
                    self.assertAlmostEqual(js[key], value, places=9)


if __name__ == "__main__":
    unittest.main()
