"""No audio engine or installed-package imports for the listening harness controls."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qualify_polyphonic_listening.py"
SPEC = importlib.util.spec_from_file_location("qualify_polyphonic_listening", SCRIPT)
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)


class ListeningHarnessTests(unittest.TestCase):
    def test_pair_changes_only_its_advertised_variable(self):
        for mode in HARNESS.MODES:
            with self.subTest(mode=mode):
                a, b = HARNESS.pair(mode)
                expected = deepcopy(a)
                if mode == "sustain":
                    self.assertLess(b["notes"][0]["stop"], a["notes"][0]["stop"])
                    expected["notes"][0]["stop"] = b["notes"][0]["stop"]
                elif mode == "fm":
                    self.assertGreater(b["timbres"]["fm_keys"]["index"], 0)
                    expected["timbres"]["fm_keys"]["index"] = b["timbres"]["fm_keys"]["index"]
                elif mode == "filter":
                    self.assertGreater(b["timbres"]["sub_bass"]["cutoff_hz"], 1000)
                    expected["timbres"]["sub_bass"]["cutoff_hz"] = b["timbres"]["sub_bass"]["cutoff_hz"]
                elif mode == "reverb":
                    self.assertEqual(b["reverb_bus"]["tail_frames"], HARNESS.TAIL)
                    self.assertNotIn("delay_bus", b)
                    expected["reverb_bus"] = b["reverb_bus"]
                elif mode == "compressor":
                    self.assertNotIn("compressor_bus", a)
                    self.assertEqual(b["compressor_bus"]["ratio"], 4.0)
                    expected["compressor_bus"] = b["compressor_bus"]
                self.assertEqual(expected, b)

    def test_plan_only_emits_identical_scores_and_correct_frame_expectations(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for mode in HARNESS.MODES:
                a, b = HARNESS.run_mode(None, root, mode, plan_only=True)
                for row in (a, b):
                    blob = (root / row["score"]).read_bytes()
                    score = json.loads(blob)
                    self.assertEqual(row["expected_clipping"], 0)
                    self.assertEqual(row["score_sha256"], HARNESS._digest(blob))
                    self.assertEqual(row["expected_sample_rate"], 24000)
                    self.assertEqual(row["expected_frames"], score["duration_frames"] +
                                     score.get("reverb_bus", {}).get("tail_frames", 0))
                    self.assertNotIn("elapsed_seconds", row)
                self.assertEqual("--wav-format" in b["arguments"], mode == "pcm24")
                self.assertNotEqual(a["block_frames"], b["block_frames"])
                self.assertEqual(a["score_sha256"] == b["score_sha256"], mode == "pcm24")
            self.assertEqual(len(list(root.glob("*.json"))), 12)
            self.assertEqual(list(root.glob("*.wav")), [])

    @staticmethod
    def wav(code):
        frames = 12000
        payload = (code.to_bytes(3, "little", signed=True) + bytes(3)) * frames
        return (b"RIFF" + struct.pack("<I", len(payload) + 36) + b"WAVEfmt " +
                struct.pack("<IHHIIHH", 16, 1, 2, 24000, 144000, 6, 24) +
                b"data" + struct.pack("<I", len(payload)) + payload)

    def test_pcm_oracle_independently_checks_signed_values_geometry_headroom(self):
        valid = self.wav(-(2**22))
        result = HARNESS.pcm_metrics(valid, 12000)
        self.assertEqual(result["peak"], .5)
        self.assertAlmostEqual(result["rms"], .5 / (2 ** .5))
        for raw, frames in ((valid[:-1], 12000), (valid, 12001), (self.wav(-8388608), 12000),
                            (self.wav(0), 12000), (valid[:24] + bytes(4) + valid[28:], 12000),
                            (valid[:40] + bytes(4) + valid[44:], 12000)):
            with self.assertRaises(ValueError):
                HARNESS.pcm_metrics(raw, frames)
