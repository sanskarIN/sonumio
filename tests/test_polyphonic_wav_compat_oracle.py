"""Independent no-audio-import check for the score PCM24 scale adapter."""
import ast
import math
from pathlib import Path
import random
import struct
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "src/sonumio/audio_core/polyphonic_wav_export.py"


def literal_gain():
    """Read only the numeric literal ratio; do not import or execute the adapter."""
    tree = ast.parse(SOURCE.read_bytes())
    found = [n.value for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "PCM24_LEGACY_GAIN" for t in n.targets)]
    assert len(found) == 1
    ratio = found[0]
    assert isinstance(ratio, ast.BinOp) and isinstance(ratio.op, ast.Div)
    return ast.literal_eval(ratio.left) / ast.literal_eval(ratio.right)


def old_score_code(x):
    return round(x * 8388607)


def reference_stream_code(x, gain):
    return min(8388607, max(-8388608, round((x * gain) * 8388608)))


class CompatOracle(unittest.TestCase):
    def test_known_signed_rails_and_neutral_samples(self):
        gain = literal_gain()
        for value, expected in ((-1., -8388607), (-.5, -4194304), (-0., 0),
                                (0., 0), (.5, 4194304), (1., 8388607)):
            encoded = reference_stream_code(value, gain).to_bytes(3, "little", signed=True)
            self.assertEqual(encoded, expected.to_bytes(3, "little", signed=True))
            self.assertEqual(reference_stream_code(value, gain), old_score_code(value))

    def test_half_code_boundaries_and_neighboring_floats(self):
        gain = literal_gain()
        for n in (-8388607, -4194304, -131073, -3, -2, -1, 0, 1, 2, 33, 4194303, 8388606):
            center = (n + .5) / 8388607
            for x in (math.nextafter(center, -math.inf), center, math.nextafter(center, math.inf)):
                self.assertEqual(reference_stream_code(x, gain), old_score_code(x))

    def test_seeded_range_and_subnormal_near_zero(self):
        gain = literal_gain()
        rng = random.Random(5361)
        values = [rng.uniform(-1.0, 1.0) for _ in range(512)]
        values += [math.nextafter(0.0, 1.0), math.nextafter(0.0, -1.0)]
        for x in values:
            a = struct.pack("<i", old_score_code(x))[:3]
            b = struct.pack("<i", reference_stream_code(x, gain))[:3]
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
