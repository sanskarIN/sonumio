"""Independent RIFF checks; directly runnable without NumPy or Sonumio imports."""
from pathlib import Path
import runpy
import struct
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "src/sonumio/audio_core/wave_float_layout.py"
HEADER = runpy.run_path(str(SOURCE))["float32_header"]


def read_chunks(blob):
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("not a RIFF WAVE")
    if int.from_bytes(blob[4:8], "little") + 8 != len(blob):
        raise ValueError("container length mismatch")
    pos = 12
    while pos < len(blob):
        if pos + 8 > len(blob):
            raise ValueError("truncated chunk header")
        count = int.from_bytes(blob[pos+4:pos+8], "little")
        end = pos + 8 + count
        after = end + (count % 2)
        if after > len(blob):
            raise ValueError("truncated chunk")
        yield blob[pos:pos+4], blob[pos+8:end]
        pos = after


class RiffFloatOracle(unittest.TestCase):
    def test_literal_mono_sample_header(self):
        # 48 kHz, one lane, one 4-byte sample: 54-byte RIFF body.
        expected = bytes.fromhex(
            "52494646 36000000 57415645 "
            "666d7420 12000000 0300 0100 80bb0000 00ee0200 0400 2000 0000 "
            "66616374 04000000 01000000 "
            "64617461 04000000"
        )
        self.assertEqual(HEADER(48000, 1, 1), expected)
        self.assertEqual(len(expected), 58)

    def test_stereo_fact_is_frame_count_and_sizes_cover_known_data(self):
        frames, channels, rate = 3, 2, 24000
        payload = struct.pack("<ffffff", -.5, .25, -0.0, 1.0, .5, -1.)
        layout = list(read_chunks(HEADER(rate, channels, frames) + payload))
        self.assertEqual([kind for kind, _ in layout], [b"fmt ", b"fact", b"data"])
        fmt, fact, data = (body for _, body in layout)
        self.assertEqual(struct.unpack("<HHIIHHH", fmt), (3, 2, 24000, 192000, 8, 32, 0))
        self.assertEqual(int.from_bytes(fact, "little"), frames)
        self.assertEqual(data, payload)

    def test_width_overflow_without_allocating_the_payload(self):
        largest_mono = ((1 << 32) - 1 - 50) // 4
        header = HEADER(48000, 1, largest_mono)
        self.assertEqual(int.from_bytes(header[-4:], "little"), largest_mono * 4)
        with self.assertRaises(ValueError):
            HEADER(48000, 1, largest_mono + 1)
        with self.assertRaises(ValueError):
            HEADER(2**32, 2, 1)

    def test_geometry_rejects_invalid_or_ambiguous_types(self):
        for geometry in ((True, 1, 1), (48000, 8, 1), (48000, 1, 0), (48000, 2, 1.5)):
            with self.subTest(geometry=geometry):
                with self.assertRaises(ValueError):
                    HEADER(*geometry)

    def test_oracle_rejects_wrong_riff_size_and_truncated_data(self):
        valid = HEADER(48000, 1, 1) + b"\0" * 4
        with self.assertRaises(ValueError):
            list(read_chunks(valid[:-1]))
        broken = bytearray(valid)
        broken[-8:-4] = (8).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            list(read_chunks(bytes(broken)))


if __name__ == "__main__":
    unittest.main()
