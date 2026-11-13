"""Comprobaciones analíticas de unidades, energía, huecos y bloques."""

from datetime import datetime, timedelta
import io
from pathlib import Path
import sys
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.aggregate import aggregate, parse_name

BASE = 1577836800


def csv_rows(samples):
    origin = datetime(2020, 1, 1)
    return "".join(f"{origin + timedelta(seconds=t):%Y-%m-%d %H:%M:%S},{value}\n"
                   for t, value in samples)


class AggregateTests(unittest.TestCase):
    def run_aggregate(self, samples, kind, **kwargs):
        return aggregate(io.StringIO(csv_rows(samples)), kind, **kwargs)

    def test_parse_name(self):
        sensor = parse_name("sensordata/home105_kitchen1110_sensor5283_electric-appliance_kettle.csv.gz")
        self.assertEqual((sensor.homeid, sensor.roomtype, sensor.roomid, sensor.sensorid,
                          sensor.boxtype, sensor.sensortype),
                         (105, "kitchen", 1110, "5283", "electric-appliance", "kettle"))
        self.assertEqual(parse_name("home1_living-room22_sensor4385c4390_mains_power.csv").sensorid,
                         "4385c4390")
        for name in ("license.txt", "sensordata/", "weather.csv.gz", "home1_bad.csv"):
            self.assertIsNone(parse_name(name))

    def test_instant_scaling_last_and_no_empty_bins(self):
        frame, summary = self.run_aggregate([(0, 200), (60, 220), (899, 210), (2700, 190)], "instant")
        first = frame.iloc[0]
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.bin_start.tolist(), [BASE, BASE + 2700])
        self.assertEqual((first["n"], first["mean"], first["min"], first["max"], first["last"],
                          first["last_offset_s"]), (3, 21, 20, 22, 21, 899))
        self.assertEqual(str(frame.n.dtype), "int32")
        self.assertEqual(str(frame.bin_start.dtype), "int64")
        self.assertEqual((summary["rows_read"], summary["first_ts"], summary["last_ts"]),
                         (4, BASE, BASE + 2700))

    def test_power_one_hour_exact_energy(self):
        frame, _ = self.run_aggregate([(t, 1000) for t in range(3600)], "power", max_hold_s=10)
        self.assertEqual(frame.energy_wh.tolist(), [250.0] * 4)
        self.assertEqual(frame.covered_s.tolist(), [900.0] * 4)
        self.assertEqual(frame.n.tolist(), [900] * 4)
        self.assertEqual(frame.energy_wh.sum() / 1000, 1.0)

    def test_gap_limits_coverage(self):
        frame, _ = self.run_aggregate([(0, 1000), (100, 2000)], "power", max_hold_s=10)
        self.assertEqual(frame.covered_s.sum(), 20)
        self.assertAlmostEqual(frame.energy_wh.sum(), 1000 * 10 / 3600 + 2000 * 10 / 3600)

    def test_crossing_boundary_and_final_tail(self):
        frame, _ = self.run_aggregate([(890, 3600), (920, 0)], "power", max_hold_s=30)
        self.assertEqual(frame.energy_wh.tolist(), [10, 20])
        self.assertEqual(frame.covered_s.tolist(), [10, 50])
        self.assertEqual(frame.max_w.tolist(), [3600, 3600])
        frame, _ = self.run_aggregate([(899, 3600)], "power", max_hold_s=3720)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.energy_wh.sum(), 1)

    def test_appliance_on_change_and_coverage_only_bin(self):
        frame, _ = self.run_aggregate([(0, 0), (600, 2000), (2700, 0)], "power", max_hold_s=3720)
        self.assertEqual(frame.n.tolist(), [2, 0, 0, 1])
        self.assertAlmostEqual(frame.energy_wh.sum(), 2000 * 2100 / 3600)
        self.assertEqual(frame.covered_s.tolist(), [900] * 4)
        self.assertEqual(frame.max_w.tolist(), [2000, 2000, 2000, 0])

    def test_pulse_late_reading_is_not_spread(self):
        frame, _ = self.run_aggregate([(0, 5), (899, 10), (7200, 100)], "pulse")
        self.assertEqual(frame.energy_wh.tolist(), [15, 100])
        self.assertEqual(frame.n.tolist(), [2, 1])
        self.assertEqual(frame.bin_start.tolist(), [BASE, BASE + 7200])

    def test_weather(self):
        frame, _ = self.run_aggregate([(0, 100), (900, 150)], "weather_num", scale=0.01)
        self.assertEqual(frame["mean"].tolist(), [1, 1.5])
        frame, _ = self.run_aggregate([(0, "north"), (60, "south"), (900, "clear")], "weather_text")
        self.assertEqual(frame["last"].tolist(), ["south", "clear"])
        self.assertEqual(frame.n.tolist(), [2, 1])

    def test_same_results_for_chunks_including_duplicate(self):
        samples = [(i * 67, i % 13) for i in range(40)]
        samples.insert(7, (samples[6][0], 200))
        samples.insert(14, (samples[13][0], 400))
        for kind in ("instant", "power", "pulse", "weather_num", "weather_text"):
            with self.subTest(kind=kind):
                args = {"max_hold_s": 120} if kind == "power" else {}
                large, ls = self.run_aggregate(samples, kind, chunksize=1000, **args)
                small, ss = self.run_aggregate(samples, kind, chunksize=7, **args)
                assert_frame_equal(large, small, atol=1e-10, rtol=1e-12)
                self.assertEqual(ls, ss)
                self.assertEqual(ls["discarded"]["duplicate"], 2)

    def test_malformed_numeric_backwards_and_duplicates(self):
        text = csv_rows([(0, 100), (10, 200), (5, 999), (10, 300)])
        text += "sin coma\n2020-01-01 00:00:11,1,extra\nfecha,1\n"
        text += "2020-01-01 00:00:12,abc\n2020-01-01 00:00:13,inf\n\n"
        text += csv_rows([(20, 400)])
        for size in (1, 7, 1000):
            frame, summary = aggregate(io.StringIO(text), "instant", chunksize=size)
            self.assertEqual(summary["rows_read"], 11)
            self.assertEqual(summary["discarded"], {"malformed": 3, "invalid_timestamp": 1,
                                                  "non_numeric": 2, "backward": 1, "duplicate": 1})
            self.assertEqual(summary["anomalies"], 8)
            self.assertEqual(frame.n.tolist(), [3])
            self.assertAlmostEqual(frame.iloc[0]["mean"], 80 / 3)

    def test_empty_invalid_and_quoted_csv(self):
        for text in ("", "bad\n", "bad,notnumeric\n"):
            frame, summary = aggregate(io.StringIO(text), "power", max_hold_s=10)
            self.assertTrue(frame.empty)
            self.assertIsNone(summary["first_ts"])
        frame, _ = aggregate(io.StringIO('2020-01-01 00:00:00,"rain, heavy"\n'), "weather_text")
        self.assertEqual(frame.iloc[0]["last"], "rain, heavy")

    def test_power_duplicate_last_value_applies_to_whole_hold(self):
        frame, summary = self.run_aggregate([(0, 0), (0, 3600), (10, 0)], "power",
                                            max_hold_s=10, chunksize=1)
        self.assertEqual(frame.energy_wh.sum(), 10)
        self.assertEqual(frame.n.sum(), 2)
        self.assertEqual(summary["discarded"]["duplicate"], 1)

    def test_bad_parameters(self):
        for args in ({"kind": "unknown"}, {"kind": "power"},
                     {"kind": "instant", "scale": float("inf")},
                     {"kind": "instant", "chunksize": 0}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                aggregate(io.StringIO(""), **args)


if __name__ == "__main__":
    unittest.main()