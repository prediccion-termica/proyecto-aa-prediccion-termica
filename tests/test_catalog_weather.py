"""Pruebas sintéticas del catálogo de metadatos y de la meteorología (no necesitan IDEAL)."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal.catalog import FIELDS, build_catalog, dictionary_markdown  # noqa: E402
from ideal.weather import aggregate_weather, feeds  # noqa: E402


def write_metadata(d: Path) -> None:
    pd.DataFrame(
        {
            "homeid": [1, 2],
            "install_type": ["enhanced", "standard"],
            "location": ["Edinburgh", "Fife"],
            "residents": [2, 0],
            "hometype": ["flat", "house_or_bungalow"],
            "build_era": ["1850-1899", "1965-1980"],
            "new_build_year": [None, None],
            "occupied_days": [5, 7],
            "occupied_nights": [7, 7],
            "entry_floor": ["1st", "Ground"],
            "urban_rural_class": [1, 6],
        }
    ).to_csv(d / "home.csv", index=False)
    pd.DataFrame(
        {
            "roomid": [10, 11, 20],
            "homeid": [1, 1, 2],
            "type": ["livingroom", "bedroom", "kitchen"],
            "storey": [0, 0, 0],
            "externalwindows": [1, 0, 1],
            "externaldoors": [0, 0, 1],
            "externalwalls": [2, 1, 1],
            "floorarea": [200, 125, 0],  # décimas de m²; 0 = sin dato
            "height": [250, 240, 230],  # cm
            "radiators": [1, 1, 0],
            "trvs": ["All", None, None],
            "clothesdrying": ["never", "often", "unknown"],
            "windowsopen": [1, 1, 0],
            "thermostat": [1, 0, 0],
        }
    ).to_csv(d / "room.csv", index=False)
    pd.DataFrame(
        {
            "sensorid": [100, 101, 200],
            "sensorboxid": [7, 8, 9],
            "type": ["temperature", "clamp_temperature", "gas"],
            "unit": ["0.1C", "0.1C", "1Wh"],
            "status": ["active", "active", "faulty"],
            "roomid": [10, 10, 20],
            "subcircuit_type": [None, None, None],
        }
    ).to_csv(d / "sensor.csv", index=False)
    pd.DataFrame(
        {
            "sensorboxid": [7, 8, 9],
            "sensorbox_type": ["room", "clamp", "gas"],
            "function": [None, "Radiator", None],
            "clamp1pipe": [None, "RadiatorInput", None],
            "clamp2pipe": [None, "RadiatorOutput", None],
            "applianceid": [0, 0, 0],
            "temperatureInaccuracy": [1, 0, 0],
            "onMainThermostat": [0, 0, 0],
            "heightfromfloor": [150, 0, 0],
            "hasTRV": [None, 1, None],
        }
    ).to_csv(d / "sensorbox.csv", index=False)
    pd.DataFrame(
        {"applianceid": [1, 2], "homeid": [1, 2], "roomid": [10, 20], "applianceclass": ["heating", "food"], "powertype": ["gas", "electric"], "appliancetype": ["gasfire", "kettle"], "number": [1, 1]}
    ).to_csv(d / "appliance.csv", index=False)
    pd.DataFrame({"otherapplianceid": [1], "homeid": [2], "appliance_name": ["electric_heater"], "number": [1]}).to_csv(d / "other_appliance.csv", index=False)
    pd.DataFrame(
        {
            "feedid": [1, 2, 3],
            "weather_type": ["temperature", "conditions", "humidity"],
            "locationid": ["Edinburgh"] * 3,
            "unit": ["0.1C", "text", "0.1%"],
            "source": ["X"] * 3,
            "url": ["http://example.invalid/api/CLAVESECRETA/x.json"] * 3,
        }
    ).to_csv(d / "weatherfeed.csv", index=False)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        write_metadata(self.dir)
        self.c = build_catalog(self.dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_units_and_missing(self):
        rooms = self.c["rooms"].set_index("roomid")
        self.assertAlmostEqual(rooms.loc[10, "floor_area_m2"], 20.0)
        self.assertAlmostEqual(rooms.loc[10, "height_m"], 2.5)
        self.assertAlmostEqual(rooms.loc[10, "volume_m3"], 50.0)
        self.assertTrue(pd.isna(rooms.loc[20, "floor_area_m2"]))  # 0 en origen = sin dato
        self.assertTrue(pd.isna(rooms.loc[20, "volume_m3"]))

    def test_home_totals_are_missing_if_any_room_is_missing(self):
        homes = self.c["homes"].set_index("homeid")
        self.assertAlmostEqual(homes.loc[1, "floor_area_m2"], 32.5)
        self.assertTrue(pd.isna(homes.loc[2, "floor_area_m2"]))
        self.assertTrue(pd.isna(homes.loc[2, "residents"]))  # 0 residentes = sin dato
        self.assertTrue(bool(homes.loc[1, "has_gasfire"]))
        self.assertTrue(bool(homes.loc[2, "has_electric_heater"]))  # de other_appliance
        self.assertEqual(int(homes.loc[1, "n_radiator_rooms"]), 2)

    def test_sensors_joined(self):
        s = self.c["sensors"].set_index("sensorid")
        self.assertEqual(int(s.loc[100, "homeid"]), 1)
        self.assertTrue(bool(s.loc[100, "temperature_inaccurate"]))
        self.assertEqual(s.loc[101, "clamp1_pipe"], "RadiatorInput")
        self.assertTrue(pd.isna(s.loc[100, "applianceid"]))

    def test_columns_match_dictionary(self):
        for table in ("homes", "rooms", "sensors", "appliances"):
            self.assertEqual(list(self.c[table].columns), [f.name for f in FIELDS[table]])
        md = dictionary_markdown()
        self.assertIn("| `floor_area_m2` |", md)

    def test_weather_feed_table_has_no_url(self):
        f = feeds(self.dir)
        self.assertNotIn("url", f.columns)
        self.assertNotIn("CLAVESECRETA", f.to_csv())


class WeatherTests(unittest.TestCase):
    def test_aggregation_units_last_and_unknown_feeds(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write_metadata(d)
            csv = io.StringIO(
                "feedid,time,value\n"
                "1,2017-01-01 00:00:02,112\n"
                "3,2017-01-01 00:00:02,690\n"
                "2,2017-01-01 00:00:02,Cloudy\n"
                "1,2017-01-01 00:10:00,100\n"
                "2,2017-01-01 00:10:00,Clear\n"
                "9,2017-01-01 00:10:00,55\n"  # feed sin metadatos: se excluye
                "1,2017-01-01 00:15:00,90\n"
            )
            w, summary = aggregate_weather(csv, feeds(d))
        self.assertEqual(summary["unknown_feeds"], [9])
        self.assertEqual(summary["unknown_feed_rows"], 1)
        b0 = 1483228800  # 2017-01-01 00:00 UTC
        r = w.set_index("bin_start").loc[b0]
        self.assertAlmostEqual(r.temperature_c_mean, 10.6)
        self.assertAlmostEqual(r.temperature_c_last, 10.0)
        self.assertEqual(int(r.temperature_c_n), 2)
        self.assertAlmostEqual(r.humidity_pct_mean, 69.0)
        self.assertEqual(r.conditions_last, "Clear")
        self.assertAlmostEqual(w.set_index("bin_start").loc[b0 + 900].temperature_c_last, 9.0)


if __name__ == "__main__":
    unittest.main()