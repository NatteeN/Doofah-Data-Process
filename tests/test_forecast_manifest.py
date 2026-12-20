import unittest

from forecast_manifest import build_asset_manifest


class ForecastManifestTests(unittest.TestCase):

    def setUp(self):
        self.outputs = {
            "3": [
                "tp_3_grid.json",
                "tp_3.geojson",
                "ws_3_grid.json",
                "ws_dir_3_grid.json",
                "ws100_3_grid.json",
                "ws100_dir_3_grid.json",
            ],
            "6": [
                "tp_6_grid.json",
                "tp_6.geojson",
                "ws_6_grid.json",
                "ws_dir_6_grid.json",
                "msl_diff_6_grid.json",
            ],
        }

        self.tiles = [
            "ts_0_0_grid.json",
            "ts_0_1_grid.json",
        ]

        self.stored = ["tp3h", "2t", "msl", "ws", "10fg", "rh"]
        self.available = ["tp3h", "2t", "msl", "ws", "rh"]

    def build(self, **overrides):
        args = {
            "completed_step_outputs": self.outputs,
            "expected_leads": [3, 6],
            "tile_filenames": self.tiles,
            "series_steps": [3, 6],
            "tile_size": 20,
            "grid_width": 40,
            "grid_height": 20,
            "stored_parameter_ids": self.stored,
            "available_parameter_ids": self.available,
        }
        args.update(overrides)
        return build_asset_manifest(**args)

    def test_builds_assets_by_lead(self):
        manifest = self.build()

        lead3 = manifest["assets_by_lead"]["3"]

        self.assertEqual(lead3["scalar_grids"]["tp"], "tp_3_grid.json")
        self.assertEqual(lead3["geojson"]["tp"], "tp_3.geojson")
        self.assertEqual(
            lead3["wind_direction_grids"]["ws"],
            "ws_dir_3_grid.json",
        )
        self.assertIn("ws100", lead3["scalar_grids"])

    def test_keeps_optional_assets_per_lead(self):
        manifest = self.build()

        self.assertNotIn(
            "msl_diff",
            manifest["assets_by_lead"]["3"]["scalar_grids"],
        )
        self.assertEqual(
            manifest["assets_by_lead"]["6"]["scalar_grids"]["msl_diff"],
            "msl_diff_6_grid.json",
        )

    def test_lists_union_of_available_scalar_parameters(self):
        manifest = self.build()

        self.assertEqual(
            manifest["available_scalar_parameters"],
            ["msl_diff", "tp", "ws", "ws100"],
        )

    def test_builds_complete_tile_layout(self):
        point_series = self.build()["point_series"]

        self.assertEqual(point_series["tile_rows"], 1)
        self.assertEqual(point_series["tile_columns"], 2)
        self.assertEqual(point_series["tile_count"], 2)
        self.assertEqual(
            [tile["path"] for tile in point_series["tiles"]],
            ["tiles/ts_0_0_grid.json", "tiles/ts_0_1_grid.json"],
        )

    def test_preserves_stored_and_available_parameters_separately(self):
        point_series = self.build()["point_series"]

        self.assertIn("10fg", point_series["stored_parameters"])
        self.assertNotIn("10fg", point_series["available_parameters"])
        self.assertIn("rh", point_series["stored_parameters"])
        self.assertIn("rh", point_series["available_parameters"])

    def test_rejects_missing_lead_manifest(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.build(completed_step_outputs={"3": self.outputs["3"]})

    def test_rejects_filename_from_another_lead(self):
        outputs = dict(self.outputs)
        outputs["3"] = ["tp_6_grid.json"]

        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.build(completed_step_outputs=outputs)

    def test_rejects_unsafe_filename(self):
        outputs = dict(self.outputs)
        outputs["3"] = ["../tp_3_grid.json"]

        with self.assertRaisesRegex(ValueError, "unsafe filename"):
            self.build(completed_step_outputs=outputs)

    def test_rejects_incomplete_tile_coverage(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.build(tile_filenames=["ts_0_0_grid.json"])

    def test_rejects_duplicate_tile(self):
        with self.assertRaisesRegex(ValueError, "duplicate filenames"):
            self.build(
                tile_filenames=[
                    "ts_0_0_grid.json",
                    "ts_0_0_grid.json",
                ]
            )

    def test_rejects_misaligned_point_series_steps(self):
        with self.assertRaisesRegex(ValueError, "steps do not match"):
            self.build(series_steps=[3])

    def test_rejects_available_parameter_not_stored(self):
        with self.assertRaisesRegex(ValueError, "subset"):
            self.build(available_parameter_ids=["tp3h", "unknown"])


if __name__ == "__main__":
    unittest.main()
