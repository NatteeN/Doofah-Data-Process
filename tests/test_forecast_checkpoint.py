import json
import tempfile
import unittest
from pathlib import Path

from forecast_checkpoint import (
    required_step_output_filenames,
    restore_checkpointed_rh_series,
    validate_completed_step_outputs,
)


class ForecastCheckpointTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)
        self.step = 3
        self.shape = (2, 3)
        self.filenames = list(required_step_output_filenames(self.step))

        self.manifest = {
            str(self.step): list(self.filenames)
        }

        self._create_valid_outputs()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_json(self, filename, data):
        path = self.output_dir / filename
        path.write_text(
            json.dumps(data, allow_nan=False),
            encoding="utf-8",
        )

    def _create_valid_outputs(self):
        grid = [
            [1.0, None, 2.0],
            [3.0, 4.0, None],
        ]

        geojson = {
            "type": "FeatureCollection",
            "features": [],
        }

        for filename in self.filenames:
            data = geojson if filename.endswith(".geojson") else grid
            self._write_json(filename, data)

    def validate(self):
        validate_completed_step_outputs(
            self.step,
            self.manifest,
            self.output_dir,
            expected_shape=self.shape,
        )

    def test_accepts_complete_valid_outputs(self):
        self.validate()

    def test_allows_null_grid_values(self):
        self.validate()

    def test_accepts_valid_multipolygon_geojson(self):
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "MultiPolygon",
                "coordinates": [
                    [[
                        [97.0, 5.0],
                        [97.1, 5.0],
                        [97.1, 5.1],
                        [97.0, 5.0],
                    ]]
                ],
            },
            "properties": {},
        }

        self._write_json(
            "tp_3.geojson",
            {"type": "FeatureCollection", "features": [feature]},
        )

        self.validate()

    def test_rejects_missing_manifest(self):
        with self.assertRaisesRegex(RuntimeError, "manifest is missing"):
            validate_completed_step_outputs(
                self.step,
                {},
                self.output_dir,
                self.shape,
            )

    def test_rejects_missing_required_manifest_entry(self):
        self.manifest[str(self.step)].remove("rh_3_grid.json")

        with self.assertRaisesRegex(RuntimeError, "missing from manifest"):
            self.validate()

    def test_rejects_missing_file(self):
        (self.output_dir / "tp_3_grid.json").unlink()

        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.validate()

    def test_rejects_empty_file(self):
        (self.output_dir / "tp_3_grid.json").write_text("")

        with self.assertRaisesRegex(RuntimeError, "empty"):
            self.validate()

    def test_rejects_malformed_json(self):
        (self.output_dir / "tp_3_grid.json").write_text("{broken")

        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            self.validate()

    def test_rejects_nonstandard_nan(self):
        (self.output_dir / "tp_3_grid.json").write_text(
            "[[NaN, 1, 2], [3, 4, 5]]"
        )

        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            self.validate()

    def test_rejects_wrong_grid_shape(self):
        self._write_json(
            "tp_3_grid.json",
            [[1, 2], [3, 4]],
        )

        with self.assertRaisesRegex(RuntimeError, "expected 3 columns"):
            self.validate()

    def test_rejects_invalid_grid_value(self):
        self._write_json(
            "tp_3_grid.json",
            [[1, 2, True], [3, 4, 5]],
        )

        with self.assertRaisesRegex(RuntimeError, "invalid grid value"):
            self.validate()

    def test_rejects_invalid_geojson_root(self):
        self._write_json("tp_3.geojson", {"type": "Feature"})

        with self.assertRaisesRegex(RuntimeError, "FeatureCollection"):
            self.validate()

    def test_rejects_unsafe_filename(self):
        self.manifest[str(self.step)].append("../outside_grid.json")

        with self.assertRaisesRegex(RuntimeError, "unsafe output filename"):
            self.validate()

    def test_rejects_duplicate_filename(self):
        self.manifest[str(self.step)].append("tp_3_grid.json")

        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.validate()


    def test_restores_legacy_rh_from_manifested_same_run_grid(self):
        store = {"steps": [3]}

        self._write_json("rh_3_grid.json", [[1.0, None, 2.0], [3.0, 4.0, 5.0]])
        migrated = restore_checkpointed_rh_series(
            store,
            self.manifest,
            self.output_dir,
            expected_shape=self.shape,
        )

        self.assertTrue(migrated)
        self.assertEqual(len(store["rh"]), 1)
        restored = store["rh"][0]
        self.assertEqual(restored[0, 0], 1.0)
        self.assertTrue(restored[0, 1] != restored[0, 1])  # JSON null -> NaN
        self.assertEqual(restored[0, 2], 2.0)
        self.assertEqual(restored[1, 0], 3.0)
        self.assertEqual(restored[1, 1], 4.0)
        self.assertEqual(restored[1, 2], 5.0)

    def test_rejects_legacy_checkpoint_without_rh_in_output_manifest(self):
        self.manifest[str(self.step)].remove("rh_3_grid.json")
        store = {"steps": [3]}

        with self.assertRaisesRegex(RuntimeError, "RH grid is absent from the output manifest"):
            restore_checkpointed_rh_series(
                store,
                self.manifest,
                self.output_dir,
                expected_shape=self.shape,
            )

    def test_rejects_misaligned_rh_already_in_checkpoint(self):
        store = {"steps": [3], "rh": []}

        with self.assertRaisesRegex(RuntimeError, "RH series is misaligned"):
            restore_checkpointed_rh_series(
                store,
                self.manifest,
                self.output_dir,
                expected_shape=self.shape,
            )


if __name__ == "__main__":
    unittest.main()
