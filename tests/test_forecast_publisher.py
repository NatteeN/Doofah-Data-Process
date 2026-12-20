import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import forecast_publisher
from forecast_publisher import (
    atomic_publish_file,
    publish_forecast_assets,
    validate_published_assets,
)


class ForecastPublisherTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.out_dir = self.root / "temp_dist"
        self.final_dir = self.root / "public"
        (self.out_dir / "tiles").mkdir(parents=True)
        (self.final_dir / "tiles").mkdir(parents=True)

        self._write_json(self.out_dir / "tp_3_grid.json", {"values": [1, 2]})
        self._write_json(self.out_dir / "tp_3.geojson", {"type": "FeatureCollection", "features": []})
        self._write_json(self.out_dir / "tiles" / "ts_0_0_grid.json", {"steps": [3], "tp3h": [1]})

        manifest = {
            "schema_version": "1.0.0",
            "available_scalar_parameters": ["tp"],
            "assets_by_lead": {
                "3": {
                    "scalar_grids": {"tp": "tp_3_grid.json"},
                    "geojson": {"tp": "tp_3.geojson"},
                    "wind_direction_grids": {},
                    "other_files": [],
                }
            },
            "point_series": {
                "tile_size": 20,
                "grid_width": 20,
                "grid_height": 20,
                "tile_rows": 1,
                "tile_columns": 1,
                "tile_count": 1,
                "steps": [3],
                "stored_parameters": ["tp3h", "rh"],
                "available_parameters": ["tp3h", "rh"],
                "tiles": [
                    {"tile_row": 0, "tile_column": 0, "path": "tiles/ts_0_0_grid.json"}
                ],
            },
        }
        self._write_json(self.out_dir / "metadata.json", {"cycle": "test-cycle", "asset_manifest": manifest})
        self._write_json(self.final_dir / "metadata.json", {"cycle": "previous-cycle"})

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _write_json(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_publishes_root_assets_then_tiles_then_metadata(self):
        real_publish = forecast_publisher.atomic_publish_file
        calls = []

        def record_publish(source, destination):
            calls.append(Path(destination).relative_to(self.final_dir).as_posix())
            real_publish(source, destination)

        with mock.patch.object(forecast_publisher, "atomic_publish_file", side_effect=record_publish):
            report = publish_forecast_assets(
                self.out_dir,
                self.final_dir,
                ["ts_0_0_grid.json"],
            )

        self.assertEqual(
            calls,
            ["tp_3.geojson", "tp_3_grid.json", "tiles/ts_0_0_grid.json", "metadata.json"],
        )
        self.assertEqual(report["tile_count"], 1)
        self.assertEqual(json.loads((self.final_dir / "metadata.json").read_text())["cycle"], "test-cycle")
        self.assertTrue((self.out_dir / "metadata.json").is_file(), "source files must be preserved")
        self.assertTrue((self.final_dir / "_headers").is_file())

    def test_tile_publish_failure_keeps_previous_metadata_and_sources(self):
        previous_metadata = (self.final_dir / "metadata.json").read_text(encoding="utf-8")
        real_publish = forecast_publisher.atomic_publish_file

        def fail_on_tile(source, destination):
            if Path(destination).parent == self.final_dir / "tiles":
                raise OSError("simulated tile publish failure")
            return real_publish(source, destination)

        with mock.patch.object(forecast_publisher, "atomic_publish_file", side_effect=fail_on_tile):
            with self.assertRaisesRegex(OSError, "simulated tile publish failure"):
                publish_forecast_assets(self.out_dir, self.final_dir, ["ts_0_0_grid.json"])

        self.assertEqual((self.final_dir / "metadata.json").read_text(encoding="utf-8"), previous_metadata)
        self.assertTrue((self.out_dir / "metadata.json").is_file())
        self.assertTrue((self.out_dir / "tiles" / "ts_0_0_grid.json").is_file())

    def test_metadata_publish_failure_keeps_previous_metadata(self):
        previous_metadata = (self.final_dir / "metadata.json").read_text(encoding="utf-8")
        real_publish = forecast_publisher.atomic_publish_file

        def fail_on_metadata(source, destination):
            if Path(destination).name == "metadata.json":
                raise OSError("simulated metadata publish failure")
            return real_publish(source, destination)

        with mock.patch.object(forecast_publisher, "atomic_publish_file", side_effect=fail_on_metadata):
            with self.assertRaisesRegex(OSError, "simulated metadata publish failure"):
                publish_forecast_assets(self.out_dir, self.final_dir, ["ts_0_0_grid.json"])

        self.assertEqual((self.final_dir / "metadata.json").read_text(encoding="utf-8"), previous_metadata)

    def test_destination_validation_failure_keeps_previous_metadata_and_sources(self):
        previous_metadata = (self.final_dir / "metadata.json").read_text(encoding="utf-8")
        real_validate = forecast_publisher.validate_published_assets

        def fail_on_destination(directory, metadata_override=None):
            if Path(directory) == self.final_dir:
                self.assertEqual(metadata_override["cycle"], "test-cycle")
                # The previous metadata must still be the active pointer while
                # the copied destination assets are being validated.
                self.assertEqual(
                    (self.final_dir / "metadata.json").read_text(encoding="utf-8"),
                    previous_metadata,
                )
                raise ValueError("simulated destination validation failure")
            return real_validate(directory, metadata_override=metadata_override)

        with mock.patch.object(
            forecast_publisher,
            "validate_published_assets",
            side_effect=fail_on_destination,
        ):
            with self.assertRaisesRegex(ValueError, "simulated destination validation failure"):
                publish_forecast_assets(self.out_dir, self.final_dir, ["ts_0_0_grid.json"])

        self.assertEqual((self.final_dir / "metadata.json").read_text(encoding="utf-8"), previous_metadata)
        self.assertTrue((self.out_dir / "metadata.json").is_file())
        self.assertTrue((self.out_dir / "tp_3_grid.json").is_file())
        self.assertTrue((self.out_dir / "tiles" / "ts_0_0_grid.json").is_file())
        self.assertFalse((self.final_dir / "_headers").exists())

    def test_atomic_copy_failure_preserves_existing_destination_and_removes_temp(self):
        source = self.root / "source.txt"
        destination = self.root / "destination.txt"
        source.write_text("new content", encoding="utf-8")
        destination.write_text("old content", encoding="utf-8")

        def partial_copy(_source, temporary_destination):
            Path(temporary_destination).write_text("partial content", encoding="utf-8")
            raise OSError("simulated copy interruption")

        with mock.patch("forecast_publisher.shutil.copy2", side_effect=partial_copy):
            with self.assertRaisesRegex(OSError, "simulated copy interruption"):
                atomic_publish_file(source, destination)

        self.assertEqual(destination.read_text(encoding="utf-8"), "old content")
        self.assertEqual(list(self.root.glob(".destination.txt.tmp-*")), [])

    def test_cleanup_failure_emits_warning_without_failing_publish(self):
        stale_asset = self.final_dir / "old_99_grid.json"
        stale_asset.write_text("stale", encoding="utf-8")
        real_unlink = Path.unlink

        def fail_for_stale(path, *args, **kwargs):
            if path == stale_asset:
                raise OSError("simulated cleanup permission error")
            return real_unlink(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", new=fail_for_stale):
            with self.assertLogs("forecast_publisher", level="WARNING") as captured:
                publish_forecast_assets(self.out_dir, self.final_dir, ["ts_0_0_grid.json"])

        self.assertTrue(stale_asset.exists())
        self.assertTrue(any("Could not remove stale forecast asset" in line for line in captured.output))

    def test_validator_rejects_missing_manifest_asset(self):
        (self.out_dir / "tp_3_grid.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest root asset"):
            validate_published_assets(self.out_dir)

    def test_validator_rejects_invalid_tile_json(self):
        (self.out_dir / "tiles" / "ts_0_0_grid.json").write_text("{broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid JSON in point-series tile"):
            validate_published_assets(self.out_dir)

    def test_validator_accepts_complete_staging_assets(self):
        report = validate_published_assets(self.out_dir)
        self.assertEqual(report["lead_count"], 1)
        self.assertEqual(report["root_asset_count"], 2)
        self.assertEqual(report["tile_count"], 1)
        self.assertIn("rh", report["available_parameters"])


if __name__ == "__main__":
    unittest.main()
