#!/usr/bin/env python3
"""Offline regression tests for the N.3 Producer manifest/publication patch.

Run from the Doofah-Data-Process repository root:
  python3 /path/to/test_nowcast_manifest_publication_n3.py

The tests extract only the pure helper and upload function from update_nowcast.py,
so importing the full Producer (and triggering external dependencies or work) is
not required. Cloudflare requests are fully mocked; no network or KV writes occur.
"""
from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


REPO = Path.cwd()
SOURCE = REPO / "update_nowcast.py"
PUBLICATION_ID = "a" * 32


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class FakeRequests:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def put(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError("Unexpected extra HTTP PUT call")
        return self.responses.pop(0)


def load_selected_source(source_path: Path, requests_stub=None):
    source = source_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(source_path))
    wanted_functions = {
        "build_nowcast_asset_manifest",
        "validate_nowcast_asset_manifest",
        "upload_to_cloudflare_kv",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name)
                and target.id == "NOWCAST_CANONICAL_LAYER_IDS"
                for target in node.targets
            ):
                selected.append(node)
    found = {
        node.name for node in selected if isinstance(node, ast.FunctionDef)
    }
    if found != wanted_functions:
        raise AssertionError(
            f"Expected N.3 functions {sorted(wanted_functions)}, found {sorted(found)}. "
            "Apply the N.3 patch before running these tests."
        )

    namespace = {
        "datetime": datetime,
        "timezone": timezone,
        "os": os,
        "json": json,
        "quote": quote,
        "requests": requests_stub,
        "KV_MAX_SAFE_BYTES": 24 * 1024 * 1024,
        "NOWCAST_OUT_DIR": None,
        "geojson_bundle": {},
        "grid_bundle": {},
    }
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source_path), "exec"), namespace)
    return namespace


class NowcastManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.ns = load_selected_source(SOURCE)
        self.ns["NOWCAST_OUT_DIR"] = self.temp_dir.name

    def test_manifest_matches_n2_grid_and_asset_contract(self):
        ns = self.ns
        layer_ids = ns["NOWCAST_CANONICAL_LAYER_IDS"]
        grid_bundle = {}
        geojson_bundle = {}
        for layer_id in layer_ids:
            grid_name = f"{layer_id}_grid.json"
            geo_name = f"{layer_id}.geojson"
            grid_bundle[grid_name] = [[1]]
            geojson_bundle[geo_name] = {"type": "FeatureCollection", "features": []}
            Path(self.temp_dir.name, grid_name).write_text("[[1]]", encoding="utf-8")
            Path(self.temp_dir.name, geo_name).write_text(
                '{"type":"FeatureCollection","features":[]}', encoding="utf-8"
            )

        directions = ["cloud_motion_dir_grid.json", "cloud_motion_to_dir_grid.json"]
        for filename in directions:
            grid_bundle[filename] = [[90]]
            Path(self.temp_dir.name, filename).write_text("[[90]]", encoding="utf-8")

        frames = {"frames": {"0": [[10]], "10": [[20]], "20": [[30]]}}
        manifest = ns["build_nowcast_asset_manifest"](
            "2026-12-10 09:00 UTC", [0, 10, 20], PUBLICATION_ID
        )
        ns["validate_nowcast_asset_manifest"](
            manifest, geojson_bundle, grid_bundle, frames, PUBLICATION_ID
        )

        self.assertEqual(manifest["schema_version"], "1.0.0")
        self.assertEqual(manifest["observed_at_utc"], "2026-12-10T09:00:00Z")
        self.assertEqual(manifest["grid"]["width"], 180)
        self.assertEqual(manifest["grid"]["height"], 320)
        self.assertEqual(manifest["grid"]["south"], 5.05)
        self.assertEqual(manifest["grid"]["east"], 105.95)
        self.assertNotIn("cloud_growth", manifest["layers"])
        self.assertEqual(
            [item["lead_minutes"] for item in manifest["convective_risk_frames"]],
            [0, 10, 20],
        )
        self.assertTrue(
            all(
                item["path"] == f"nowcast/nowcast_frame_{item['lead_minutes']}_{PUBLICATION_ID}.json"
                for item in manifest["convective_risk_frames"]
            )
        )

    def test_manifest_rejects_lead_mismatch_and_missing_asset(self):
        ns = self.ns
        manifest = ns["build_nowcast_asset_manifest"](
            "2026-12-10 09:00 UTC", [0, 10], PUBLICATION_ID
        )
        with self.assertRaisesRegex(RuntimeError, "frame leads do not match"):
            ns["validate_nowcast_asset_manifest"](
                manifest, {}, {}, {"frames": {"0": [], "20": []}}, PUBLICATION_ID
            )

        with self.assertRaisesRegex(RuntimeError, "scalar grid is absent"):
            ns["validate_nowcast_asset_manifest"](
                manifest,
                {},
                {},
                {"frames": {"0": [], "10": []}},
                PUBLICATION_ID,
            )

    def test_manifest_rejects_invalid_timestamp_and_leads(self):
        build = self.ns["build_nowcast_asset_manifest"]
        with self.assertRaisesRegex(RuntimeError, "Invalid Nowcast observation timestamp"):
            build("not-a-time", [0], PUBLICATION_ID)
        with self.assertRaisesRegex(RuntimeError, "unique and ascending"):
            build("2026-12-10 09:00 UTC", [0, 10, 10], PUBLICATION_ID)
        with self.assertRaisesRegex(RuntimeError, "must include lead 0"):
            build("2026-12-10 09:00 UTC", [10, 20], PUBLICATION_ID)


class NowcastPublicationTests(unittest.TestCase):
    def _run_upload(self, bulk_payload):
        fake_requests = FakeRequests([
            FakeResponse(bulk_payload),
            FakeResponse({"success": True, "errors": [], "result": None}),
        ])
        ns = load_selected_source(SOURCE, requests_stub=fake_requests)
        ns["geojson_bundle"] = {}
        ns["grid_bundle"] = {"sat_b13_grid.json": [[1, 2], [3, 4]]}
        ns["test_publication_id"] = PUBLICATION_ID
        ns["test_metadata"] = {
            "observed_at_utc": "2026-12-10 09:00 UTC",
            "asset_manifest": ns["build_nowcast_asset_manifest"](
                "2026-12-10 09:00 UTC", [0], PUBLICATION_ID
            ),
        }
        old_env = os.environ.copy()
        os.environ.update({
            "CLOUDFLARE_ACCOUNT_ID": "account-test",
            "CLOUDFLARE_WORKER_API_TOKEN": "token-test",
            "NOWCAST_KV_NAMESPACE_ID": "namespace-test",
        })
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old_env)))
        return ns, fake_requests

    def test_bulk_partial_failure_does_not_publish_latest_pointer(self):
        ns, fake_requests = self._run_upload({
            "success": True,
            "errors": [],
            "result": {
                "successful_key_count": 2,
                "unsuccessful_keys": [
                    f"nowcast/nowcast_frame_0_{PUBLICATION_ID}.json"
                ],
            },
        })
        with self.assertRaisesRegex(RuntimeError, "Bulk Upload ไม่ครบทุก key"):
            ns["upload_to_cloudflare_kv"](
                ns["test_metadata"],
                {"frames": {"0": [[1]]}},
                ns["test_publication_id"],
            )
        self.assertEqual(len(fake_requests.calls), 1)
        self.assertTrue(fake_requests.calls[0][0].endswith("/bulk"))

    def test_successful_bulk_publishes_latest_as_the_last_single_key_write(self):
        ns, fake_requests = self._run_upload({
            "success": True,
            "errors": [],
            "result": {"successful_key_count": 3, "unsuccessful_keys": []},
        })
        metadata = ns["test_metadata"]
        ok = ns["upload_to_cloudflare_kv"](
            metadata,
            {"frames": {"0": [[1]]}},
            ns["test_publication_id"],
        )
        self.assertTrue(ok)
        self.assertEqual(len(fake_requests.calls), 2)

        bulk_url, bulk_kwargs = fake_requests.calls[0]
        bulk_payload = json.loads(bulk_kwargs["data"].decode("utf-8"))
        bulk_keys = {item["key"] for item in bulk_payload}
        self.assertNotIn("nowcast/latest.json", bulk_keys)
        self.assertEqual(bulk_url.rsplit("/", 1)[-1], "bulk")

        latest_url, latest_kwargs = fake_requests.calls[1]
        self.assertTrue(latest_url.endswith(f"/values/{quote('nowcast/latest.json', safe='')}"))
        self.assertEqual(latest_kwargs["headers"]["Content-Type"], "application/octet-stream")
        self.assertEqual(
            json.loads(latest_kwargs["data"].decode("utf-8")),
            metadata,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
