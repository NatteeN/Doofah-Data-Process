"""Safe, testable publication helpers for DooFah forecast assets."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
_TILE_RE = re.compile(r"^ts_(\d+)_(\d+)_grid\.json$")
_DYNAMIC_ROOT_SUFFIXES = (".geojson", "_grid.json")


def _safe_basename(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"{context} contains an unsafe filename: {value!r}")
    return value


def _positive_int(value: Any, context: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{context} must be a positive integer")
    return value


def _require_file(path: Path, context: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {context}: {path}")
    if path.stat().st_size <= 0:
        raise ValueError(f"Empty {context}: {path}")


def _load_json(path: Path, context: str) -> Any:
    _require_file(path, context)
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {context}: {path}: {exc}") from exc


def atomic_publish_file(source_path: str | Path, destination_path: str | Path) -> None:
    """Copy to a temporary file in the destination directory, then replace atomically.

    The source is deliberately retained so a failed publication can be diagnosed
    or retried. Atomicity is per file, not across the complete forecast asset set.
    """
    source = Path(source_path)
    destination = Path(destination_path)
    _require_file(source, "publication source")
    destination.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-",
        dir=str(destination.parent),
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not remove publication temporary file: %s", temporary)


def validate_published_assets(
    directory: str | Path,
    metadata_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate metadata references and the on-disk forecast asset set.

    When ``metadata_override`` is supplied, validate the directory's assets
    against that metadata instead of reading ``directory/metadata.json``. This
    allows a new asset set to be fully checked before its metadata pointer is
    committed to the destination.

    Root assets are checked for existence and non-zero size. Point-series tile
    files are additionally parsed as JSON because the tile set is relatively
    small and is consumed directly by the frontend.
    """
    base = Path(directory)
    if metadata_override is None:
        metadata = _load_json(base / "metadata.json", "forecast metadata")
    else:
        metadata = metadata_override
    if not isinstance(metadata, dict):
        raise ValueError("forecast metadata must contain a JSON object")

    manifest = metadata.get("asset_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("metadata.json is missing asset_manifest")

    assets_by_lead = manifest.get("assets_by_lead")
    if not isinstance(assets_by_lead, dict) or not assets_by_lead:
        raise ValueError("asset_manifest.assets_by_lead must be a non-empty object")

    root_assets: set[str] = set()
    for lead, lead_assets in assets_by_lead.items():
        if not isinstance(lead_assets, dict):
            raise ValueError(f"Asset manifest for lead {lead!r} must be an object")

        for group_name in ("scalar_grids", "geojson", "wind_direction_grids"):
            group = lead_assets.get(group_name)
            if not isinstance(group, dict):
                raise ValueError(
                    f"asset_manifest.assets_by_lead[{lead!r}].{group_name} must be an object"
                )
            for filename in group.values():
                root_assets.add(_safe_basename(filename, f"lead {lead} {group_name}"))

        other_files = lead_assets.get("other_files")
        if not isinstance(other_files, list):
            raise ValueError(
                f"asset_manifest.assets_by_lead[{lead!r}].other_files must be a list"
            )
        for filename in other_files:
            root_assets.add(_safe_basename(filename, f"lead {lead} other_files"))

    for filename in sorted(root_assets):
        _require_file(base / filename, "manifest root asset")

    point_series = manifest.get("point_series")
    if not isinstance(point_series, dict):
        raise ValueError("asset_manifest.point_series must be an object")

    tile_size = _positive_int(point_series.get("tile_size"), "point_series.tile_size")
    grid_width = _positive_int(point_series.get("grid_width"), "point_series.grid_width")
    grid_height = _positive_int(point_series.get("grid_height"), "point_series.grid_height")
    expected_rows = math.ceil(grid_height / tile_size)
    expected_columns = math.ceil(grid_width / tile_size)

    tile_rows = _positive_int(point_series.get("tile_rows"), "point_series.tile_rows")
    tile_columns = _positive_int(point_series.get("tile_columns"), "point_series.tile_columns")
    if tile_rows != expected_rows or tile_columns != expected_columns:
        raise ValueError(
            "point_series tile layout does not match grid dimensions and tile_size"
        )

    steps = point_series.get("steps")
    if (
        not isinstance(steps, list)
        or not steps
        or any(type(step) is not int or step < 1 for step in steps)
        or steps != sorted(set(steps))
    ):
        raise ValueError("point_series.steps must be positive, unique, ascending integers")

    stored = point_series.get("stored_parameters")
    available = point_series.get("available_parameters")
    if (
        not isinstance(stored, list)
        or not isinstance(available, list)
        or len(stored) != len(set(stored))
        or len(available) != len(set(available))
        or not set(available).issubset(set(stored))
    ):
        raise ValueError("point_series stored/available parameters are invalid")

    tiles = point_series.get("tiles")
    tile_count = _positive_int(point_series.get("tile_count"), "point_series.tile_count")
    if not isinstance(tiles, list) or len(tiles) != tile_count:
        raise ValueError("point_series.tiles length does not match tile_count")
    expected_coordinates = {
        (row, column)
        for row in range(tile_rows)
        for column in range(tile_columns)
    }
    found_coordinates: set[tuple[int, int]] = set()
    found_paths: set[str] = set()

    for tile in tiles:
        if not isinstance(tile, dict):
            raise ValueError("Each point_series tile entry must be an object")
        row = tile.get("tile_row")
        column = tile.get("tile_column")
        if type(row) is not int or type(column) is not int:
            raise ValueError("Tile row and column must be integers")
        coordinate = (row, column)
        if coordinate not in expected_coordinates:
            raise ValueError(f"Tile coordinate is outside the grid: {coordinate}")
        if coordinate in found_coordinates:
            raise ValueError(f"Duplicate point-series tile coordinate: {coordinate}")

        relative_path = tile.get("path")
        if not isinstance(relative_path, str) or "\\" in relative_path:
            raise ValueError(f"Invalid point-series tile path: {relative_path!r}")
        parts = relative_path.split("/")
        if len(parts) != 2 or parts[0] != "tiles":
            raise ValueError(f"Point-series tile path must be tiles/<filename>: {relative_path!r}")
        filename = _safe_basename(parts[1], "point-series tile path")
        match = _TILE_RE.fullmatch(filename)
        if not match:
            raise ValueError(f"Invalid point-series tile filename: {filename}")
        filename_coordinate = tuple(map(int, match.groups()))
        if filename_coordinate != coordinate:
            raise ValueError(
                f"Tile path coordinate {filename_coordinate} does not match manifest {coordinate}"
            )
        if relative_path in found_paths:
            raise ValueError(f"Duplicate point-series tile path: {relative_path}")

        tile_payload = _load_json(base / "tiles" / filename, "point-series tile")
        if not isinstance(tile_payload, dict):
            raise ValueError(f"Point-series tile must contain a JSON object: {relative_path}")
        found_coordinates.add(coordinate)
        found_paths.add(relative_path)

    if found_coordinates != expected_coordinates:
        missing = sorted(expected_coordinates - found_coordinates)
        raise ValueError(f"Incomplete point-series tile coverage; missing={missing}")

    return {
        "lead_count": len(assets_by_lead),
        "root_asset_count": len(root_assets),
        "tile_count": tile_count,
        "tile_filenames": sorted(Path(path).name for path in found_paths),
        "stored_parameters": list(stored),
        "available_parameters": list(available),
    }


def _remove_stale(path: Path) -> None:
    try:
        path.unlink()
    except OSError as exc:
        LOGGER.warning("Could not remove stale forecast asset %s: %s", path, exc)


def _write_headers(final_dir: Path) -> None:
    destination = final_dir / "_headers"
    content = "/*\n  Access-Control-Allow-Origin: *\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="._headers.tmp-",
        dir=str(final_dir),
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not remove temporary headers file: %s", temporary)


def publish_forecast_assets(
    out_dir: str | Path,
    final_dir: str | Path,
    tile_filenames: list[str],
) -> dict[str, Any]:
    """Validate then publish root assets, tiles, and metadata in that order.

    Old assets are cleaned only after the new metadata has been atomically
    replaced and the published directory passes validation. The caller should
    remove ``out_dir`` only after this function returns successfully.
    """
    source_dir = Path(out_dir)
    destination_dir = Path(final_dir)
    source_tiles_dir = source_dir / "tiles"
    destination_tiles_dir = destination_dir / "tiles"
    metadata_source = source_dir / "metadata.json"

    source_metadata = _load_json(metadata_source, "forecast metadata source")
    source_report = validate_published_assets(source_dir)
    if not isinstance(tile_filenames, list):
        raise ValueError("tile_filenames must be a list")
    normalized_tiles = [_safe_basename(name, "tile_filenames") for name in tile_filenames]
    if len(normalized_tiles) != len(set(normalized_tiles)):
        raise ValueError("tile_filenames contains duplicates")
    if set(normalized_tiles) != set(source_report["tile_filenames"]):
        raise ValueError("tile_filenames do not match the validated manifest tile set")
    for filename in normalized_tiles:
        if not _TILE_RE.fullmatch(filename):
            raise ValueError(f"Invalid point-series tile filename: {filename}")

    root_filenames = sorted(
        path.name
        for path in source_dir.iterdir()
        if path.is_file() and not path.name.startswith("_") and path.name != "metadata.json"
    )
    for filename in root_filenames:
        _require_file(source_dir / filename, "root publication source")
    for filename in normalized_tiles:
        _require_file(source_tiles_dir / filename, "point-series tile source")
    _require_file(metadata_source, "metadata publication source")

    destination_dir.mkdir(parents=True, exist_ok=True)
    destination_tiles_dir.mkdir(parents=True, exist_ok=True)

    # Publish data first. Existing metadata remains the pointer until every new
    # root asset and tile is in place.
    for filename in root_filenames:
        atomic_publish_file(source_dir / filename, destination_dir / filename)

    for filename in sorted(normalized_tiles):
        atomic_publish_file(source_tiles_dir / filename, destination_tiles_dir / filename)

    # Validate the copied root assets and tiles against the new source manifest
    # before changing the destination metadata pointer. If validation fails,
    # the previous metadata remains intact and the caller retains the source.
    destination_report = validate_published_assets(
        destination_dir,
        metadata_override=source_metadata,
    )

    # Metadata is the final data asset published, after destination validation.
    atomic_publish_file(metadata_source, destination_dir / "metadata.json")

    expected_tiles = set(normalized_tiles)
    for existing in destination_tiles_dir.iterdir():
        if (
            existing.is_file()
            and existing.name.startswith("ts_")
            and existing.name.endswith("_grid.json")
            and existing.name not in expected_tiles
        ):
            _remove_stale(existing)

    valid_dynamic_files = set(root_filenames) | {"metadata.json", "_headers"}
    for existing in destination_dir.iterdir():
        if (
            existing.is_file()
            and existing.name.endswith(_DYNAMIC_ROOT_SUFFIXES)
            and existing.name not in valid_dynamic_files
        ):
            _remove_stale(existing)

    _write_headers(destination_dir)
    return destination_report
