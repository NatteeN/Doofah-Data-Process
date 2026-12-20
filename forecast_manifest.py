"""Build and validate the DooFah forecast asset manifest."""

import math
import os
import re


_DIRECTION_RE = re.compile(
    r"^([a-z0-9][a-z0-9_]*)_dir_(\d+)_grid\.json$"
)
_GEOJSON_RE = re.compile(
    r"^([a-z0-9][a-z0-9_]*)_(\d+)\.geojson$"
)
_SCALAR_GRID_RE = re.compile(
    r"^([a-z0-9][a-z0-9_]*)_(\d+)_grid\.json$"
)
_TILE_RE = re.compile(r"^ts_(\d+)_(\d+)_grid\.json$")


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _safe_filename(value, context):
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or os.path.basename(value) != value
        or "/" in value
        or "\\" in value
    ):
        raise ValueError(f"{context} contains an unsafe filename: {value!r}")
    return value


def _unique_names(values, context):
    if not isinstance(values, list):
        raise ValueError(f"{context} must be a list")

    names = [_safe_filename(value, context) for value in values]

    if len(names) != len(set(names)):
        raise ValueError(f"{context} contains duplicate filenames")

    return names


def _parameter_ids(values, context):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{context} must be a non-empty list")

    if any(
        not isinstance(value, str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9_]*", value)
        for value in values
    ):
        raise ValueError(f"{context} contains an invalid parameter ID")

    if len(values) != len(set(values)):
        raise ValueError(f"{context} contains duplicate parameter IDs")

    return list(values)


def build_asset_manifest(
    completed_step_outputs,
    expected_leads,
    tile_filenames,
    series_steps,
    tile_size,
    grid_width,
    grid_height,
    stored_parameter_ids,
    available_parameter_ids,
):
    """Build a deterministic manifest from completed Producer outputs."""

    if not isinstance(expected_leads, list) or not expected_leads:
        raise ValueError("expected_leads must be a non-empty list")

    if any(type(lead) is not int or lead < 1 for lead in expected_leads):
        raise ValueError("expected_leads must contain positive integers")

    if expected_leads != sorted(set(expected_leads)):
        raise ValueError("expected_leads must be unique and ascending")

    if not isinstance(completed_step_outputs, dict):
        raise ValueError("completed_step_outputs must be a dictionary")

    expected_keys = {str(lead) for lead in expected_leads}

    if set(completed_step_outputs) != expected_keys:
        raise ValueError(
            "completed_step_outputs leads do not match expected_leads"
        )

    assets_by_lead = {}

    for lead in expected_leads:
        lead_key = str(lead)
        filenames = _unique_names(
            completed_step_outputs[lead_key],
            f"completed_step_outputs[{lead_key}]",
        )

        scalar_grids = {}
        geojson = {}
        wind_direction_grids = {}
        other_files = []

        for filename in filenames:
            match = _DIRECTION_RE.fullmatch(filename)

            if match:
                parameter, file_lead = match.groups()
                category = wind_direction_grids

            else:
                match = _GEOJSON_RE.fullmatch(filename)

                if match:
                    parameter, file_lead = match.groups()
                    category = geojson
                else:
                    match = _SCALAR_GRID_RE.fullmatch(filename)

                    if match:
                        parameter, file_lead = match.groups()
                        category = scalar_grids
                    else:
                        other_files.append(filename)
                        continue

            if int(file_lead) != lead:
                raise ValueError(
                    f"Asset {filename} does not belong to lead {lead}"
                )

            if parameter in category:
                raise ValueError(
                    f"Duplicate {parameter} asset at lead {lead}"
                )

            category[parameter] = filename

        assets_by_lead[lead_key] = {
            "scalar_grids": dict(sorted(scalar_grids.items())),
            "geojson": dict(sorted(geojson.items())),
            "wind_direction_grids": dict(
                sorted(wind_direction_grids.items())
            ),
            "other_files": sorted(other_files),
        }

    tile_size = _positive_int(tile_size, "tile_size")
    grid_width = _positive_int(grid_width, "grid_width")
    grid_height = _positive_int(grid_height, "grid_height")

    if series_steps != expected_leads:
        raise ValueError("Point-series steps do not match expected_leads")

    stored_parameters = _parameter_ids(
        stored_parameter_ids,
        "stored_parameter_ids",
    )
    available_parameters = _parameter_ids(
        available_parameter_ids,
        "available_parameter_ids",
    )

    if not set(available_parameters).issubset(set(stored_parameters)):
        raise ValueError(
            "available_parameter_ids must be a subset of stored_parameter_ids"
        )

    tile_rows = math.ceil(grid_height / tile_size)
    tile_columns = math.ceil(grid_width / tile_size)

    filenames = _unique_names(tile_filenames, "tile_filenames")
    found_tiles = {}

    for filename in filenames:
        match = _TILE_RE.fullmatch(filename)

        if not match:
            raise ValueError(f"Invalid point-series tile filename: {filename}")

        tile_row, tile_column = map(int, match.groups())
        coordinate = (tile_row, tile_column)

        if tile_row >= tile_rows or tile_column >= tile_columns:
            raise ValueError(f"Tile coordinate is outside the grid: {coordinate}")

        if coordinate in found_tiles:
            raise ValueError(f"Duplicate point-series tile: {coordinate}")

        found_tiles[coordinate] = filename

    expected_tiles = {
        (row, column)
        for row in range(tile_rows)
        for column in range(tile_columns)
    }

    if set(found_tiles) != expected_tiles:
        missing = sorted(expected_tiles - set(found_tiles))
        unexpected = sorted(set(found_tiles) - expected_tiles)
        raise ValueError(
            f"Incomplete point-series tile coverage; "
            f"missing={missing}, unexpected={unexpected}"
        )

    tiles = [
        {
            "tile_row": row,
            "tile_column": column,
            "path": f"tiles/{found_tiles[(row, column)]}",
        }
        for row, column in sorted(expected_tiles)
    ]

    available_scalar_parameters = sorted({
        parameter
        for lead_assets in assets_by_lead.values()
        for parameter in lead_assets["scalar_grids"]
    })

    return {
        "schema_version": "1.0.0",
        "available_scalar_parameters": available_scalar_parameters,
        "assets_by_lead": assets_by_lead,
        "point_series": {
            "tile_size": tile_size,
            "grid_width": grid_width,
            "grid_height": grid_height,
            "tile_rows": tile_rows,
            "tile_columns": tile_columns,
            "tile_count": len(tiles),
            "steps": list(series_steps),
            "stored_parameters": stored_parameters,
            "available_parameters": available_parameters,
            "tiles": tiles,
        },
    }
