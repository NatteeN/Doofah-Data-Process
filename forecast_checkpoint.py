"""Validate checkpointed forecast outputs without importing the Producer."""

import json
import math
import os

import numpy as np


GUST_STATE_POLICY = "ecmwf-gust-window-v3"

GRID_SHAPE = (320, 180)

REQUIRED_STEP_GEOJSON_PARAMETERS = (
    "tp", "tp3h", "tp24", "rr",
    "2t", "2d", "rh", "heat", "vpd",
    "ws", "msl", "mucape", "tcc", "tcwv",
    "ws850", "vo850", "storm",
)


def required_step_output_filenames(step):
    filenames = []

    for parameter in REQUIRED_STEP_GEOJSON_PARAMETERS:
        filenames.extend((
            f"{parameter}_{step}.geojson",
            f"{parameter}_{step}_grid.json",
        ))

    filenames.extend((
        f"ws_dir_{step}_grid.json",
        f"ws850_dir_{step}_grid.json",
    ))

    return tuple(filenames)


def _reject_nonstandard_constant(value):
    raise ValueError(f"Non-standard JSON numeric constant: {value}")


def _validate_coordinate_values(value, context):
    if isinstance(value, list):
        for item in value:
            _validate_coordinate_values(item, context)
        return

    if type(value) not in (int, float) or not math.isfinite(value):
        raise RuntimeError(
            f"{context}: GeoJSON coordinates contain an invalid value."
        )


def _validate_geometry(geometry, context):
    if not isinstance(geometry, dict):
        raise RuntimeError(f"{context}: GeoJSON geometry must be an object.")

    geometry_type = geometry.get("type")

    allowed_types = {
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "Polygon",
        "MultiPolygon",
        "GeometryCollection",
    }

    if geometry_type not in allowed_types:
        raise RuntimeError(
            f"{context}: unsupported GeoJSON geometry type {geometry_type!r}."
        )

    if geometry_type == "GeometryCollection":
        geometries = geometry.get("geometries")

        if not isinstance(geometries, list):
            raise RuntimeError(
                f"{context}: GeometryCollection geometries must be a list."
            )

        for index, child in enumerate(geometries):
            _validate_geometry(child, f"{context}.geometries[{index}]")
        return

    coordinates = geometry.get("coordinates")

    if not isinstance(coordinates, list):
        raise RuntimeError(
            f"{context}: GeoJSON coordinates must be a list."
        )

    _validate_coordinate_values(coordinates, context)


def _validate_geojson(data, context):
    if not isinstance(data, dict):
        raise RuntimeError(f"{context}: GeoJSON root must be an object.")

    if data.get("type") != "FeatureCollection":
        raise RuntimeError(
            f"{context}: expected GeoJSON FeatureCollection."
        )

    features = data.get("features")

    if not isinstance(features, list):
        raise RuntimeError(
            f"{context}: GeoJSON features must be a list."
        )

    for index, feature in enumerate(features):
        feature_context = f"{context}.features[{index}]"

        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise RuntimeError(
                f"{feature_context}: expected a GeoJSON Feature."
            )

        properties = feature.get("properties")
        if properties is not None and not isinstance(properties, dict):
            raise RuntimeError(
                f"{feature_context}: properties must be an object or null."
            )

        _validate_geometry(
            feature.get("geometry"),
            feature_context,
        )


def _validate_grid(data, context, expected_shape):
    if not isinstance(data, list):
        raise RuntimeError(f"{context}: grid root must be a list.")

    expected_rows, expected_columns = expected_shape

    if len(data) != expected_rows:
        raise RuntimeError(
            f"{context}: expected {expected_rows} rows, got {len(data)}."
        )

    for row_index, row in enumerate(data):
        if not isinstance(row, list) or len(row) != expected_columns:
            actual = len(row) if isinstance(row, list) else "not a list"
            raise RuntimeError(
                f"{context}: row {row_index} expected "
                f"{expected_columns} columns, got {actual}."
            )

        for column_index, value in enumerate(row):
            if value is None:
                continue

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise RuntimeError(
                    f"{context}: invalid grid value at "
                    f"[{row_index}][{column_index}]."
                )


def _validate_asset_file(path, expected_shape):
    context = path.name

    if not path.is_file():
        raise RuntimeError(f"{context}: required asset is missing.")

    if path.stat().st_size <= 0:
        raise RuntimeError(f"{context}: asset is empty.")

    try:
        raw = path.read_text(encoding="utf-8")

        data = json.loads(
            raw,
            parse_constant=_reject_nonstandard_constant,
        )

    except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"{context}: invalid JSON: {exc}"
        ) from exc

    if context.endswith(".geojson"):
        _validate_geojson(data, context)
    elif context.endswith("_grid.json"):
        _validate_grid(data, context, expected_shape)
    else:
        raise RuntimeError(f"{context}: unsupported forecast asset type.")


def validate_completed_step_outputs(
    step,
    completed_step_outputs,
    output_dir,
    expected_shape=GRID_SHAPE,
):
    """Fail closed if any checkpointed asset is missing or invalid."""

    if not isinstance(completed_step_outputs, dict):
        raise RuntimeError("Completed-step output manifest must be a dictionary.")

    manifest = completed_step_outputs.get(str(step))

    if not isinstance(manifest, list):
        raise RuntimeError(
            f"Cannot safely resume at lead {step}: output manifest is missing."
        )

    for name in manifest:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or os.path.basename(name) != name
            or "/" in name
            or "\\" in name
        ):
            raise RuntimeError(
                f"Cannot safely resume at lead {step}: "
                f"unsafe output filename {name!r}."
            )

    if len(manifest) != len(set(manifest)):
        raise RuntimeError(
            f"Cannot safely resume at lead {step}: duplicate output filenames."
        )

    required = set(required_step_output_filenames(step))
    missing_from_manifest = sorted(required - set(manifest))

    if missing_from_manifest:
        raise RuntimeError(
            f"Cannot safely resume at lead {step}: required outputs "
            f"are missing from manifest: {missing_from_manifest}."
        )

    for filename in manifest:
        path = os.path.join(output_dir, filename)
        _validate_asset_file(
            __import__("pathlib").Path(path),
            expected_shape,
        )


def validate_gust_checkpoint_state(state, forecast_steps, expected_run_id):
    if not isinstance(state, dict):
        raise RuntimeError("Invalid pipeline checkpoint: state must be a dictionary.")

    if state.get("gust_state_policy") != GUST_STATE_POLICY:
        raise RuntimeError(
            "Incompatible pipeline checkpoint: missing or outdated Gust policy. "
            "Preserve the checkpoint before deciding whether to reset it."
        )

    if not isinstance(expected_run_id, str) or not expected_run_id:
        raise RuntimeError("Cannot validate checkpoint: expected forecast run ID is invalid.")

    if state.get("run_id") != expected_run_id:
        raise RuntimeError(
            "Incompatible pipeline checkpoint: forecast run ID does not match "
            "the current forecast cycle. Preserve the checkpoint for investigation."
        )

    last_step = state.get("last_step")
    if type(last_step) is not int or last_step not in forecast_steps:
        raise RuntimeError(
            "Incompatible pipeline checkpoint: last_step is invalid for this forecast cycle."
        )

    expected_steps = [step for step in forecast_steps if step <= last_step]
    series = state.get("timeseries_store")
    if not isinstance(series, dict):
        raise RuntimeError("Incompatible pipeline checkpoint: timeseries_store is missing.")

    if series.get("steps") != expected_steps:
        raise RuntimeError(
            "Incompatible pipeline checkpoint: stored steps do not match completed forecast steps."
        )

    series_keys = (
        "tp3h", "2t", "msl", "ws", "10fg", "10fg_temporal_windows",
    )
    for key in series_keys:
        values = series.get(key)
        if not isinstance(values, list) or len(values) != len(expected_steps):
            raise RuntimeError(
                f"Incompatible pipeline checkpoint: series '{key}' is missing or misaligned."
            )

    for index, step in enumerate(expected_steps):
        window = series["10fg_temporal_windows"][index]
        gust_values = np.asarray(series["10fg"][index], dtype=float)

        if window is None:
            if np.isfinite(gust_values).any():
                raise RuntimeError(
                    f"Incompatible pipeline checkpoint: Gust values exist without a source window at lead {step}."
                )
            continue

        expected_start = step - 1 if step <= 90 else step - 3
        expected_window = {
            "start_lead_hours": expected_start,
            "end_lead_hours": step,
        }
        if not isinstance(window, dict) or window != expected_window:
            raise RuntimeError(
                f"Incompatible pipeline checkpoint: Gust temporal window at lead {step} is invalid."
            )

    completed_outputs = state.get("completed_step_outputs")
    if not isinstance(completed_outputs, dict):
        raise RuntimeError(
            "Incompatible pipeline checkpoint: completed_step_outputs manifest is missing."
        )

    expected_manifest_keys = {str(step) for step in expected_steps}
    if set(completed_outputs) != expected_manifest_keys:
        raise RuntimeError(
            "Incompatible pipeline checkpoint: output manifest does not match completed steps."
        )

    for step in expected_steps:
        filenames = completed_outputs[str(step)]
        if (
            not isinstance(filenames, list)
            or any(
                not isinstance(name, str) or os.path.basename(name) != name
                for name in filenames
            )
            or len(set(filenames)) != len(filenames)
        ):
            raise RuntimeError(
                f"Incompatible pipeline checkpoint: output manifest for lead {step} is invalid."
            )

        missing_required = set(required_step_output_filenames(step)) - set(filenames)
        if missing_required:
            raise RuntimeError(
                f"Incompatible pipeline checkpoint: required output manifest entries "
                f"are missing at lead {step}: {sorted(missing_required)}"
            )


def restore_checkpointed_rh_series(
    timeseries_store,
    completed_step_outputs,
    output_dir,
    expected_shape=GRID_SHAPE,
):
    """Restore missing RH point-series arrays from verified same-run RH grids.

    The caller must first pass the run-id and metadata-cycle guards. Legacy
    checkpoints are accepted only when each completed lead's output manifest
    contains its RH grid and that grid passes the same shape/value validation
    used by the normal checkpoint validator. RH grids are rounded to integer
    percent by the existing Producer, so the restored precision is truthful.

    Returns True when a legacy checkpoint was migrated, otherwise False.
    """
    if not isinstance(timeseries_store, dict):
        raise RuntimeError("Cannot migrate RH: timeseries_store must be a dictionary.")

    steps = timeseries_store.get("steps")
    if not isinstance(steps, list):
        raise RuntimeError("Cannot migrate RH: checkpoint steps must be a list.")

    if "rh" in timeseries_store:
        rh_values = timeseries_store["rh"]
        if not isinstance(rh_values, list) or len(rh_values) != len(steps):
            raise RuntimeError("Cannot safely resume: checkpoint RH series is misaligned with steps.")
        for index, values in enumerate(rh_values):
            try:
                array = np.asarray(values, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot safely resume: checkpoint RH values at index {index} are invalid."
                ) from exc
            if array.shape != tuple(expected_shape) or np.isinf(array).any():
                raise RuntimeError(
                    f"Cannot safely resume: checkpoint RH grid at index {index} has invalid shape/values."
                )
        return False

    if not isinstance(completed_step_outputs, dict):
        raise RuntimeError("Cannot migrate RH: completed_step_outputs must be a dictionary.")

    restored = []
    for step in steps:
        if type(step) is not int or step < 1:
            raise RuntimeError(f"Cannot safely resume: invalid checkpoint lead {step!r}.")

        filename = f"rh_{step}_grid.json"
        manifest = completed_step_outputs.get(str(step))
        if not isinstance(manifest, list) or filename not in manifest:
            raise RuntimeError(
                f"Cannot safely resume at lead {step}: verified RH grid is absent from the output manifest."
            )

        path = os.path.join(output_dir, filename)
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            raise RuntimeError(
                f"Cannot safely resume at lead {step}: RH grid {filename} is missing or empty."
            )

        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(
                    handle,
                    parse_constant=_reject_nonstandard_constant,
                )
            _validate_grid(payload, filename, tuple(expected_shape))
            array = np.asarray(payload, dtype=np.float64)
            finite_ratio = np.isfinite(array).sum() / array.size
            if finite_ratio < 0.8:
                raise RuntimeError(
                    f"RH grid finite coverage is only {finite_ratio * 100:.1f}% (minimum 80%)."
                )
        except Exception as exc:
            raise RuntimeError(
                f"Cannot safely resume at lead {step}: RH grid {filename} failed validation: {exc}"
            ) from exc

        restored.append(array)

    timeseries_store["rh"] = restored
    return bool(steps)
