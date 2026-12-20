import copy
import unittest

from forecast_checkpoint import (
    GUST_STATE_POLICY,
    required_step_output_filenames,
    validate_gust_checkpoint_state,
)


class GustCheckpointStateTests(unittest.TestCase):

    def setUp(self):
        self.forecast_steps = [3, 90, 93]
        self.run_id = "20261202_00z"
        self.state = self.make_valid_state()

    def make_valid_state(self):
        steps = self.forecast_steps

        windows = [
            {"start_lead_hours": 2, "end_lead_hours": 3},
            {"start_lead_hours": 89, "end_lead_hours": 90},
            {"start_lead_hours": 90, "end_lead_hours": 93},
        ]

        series = {
            "steps": list(steps),
            "tp3h": [[1.0, 2.0] for _ in steps],
            "2t": [[30.0, 31.0] for _ in steps],
            "msl": [[1010.0, 1011.0] for _ in steps],
            "ws": [[10.0, 12.0] for _ in steps],
            "10fg": [[20.0, 22.0] for _ in steps],
            "10fg_temporal_windows": windows,
        }

        outputs = {
            str(step): list(required_step_output_filenames(step))
            for step in steps
        }

        return {
            "gust_state_policy": GUST_STATE_POLICY,
            "run_id": self.run_id,
            "last_step": 93,
            "timeseries_store": series,
            "completed_step_outputs": outputs,
        }

    def validate(self, state=None, expected_run_id=None):
        validate_gust_checkpoint_state(
            self.state if state is None else state,
            self.forecast_steps,
            self.run_id if expected_run_id is None else expected_run_id,
        )

    def test_accepts_valid_state_and_gust_windows(self):
        self.validate()

    def test_accepts_missing_gust_when_values_are_nonfinite(self):
        series = self.state["timeseries_store"]
        series["10fg_temporal_windows"][0] = None
        series["10fg"][0] = [float("nan"), float("nan")]

        self.validate()

    def test_rejects_non_dictionary_state(self):
        with self.assertRaisesRegex(RuntimeError, "must be a dictionary"):
            self.validate(state=[])

    def test_rejects_missing_gust_policy(self):
        self.state.pop("gust_state_policy")

        with self.assertRaisesRegex(RuntimeError, "Gust policy"):
            self.validate()

    def test_rejects_outdated_gust_policy(self):
        self.state["gust_state_policy"] = "old-policy"

        with self.assertRaisesRegex(RuntimeError, "Gust policy"):
            self.validate()

    def test_rejects_invalid_expected_run_id(self):
        with self.assertRaisesRegex(RuntimeError, "expected forecast run ID"):
            self.validate(expected_run_id="")

    def test_rejects_run_id_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, "run ID does not match"):
            self.validate(expected_run_id="20261201_18z")

    def test_rejects_invalid_last_step(self):
        for invalid_step in (True, 91, "93", None):
            with self.subTest(last_step=invalid_step):
                state = copy.deepcopy(self.state)
                state["last_step"] = invalid_step

                with self.assertRaisesRegex(RuntimeError, "last_step is invalid"):
                    self.validate(state=state)

    def test_rejects_missing_timeseries_store(self):
        state = copy.deepcopy(self.state)
        state.pop("timeseries_store")

        with self.assertRaisesRegex(RuntimeError, "timeseries_store is missing"):
            self.validate(state=state)

    def test_rejects_misaligned_steps(self):
        state = copy.deepcopy(self.state)
        state["timeseries_store"]["steps"] = [3, 90]

        with self.assertRaisesRegex(RuntimeError, "stored steps"):
            self.validate(state=state)

    def test_rejects_missing_series_parameter(self):
        state = copy.deepcopy(self.state)
        state["timeseries_store"].pop("msl")

        with self.assertRaisesRegex(RuntimeError, "series 'msl'"):
            self.validate(state=state)

    def test_rejects_misaligned_series_length(self):
        state = copy.deepcopy(self.state)
        state["timeseries_store"]["ws"].pop()

        with self.assertRaisesRegex(RuntimeError, "series 'ws'"):
            self.validate(state=state)

    def test_rejects_gust_values_without_temporal_window(self):
        state = copy.deepcopy(self.state)
        series = state["timeseries_store"]
        series["10fg_temporal_windows"][0] = None

        with self.assertRaisesRegex(RuntimeError, "without a source window"):
            self.validate(state=state)

    def test_rejects_invalid_gust_window_before_90h(self):
        state = copy.deepcopy(self.state)
        state["timeseries_store"]["10fg_temporal_windows"][0] = {
            "start_lead_hours": 1,
            "end_lead_hours": 3,
        }

        with self.assertRaisesRegex(RuntimeError, "temporal window"):
            self.validate(state=state)

    def test_rejects_invalid_gust_window_after_90h(self):
        state = copy.deepcopy(self.state)
        state["timeseries_store"]["10fg_temporal_windows"][2] = {
            "start_lead_hours": 91,
            "end_lead_hours": 93,
        }

        with self.assertRaisesRegex(RuntimeError, "temporal window"):
            self.validate(state=state)

    def test_rejects_missing_completed_outputs(self):
        state = copy.deepcopy(self.state)
        state.pop("completed_step_outputs")

        with self.assertRaisesRegex(RuntimeError, "manifest is missing"):
            self.validate(state=state)

    def test_rejects_manifest_with_wrong_lead_keys(self):
        state = copy.deepcopy(self.state)
        state["completed_step_outputs"].pop("90")

        with self.assertRaisesRegex(RuntimeError, "manifest does not match"):
            self.validate(state=state)

    def test_rejects_unsafe_manifest_filename(self):
        state = copy.deepcopy(self.state)
        state["completed_step_outputs"]["3"].append("../outside.json")

        with self.assertRaisesRegex(RuntimeError, "manifest.*invalid"):
            self.validate(state=state)

    def test_rejects_duplicate_manifest_filename(self):
        state = copy.deepcopy(self.state)
        state["completed_step_outputs"]["3"].append(
            state["completed_step_outputs"]["3"][0]
        )

        with self.assertRaisesRegex(RuntimeError, "manifest.*invalid"):
            self.validate(state=state)

    def test_rejects_missing_required_manifest_output(self):
        state = copy.deepcopy(self.state)
        state["completed_step_outputs"]["93"].remove("rh_93_grid.json")

        with self.assertRaisesRegex(RuntimeError, "required output manifest entries"):
            self.validate(state=state)


if __name__ == "__main__":
    unittest.main()
