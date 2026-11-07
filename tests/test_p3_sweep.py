"""Offline checks for A10 point selection and rate preflight."""

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from harness import configuration_hash
from modal_l4 import (
    P3_GPU_MODEL, P3_RAW_FILES, observed_a10_name, point_configuration,
    point_path, p3_all_in_hourly_dollars, run_benchmark_point, validate_p3_evidence,
    validate_point_row,
)
from p3_sweep import BASELINE_POINTS, SELECTED_POINTS, rate_snapshot, run_points


def current_rates() -> dict[str, object]:
    """Return a fresh snapshot with explicit per-second units."""
    return rate_snapshot(
        0.000306, 0.0000131, 0.00000222,
        datetime.now(timezone.utc).isoformat(),
    )


class P3SweepTests(unittest.TestCase):
    """Prevent stale prices, invalid hardware identity, and partial submissions."""

    def test_a10_configuration_has_separate_point_identity(self) -> None:
        """A10 cannot resume an L4 row or silently change the serving protocol."""
        rates = current_rates()
        l4 = point_configuration("chat", 8, 0, "bf16", measured_seconds=300)
        a10 = point_configuration(
            "chat", 8, 0, "bf16", measured_seconds=300, gpu="A10",
        )
        self.assertNotIn("rate_snapshot", a10)
        self.assertEqual(rates["source"], "https://modal.com/pricing")
        self.assertEqual(a10["gpu"], "A10")
        self.assertEqual(a10["server_command"], l4["server_command"])
        self.assertNotEqual(point_path(Path("/results"), l4),
                            point_path(Path("/results"), a10))
        self.assertIn("/p3/", str(point_path(Path("/results"), a10)))

    def test_rate_refresh_does_not_create_a_second_measurement_point(self) -> None:
        """A later pricing check must resume the same A10 evidence marker."""
        first_rates = current_rates()
        later_rates = dict(first_rates, observed_utc=(datetime.now(timezone.utc)
                            + timedelta(minutes=1)).isoformat())
        first = point_configuration("chat", 8, 0, "bf16", measured_seconds=300,
                                    gpu="A10")
        later = point_configuration("chat", 8, 0, "bf16", measured_seconds=300,
                                    gpu="A10")
        self.assertNotEqual(first_rates, later_rates)
        self.assertEqual(point_path(Path("/results"), first),
                         point_path(Path("/results"), later))

    def test_rate_snapshot_rejects_invalid_units_and_staleness(self) -> None:
        """A paid run requires finite positive prices observed within one day."""
        observed = datetime.now(timezone.utc).isoformat()
        for invalid in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rate_snapshot(invalid, 0.0000131, 0.00000222, observed)
        with self.assertRaisesRegex(ValueError, "past day"):
            rate_snapshot(0.000306, 0.0000131, 0.00000222,
                          (datetime.now(timezone.utc) - timedelta(days=2)).isoformat())
        with self.assertRaisesRegex(ValueError, "UTC"):
            rate_snapshot(0.000306, 0.0000131, 0.00000222,
                          datetime.now().isoformat())

    def test_sweep_keeps_only_requested_baselines_and_matched_pairs(self) -> None:
        """The 40-point curve and selected long pairs use fixed settings."""
        self.assertEqual(len(BASELINE_POINTS), 40)
        self.assertEqual(len(SELECTED_POINTS), 10)
        self.assertEqual({(fmt, workload, concurrency, duration)
                          for fmt, workload, concurrency, _, duration in SELECTED_POINTS}, {
                              ("awq", "chat", 8, 300),
                              ("awq", "rag", 4, 300),
                              ("bf16", "chat", 8, 300),
                              ("bf16", "rag", 2, 1200),
                              ("bf16", "rag", 4, 600),
                          })
        self.assertEqual(SELECTED_POINTS[8:10], (
            ("bf16", "rag", 4, 0, 600),
            ("bf16", "rag", 4, 1, 600),
        ))

    def test_chunk_validates_every_point_before_spending(self) -> None:
        """A bad later configuration cannot submit an earlier GPU point."""
        rates = current_rates()
        points = (("bf16", "chat", 1, 0, 60),
                  ("bf16", "chat", 1, 1, 61))
        with patch("p3_sweep.benchmark_a10.spawn") as spawn:
            with self.assertRaisesRegex(ValueError, "measured_seconds"):
                run_points(points, 0, 2, rates)
        spawn.assert_not_called()

    def test_chunk_submits_one_resumable_a10_point(self) -> None:
        """One bounded call carries its rate snapshot and measured duration."""
        rates = current_rates()
        with patch("p3_sweep.benchmark_a10.spawn") as spawn:
            spawn.return_value.get.return_value = {
                "point_name": "chat-c1-r0", "p95_evidence": "provisional",
            }
            with patch("builtins.print"):
                run_points(BASELINE_POINTS, 0, 1, rates)
        spawn.assert_called_once_with(
            workload="chat", concurrency=1, repeat=0, model_format="bf16",
            measured_seconds=60, rate_snapshot=rates,
        )


class P3RunnerTests(unittest.TestCase):
    """Check the physical-device evidence boundary without a paid GPU."""

    def test_a10_hardware_capture_rejects_a_different_device(self) -> None:
        """A mismatched allocation cannot publish an A10 cost point."""
        with patch("modal_l4.subprocess.run") as query:
            query.return_value = Mock(stdout=f"{P3_GPU_MODEL}\n")
            self.assertEqual(observed_a10_name(), P3_GPU_MODEL)
            query.return_value.stdout = "NVIDIA A10G\n"
            self.assertEqual(observed_a10_name(), "NVIDIA A10G")
            query.return_value.stdout = "NVIDIA L4\n"
            with self.assertRaisesRegex(ValueError, "expected one"):
                observed_a10_name()

    def test_a10_raw_hardware_is_required_before_resume(self) -> None:
        """A missing or altered hardware capture cannot validate a marker."""
        rates = current_rates()
        configuration = point_configuration(
            "chat", 1, 0, gpu="A10",
        )
        with tempfile.TemporaryDirectory() as directory:
            row_path = point_path(Path(directory), configuration)
            raw_directory = row_path.parent / "raw" / "attempt"
            raw_directory.mkdir(parents=True)
            row = {
                "configuration": configuration,
                "config_hash": configuration_hash(configuration),
                "workload": "chat",
                "target_concurrency": 1,
                "repeat": 0,
                "target_prompt_tokens": configuration["target_prompt_tokens"],
                "target_output_tokens": configuration["output_tokens"],
                "raw_directory": "raw/attempt",
                "actual_gpu_name": P3_GPU_MODEL,
                "rate_snapshot": rates,
                "all_in_compute_dollars_per_hour": p3_all_in_hourly_dollars(
                    rates
                ),
            }
            self.assertIn("hardware.json", P3_RAW_FILES)
            with self.assertRaisesRegex(ValueError, "incomplete or corrupt"):
                validate_point_row(row, row_path)
            (raw_directory / "rates.json").write_text(
                json.dumps(rates), encoding="utf-8"
            )
            (raw_directory / "hardware.json").write_text(
                json.dumps({"actual_gpu_name": "NVIDIA L4"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "hardware evidence mismatch"):
                validate_point_row(row, row_path)
            (raw_directory / "hardware.json").write_text(
                json.dumps({"actual_gpu_name": "NVIDIA A10G"}), encoding="utf-8"
            )
            row["actual_gpu_name"] = "NVIDIA A10G"
            validate_p3_evidence(row, configuration, raw_directory)
            row["actual_gpu_name"] = P3_GPU_MODEL
            with self.assertRaisesRegex(ValueError, "hardware evidence mismatch"):
                validate_p3_evidence(row, configuration, raw_directory)

    def test_a10_mismatch_blocks_server_start(self) -> None:
        """The allocated GPU is checked before any measured profile starts."""
        rates = current_rates()
        configuration = point_configuration(
            "chat", 1, 0, gpu="A10",
        )
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory, "model")
            model_path.mkdir()
            (model_path / "config.json").write_text("{}", encoding="utf-8")
            with (patch("modal_l4.observed_a10_name", side_effect=ValueError("wrong GPU")),
                  patch("modal_l4.execute_point_profiles") as profiles):
                with self.assertRaisesRegex(ValueError, "wrong GPU"):
                    run_benchmark_point(
                        configuration, model_path, Path(directory, "results"), Mock(), rates
                    )
            profiles.assert_not_called()
            self.assertEqual(list(Path(directory).glob("results/p3/*/*.json")), [])


if __name__ == "__main__":
    unittest.main()
