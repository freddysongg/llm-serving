"""Offline checks for matched cross-GPU evidence and cost units."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import modal

from test_p1_analysis import make_row, row_path

from harness import configuration_hash, dollars_per_million_output_tokens
from modal_l4 import P3_RAW_FILES, p3_all_in_hourly_dollars
from p3_analysis import (
    analyze_matched, comparison_hourly_rates, decode_p3_row, load_p3_volume_rows,
    main, matched_rows,
)

RATES = {
    "l4_gpu_dollars_per_second": 0.000222,
    "a10_gpu_dollars_per_second": 0.000306,
    "cpu_dollars_per_core_second": 0.0000131,
    "memory_dollars_per_gib_second": 0.00000222,
    "observed_utc": "2026-11-06T00:00:00Z",
    "source": "https://modal.com/pricing",
}


def make_a10_row(
    l4_row: dict[str, object], actual_gpu_name: str = "NVIDIA A10",
) -> dict[str, object]:
    """Keep the measured protocol identical while changing hardware evidence."""
    row = copy.deepcopy(l4_row)
    row["configuration"]["gpu"] = "A10"
    row["configuration"]["cpu_cores"] = 4
    row["configuration"]["memory_gib"] = 16
    row["rate_snapshot"] = {
        "gpu_dollars_per_second": RATES["a10_gpu_dollars_per_second"],
        "cpu_dollars_per_core_second": RATES["cpu_dollars_per_core_second"],
        "memory_dollars_per_gib_second": RATES["memory_dollars_per_gib_second"],
        "observed_utc": RATES["observed_utc"],
        "source": RATES["source"],
    }
    row["config_hash"] = configuration_hash(row["configuration"])
    row["actual_gpu_name"] = actual_gpu_name
    row["all_in_compute_dollars_per_hour"] = p3_all_in_hourly_dollars(
        row["rate_snapshot"]
    )
    row["raw_directory"] = "raw/attempt"
    row["raw_sha256"] = dict.fromkeys(P3_RAW_FILES, "a" * 64)
    return row


def a10_row_path(row: dict[str, object]) -> str:
    """Use the immutable P3 completion marker path."""
    return f"p3/{row['config_hash']}/{row['point_name']}.json"


class P3AnalysisTests(unittest.TestCase):
    """Require exact protocol matches and honest p95/cost labels."""

    def test_cost_uses_all_in_hourly_rate_and_output_tokens(self) -> None:
        """Per-second GPU, CPU, and GiB rates yield dollars per million tokens."""
        hourly = comparison_hourly_rates(RATES)
        self.assertAlmostEqual(hourly["L4"], 1.115712)
        self.assertAlmostEqual(hourly["A10"], 1.418112)
        self.assertAlmostEqual(hourly["A10"] / hourly["L4"], 1.271037687, places=8)
        rows = [make_row(8, repeat, measured_seconds=300, throughput=100)
                for repeat in (0, 1)]
        a10_rows = [make_a10_row(row) for row in rows]
        report = analyze_matched(rows, a10_rows, RATES)
        comparison = report["comparisons"][0]
        self.assertAlmostEqual(
            comparison["hardware"]["A10"]["estimated_dollars_per_million_output_tokens"],
            dollars_per_million_output_tokens(1.418112, 100),
        )
        self.assertAlmostEqual(
            comparison["hardware"]["L4"]["estimated_dollars_per_million_output_tokens"],
            dollars_per_million_output_tokens(1.115712, 100),
        )
        self.assertEqual(report["actual_modal_charges"], "separate billing record required")

    def test_marker_rejects_missing_corrupt_and_wrong_hardware_evidence(self) -> None:
        """A malformed marker cannot enter the matched comparison."""
        row = make_a10_row(make_row(8, 0, measured_seconds=300))
        encoded = json.dumps(row).encode()
        self.assertEqual(decode_p3_row(encoded, a10_row_path(row)), row)
        a10g_row = make_a10_row(make_row(8, 0, measured_seconds=300), "NVIDIA A10G")
        self.assertEqual(decode_p3_row(
            json.dumps(a10g_row).encode(), a10_row_path(a10g_row)
        ), a10g_row)
        with self.assertRaisesRegex(ValueError, "marker"):
            decode_p3_row(encoded, "p3/wrong.json")
        for change in ("raw_sha256", "actual_gpu_name", "configuration"):
            with self.subTest(change=change):
                corrupt = copy.deepcopy(row)
                if change == "raw_sha256":
                    del corrupt["raw_sha256"]["hardware.json"]
                elif change == "actual_gpu_name":
                    corrupt["actual_gpu_name"] = "NVIDIA L4"
                else:
                    corrupt["configuration"]["gpu"] = "L4"
                with self.assertRaises(ValueError):
                    decode_p3_row(json.dumps(corrupt).encode(), a10_row_path(row))

    def test_mixed_a10_device_names_are_visible_per_repeat(self) -> None:
        """One billed A10 pair can expose different underlying device names."""
        l4_rows = [make_row(8, repeat, measured_seconds=300)
                   for repeat in (0, 1)]
        a10_rows = [make_a10_row(l4_rows[0]),
                    make_a10_row(l4_rows[1], "NVIDIA A10G")]
        summary = analyze_matched(l4_rows, a10_rows, RATES)["comparisons"][0]["hardware"]
        self.assertEqual(summary["A10"]["observed_gpu_names_by_repeat"], {
            "0": "NVIDIA A10", "1": "NVIDIA A10G",
        })
        self.assertIsNone(summary["L4"]["observed_gpu_names_by_repeat"])

    def test_missing_p3_directory_is_empty_but_missing_marker_fails(self) -> None:
        """Before the first point, no P3 directory is an ordinary empty result."""
        volume = Mock()
        volume.iterdir.side_effect = modal.exception.NotFoundError("p3 missing")
        self.assertEqual(load_p3_volume_rows(volume), [])
        volume.read_file.assert_not_called()
        row = make_a10_row(make_row(1, 0))
        volume.iterdir.side_effect = None
        volume.iterdir.return_value = iter((SimpleNamespace(path=a10_row_path(row)),))
        volume.read_file.side_effect = modal.exception.NotFoundError("marker missing")
        with self.assertRaises(modal.exception.NotFoundError):
            load_p3_volume_rows(volume)

    def test_exact_protocol_match_rejects_revision_and_duration_changes(self) -> None:
        """A point with a changed model or window cannot borrow L4 evidence."""
        l4 = make_row(8, 0, measured_seconds=300)
        a10 = make_a10_row(l4)
        self.assertEqual(len(matched_rows([l4], [a10])[0]), 1)
        for changed in (
            make_a10_row(make_row(8, 0, measured_seconds=300, revision="other")),
            make_a10_row(make_row(8, 0, measured_seconds=600)),
        ):
            with self.subTest(changed=changed["configuration"]):
                matched_l4, matched_a10, unmatched = matched_rows([l4], [changed])
                self.assertEqual((matched_l4, matched_a10), ([], []))
                self.assertEqual(len(unmatched), 1)
        with self.assertRaisesRegex(ValueError, "duplicate A10"):
            matched_rows([l4], [a10, a10])

    def test_two_repeat_p95_and_slo_gate_both_hardware_costs(self) -> None:
        """One thin or failing repeat cannot support a cross-GPU cost claim."""
        l4_rows = [make_row(8, repeat, measured_seconds=300)
                   for repeat in (0, 1)]
        for changes in ({"samples": 99}, {"ttft": 3.01}, {"itl": 0.151}):
            with self.subTest(changes=changes):
                a10_rows = [make_a10_row(l4_rows[0]), make_a10_row(
                    make_row(8, 1, measured_seconds=300, **changes)
                )]
                hardware = analyze_matched(l4_rows, a10_rows, RATES)["comparisons"][0][
                    "hardware"
                ]["A10"]
                self.assertIsNone(hardware["conservative_goodput_tokens_per_second"])
                self.assertIsNone(hardware["estimated_dollars_per_million_output_tokens"])

    def test_rate_refresh_keeps_both_repeats_in_one_matched_group(self) -> None:
        """A newer billing observation does not fragment the same measurement."""
        l4_rows = [make_row(8, repeat, measured_seconds=300)
                   for repeat in (0, 1)]
        a10_rows = [make_a10_row(row) for row in l4_rows]
        a10_rows[1]["rate_snapshot"]["observed_utc"] = "2026-11-06T01:00:00Z"
        report = analyze_matched(l4_rows, a10_rows, RATES)
        self.assertEqual(report["matched_point_rows"], 2)
        self.assertEqual(len(report["curves"]["A10"]), 1)
        self.assertTrue(report["comparisons"][0]["hardware"]["A10"][
            "p95_evidence_sufficient"
        ])

    def test_short_curves_remain_unqualified_even_when_all_rows_match(self) -> None:
        """A complete 60-second matrix with thin p95 is not a winner."""
        l4_rows = [make_row(concurrency, repeat, measured_seconds=60, samples=20,
                            workload=workload, revision=model_format)
                   for model_format in ("bf16", "awq")
                   for workload in ("chat", "rag")
                   for concurrency in (1, 2, 4, 8, 16)
                   for repeat in (0, 1)]
        for row in l4_rows:
            row["configuration"]["model_format"] = row["configuration"]["model_revision"]
            row["config_hash"] = configuration_hash(row["configuration"])
        report = analyze_matched(l4_rows, [make_a10_row(row) for row in l4_rows], RATES)
        self.assertEqual(report["status"], "matched_curves_insufficient_p95_evidence")
        self.assertEqual(report["matched_point_rows"], 40)
        self.assertTrue(all(group["winner"] is None for gpu_groups in report["curves"].values()
                            for group in gpu_groups))

    def test_local_cli_writes_both_plots_and_incomplete_smoke_status(self) -> None:
        """One A10 smoke row pairs with L4 without implying a full curve."""
        l4 = make_row(1, 0, samples=4)
        a10 = make_a10_row(l4)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path, row in ((root / row_path(l4), l4),
                              (root / a10_row_path(a10), a10)):
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(row), encoding="utf-8")
            output = root / "analysis"
            arguments = [
                "--rows-dir", str(root), "--output-dir", str(output),
                "--l4-gpu-dollars-per-second", "0.000222",
                "--a10-gpu-dollars-per-second", "0.000306",
                "--cpu-dollars-per-core-second", "0.0000131",
                "--memory-dollars-per-gib-second", "0.00000222",
                "--observed-utc", "2026-11-06T00:00:00Z",
            ]
            self.assertEqual(main(arguments), 0)
            report = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "incomplete_matched_curves")
            self.assertEqual(len(list(output.glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
