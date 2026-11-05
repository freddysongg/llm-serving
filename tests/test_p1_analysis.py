"""Offline analysis of published P1 completion rows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness import configuration_hash, dollars_per_million_output_tokens
from p1_analysis import (
    L4_HOURLY_DOLLARS,
    analyze_rows,
    decode_row,
    group_plot_path,
    load_volume_rows,
    main,
)


def make_row(concurrency=1, repeat=0, **changes):
    """Construct a row consistent with the published marker schema."""
    parameters = {
        "throughput": 100.0, "ttft": 1.0, "itl": 0.1, "samples": 100,
        "workload": "chat", "setting": "baseline", "revision": "revision-a",
        "errors": 0, "vllm_version": "0.21.0", "seed": 42,
        "measured_seconds": 60,
    }
    parameters.update(changes)
    configuration = {
        "model_format": "bf16", "model_revision": parameters["revision"],
        "workload": parameters["workload"], "setting": parameters["setting"],
        "gpu": "L4", "concurrency": concurrency,
        "repeat": repeat, "ttft_slo_seconds": 3.0, "itl_slo_seconds": 0.15,
        "vllm_version": parameters["vllm_version"], "seed": parameters["seed"],
        "measured_seconds": parameters["measured_seconds"],
    }
    return {
        "configuration": configuration,
        "config_hash": configuration_hash(configuration),
        "point_name": f"{parameters['workload']}-c{concurrency}-r{repeat}",
        "workload": parameters["workload"],
        "target_concurrency": concurrency, "repeat": repeat,
        "successful_requests": parameters["samples"],
        "errored_requests": parameters["errors"],
        "incomplete_requests": 0,
        "total_requests": parameters["samples"] + parameters["errors"],
        "ttft_sample_count": parameters["samples"],
        "itl_sample_count": parameters["samples"],
        "output_tokens_per_second": parameters["throughput"],
        "ttft_p95_seconds": parameters["ttft"],
        "itl_p95_seconds": parameters["itl"],
        "p95_evidence": "sufficient" if parameters["samples"] >= 100 else "provisional",
        "counter_deltas": {
            "vllm:num_preemptions_total": 2.0,
            "vllm:prefix_cache_hits_total": 24.0,
            "vllm:prefix_cache_queries_total": 30.0,
        },
        "gauge_peaks": {"vllm:num_requests_waiting": 3.0},
        "gpu_telemetry": {"mean_utilization_percent": 72.0},
    }


def row_path(row):
    """Place a synthetic row where the publisher would create its marker."""
    return f"p1/{row['config_hash']}/{row['point_name']}.json"


class FakeVolume:
    """Make raw reads fail so the small-row boundary is exercised."""

    def __init__(self, row):
        self.path = row_path(row)
        self.encoded = json.dumps(row).encode("utf-8")
        self.read_paths = []

    def iterdir(self, path, *, recursive):
        """Yield one marker and one nearby raw JSON file."""
        assert (path, recursive) == ("p1", True)
        return iter((SimpleNamespace(path=self.path),
                     SimpleNamespace(path=f"{self.path[:-5]}/raw/measured.json")))

    def read_file(self, path):
        """Record each remote file actually requested."""
        self.read_paths.append(path)
        if path != self.path:
            raise AssertionError("analysis fetched raw evidence")
        return iter((self.encoded[:10], self.encoded[10:]))


class P1AnalysisTests(unittest.TestCase):
    """Check grouping, claim gates, source boundary, and CLI output."""

    def test_volume_reads_only_completion_markers(self):
        """Volume access leaves all raw artifacts remote."""
        row = make_row()
        volume = FakeVolume(row)
        self.assertEqual(load_volume_rows(volume), [row])
        self.assertEqual(volume.read_paths, [row_path(row)])

    def test_decode_rejects_identity_and_sample_mismatch(self):
        """A malformed summary cannot enter an analysis group."""
        row = make_row()
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            decode_row(json.dumps(row).encode(), "p1/invalid/chat-c1-r0.json")
        row["p95_evidence"] = "provisional"
        with self.assertRaisesRegex(ValueError, "p95 evidence"):
            decode_row(json.dumps(row).encode(), row_path(row))
        row["p95_evidence"] = "sufficient"
        row["counter_deltas"].pop("vllm:num_preemptions_total")
        with self.assertRaisesRegex(ValueError, "invalid diagnostics"):
            decode_row(json.dumps(row).encode(), row_path(row))

    def test_groups_by_revision_workload_and_setting(self):
        """Unrelated experiments cannot compete for the same winner."""
        rows = [make_row(), make_row(revision="revision-b"),
                make_row(workload="rag"), make_row(setting="ngram")]
        summaries = analyze_rows(rows)
        self.assertEqual(len(summaries), 4)
        self.assertEqual({(group["model_revision"], group["workload"], group["setting"])
                          for group in summaries}, {
                              ("revision-a", "chat", "baseline"),
                              ("revision-b", "chat", "baseline"),
                              ("revision-a", "rag", "baseline"),
                              ("revision-a", "chat", "ngram"),
                          })

    def test_protocol_change_never_pairs_repeats(self):
        """Two versions of one visible setting remain distinct experiments."""
        rows = [make_row(1, 0, vllm_version="0.21.0"),
                make_row(1, 1, vllm_version="0.22.0")]
        summaries = analyze_rows(rows)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(len({group["group_hash"] for group in summaries}), 2)
        self.assertNotEqual(group_plot_path(summaries[0], Path("analysis")),
                            group_plot_path(summaries[1], Path("analysis")))
        self.assertTrue(all(group["winner"] is None for group in summaries))

    def test_long_candidate_pair_is_confirmed_without_curve_winner(self):
        """Two 300-second c8 repeats confirm c8 without claiming an optimum."""
        long_rows = [make_row(8, 0, throughput=100, measured_seconds=300),
                     make_row(8, 1, throughput=80, measured_seconds=300)]
        summaries = analyze_rows([make_row(8, 0), *long_rows])
        self.assertEqual(len(summaries), 2)
        long_summary = next(group for group in summaries
                            if group["measured_seconds"] == 300)
        self.assertIsNone(long_summary["winner"])
        self.assertFalse(long_summary["two_repeat_curve_complete"])
        self.assertEqual(long_summary["confirmed_operating_points"], [{
            "concurrency": 8,
            "conservative_goodput_tokens_per_second": 80,
            "estimated_dollars_per_million_output_tokens": (
                dollars_per_million_output_tokens(L4_HOURLY_DOLLARS, 80)
            ),
        }])

    def test_long_pair_needs_both_supported_slo_repeats(self):
        """A thin or failing repeat cannot confirm the operating point."""
        for repeat_changes in ({"samples": 99}, {"ttft": 3.01}, {"itl": 0.151}):
            with self.subTest(repeat_changes=repeat_changes):
                rows = [make_row(8, 0, measured_seconds=300),
                        make_row(8, 1, measured_seconds=300, **repeat_changes)]
                summary = analyze_rows(rows)[0]
                self.assertEqual(summary["confirmed_operating_points"], [])
                self.assertIsNone(summary["winner"])

    def test_winner_requires_both_repeats_and_both_latency_limits(self):
        """A high rate is not goodput without two supported SLO repeats."""
        rows = [
            make_row(1, 0, throughput=100), make_row(1, 1, throughput=90),
            make_row(2, 0, throughput=200), make_row(2, 1, throughput=180, samples=99),
            make_row(4, 0, throughput=300), make_row(4, 1, throughput=280, ttft=3.01),
            make_row(8, 0, throughput=400), make_row(8, 1, throughput=380, itl=0.151),
        ]
        summary = analyze_rows(rows)[0]
        self.assertIsNone(summary["winner"])
        self.assertEqual(summary["provisional_winner"]["concurrency"], 1)
        self.assertEqual(summary["provisional_winner"]["conservative_goodput_tokens_per_second"],
                         90)
        self.assertFalse(summary["two_repeat_curve_complete"])
        self.assertEqual(summary["points"][3]["p95_evidence"], "provisional")

    def test_estimated_cost_uses_conservative_measured_rate(self):
        """Price the slower repeat at the pinned steady-state L4 rate."""
        rows = [make_row(concurrency, repeat, throughput=80 if repeat else 100)
                for concurrency in (1, 2, 4, 8, 16) for repeat in (0, 1)]
        summary = analyze_rows(rows)[0]
        expected = dollars_per_million_output_tokens(L4_HOURLY_DOLLARS, 80)
        self.assertAlmostEqual(L4_HOURLY_DOLLARS, 1.1172)
        self.assertAlmostEqual(summary["winner"]["estimated_dollars_per_million_output_tokens"],
                               expected)

    def test_published_diagnostics_and_derived_rates_reach_summary(self):
        """The point exposes counters, gauges, utilization, and error rate."""
        row = make_row(errors=5)
        point = analyze_rows([row])[0]["points"][0]
        self.assertEqual(point["total_requests"], 105)
        self.assertEqual(point["counter_deltas"], row["counter_deltas"])
        self.assertEqual(point["gauge_peaks"], row["gauge_peaks"])
        self.assertEqual(point["gpu_telemetry"], row["gpu_telemetry"])
        self.assertAlmostEqual(point["error_rate"], 5 / 105)
        self.assertEqual(point["preemption_delta"], 2.0)
        self.assertEqual(point["prefix_cache_hit_delta"], 24.0)
        self.assertEqual(point["prefix_cache_query_delta"], 30.0)
        self.assertEqual(point["mean_gpu_utilization_percent"], 72.0)
        self.assertEqual(point["peak_waiting_requests"], 3.0)

    def test_no_rows_returns_incomplete_without_artifacts(self):
        """An empty row set cannot yield an apparent benchmark result."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "p1").mkdir()
            output_directory = root / "analysis"
            self.assertEqual(main(["--rows-dir", str(root), "--output-dir",
                                   str(output_directory)]), 2)
            self.assertFalse(output_directory.exists())

    def test_local_cli_writes_summary_and_plot(self):
        """The local path emits a plot and labeled summary without Modal."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for repeat in (0, 1):
                row = make_row(repeat=repeat)
                path = root / row_path(row)
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(row), encoding="utf-8")
            output_directory = root / "analysis"
            self.assertEqual(main(["--rows-dir", str(root), "--output-dir",
                                   str(output_directory)]), 0)
            summary = json.loads((output_directory / "summary.json").read_text())
            self.assertEqual(summary["status"], "incomplete_observed_curves")
            self.assertIn("publication-time only", summary["raw_validation"])
            self.assertEqual(len(list(output_directory.glob("*.png"))), 1)

    def test_complete_curve_status_distinguishes_slo_outcome(self):
        """Complete observed curves can have or lack a qualified winner."""
        for ttft, expected_status in (
            (1.0, "complete_observed_curves_with_slo_winner"),
            (3.01, "complete_observed_curves_no_slo_winner"),
        ):
            with self.subTest(ttft=ttft), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for concurrency in (1, 2, 4, 8, 16):
                    for repeat in (0, 1):
                        row = make_row(concurrency, repeat, ttft=ttft)
                        path = root / row_path(row)
                        path.parent.mkdir(parents=True)
                        path.write_text(json.dumps(row), encoding="utf-8")
                output_directory = root / "analysis"
                self.assertEqual(main(["--rows-dir", str(root), "--output-dir",
                                       str(output_directory)]), 0)
                summary = json.loads((output_directory / "summary.json").read_text())
                self.assertEqual(summary["status"], expected_status)

    def test_complete_markers_with_thin_p95_cannot_claim_global_winner(self):
        """A fast provisional c2 leaves a complete marker curve unresolved."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for concurrency in (1, 2, 4, 8, 16):
                for repeat in (0, 1):
                    row = make_row(
                        concurrency, repeat,
                        throughput=200 if concurrency == 2 else 100,
                        samples=99 if concurrency == 2 else 100,
                    )
                    path = root / row_path(row)
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(row), encoding="utf-8")
            output_directory = root / "analysis"
            self.assertEqual(main(["--rows-dir", str(root), "--output-dir",
                                   str(output_directory)]), 0)
            report = json.loads((output_directory / "summary.json").read_text())
            group = report["groups"][0]
            self.assertTrue(group["two_repeat_curve_complete"])
            self.assertFalse(group["two_repeat_curve_evidence_sufficient"])
            self.assertIsNone(group["winner"])
            self.assertEqual({point["concurrency"] for point in
                              group["confirmed_operating_points"]}, {1, 4, 8, 16})
            self.assertEqual(report["status"],
                             "complete_observed_curves_insufficient_p95_evidence")

    def test_selected_long_pair_does_not_make_matrix_incomplete(self):
        """A long c8 confirmation leaves the 60-second matrix status intact."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                make_row(concurrency, repeat, samples=99)
                for concurrency in (1, 2, 4, 8, 16) for repeat in (0, 1)
            ]
            rows.extend(make_row(8, repeat, measured_seconds=300)
                        for repeat in (0, 1))
            for row in rows:
                path = root / row_path(row)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(row), encoding="utf-8")
            output_directory = root / "analysis"
            self.assertEqual(main(["--rows-dir", str(root), "--output-dir",
                                   str(output_directory)]), 0)
            report = json.loads((output_directory / "summary.json").read_text())
            self.assertEqual(report["status"],
                             "complete_observed_curves_insufficient_p95_evidence")
            long_group = next(group for group in report["groups"]
                              if group["measured_seconds"] == 300)
            self.assertEqual(len(long_group["confirmed_operating_points"]), 1)
            self.assertIsNone(long_group["winner"])

    def test_extra_concurrency_cannot_become_grid_winner(self):
        """A valid c32 pair stays visible without changing the c1 to c16 optimum."""
        grid_rows = [
            make_row(concurrency, repeat, throughput=100 if concurrency == 1 else 80)
            for concurrency in (1, 2, 4, 8, 16) for repeat in (0, 1)
        ]
        for extra_samples in (99, 100):
            with self.subTest(extra_samples=extra_samples):
                extra_rows = [
                    make_row(32, repeat, throughput=500, samples=extra_samples)
                    for repeat in (0, 1)
                ]
                group = analyze_rows([*grid_rows, *extra_rows])[0]
                self.assertTrue(group["two_repeat_curve_evidence_sufficient"])
                self.assertEqual(group["winner"]["concurrency"], 1)
                self.assertEqual(group["out_of_grid_concurrencies"], [32])
                self.assertEqual(len(group["points"]), 12)
                confirmed = {point["concurrency"] for point in
                             group["confirmed_operating_points"]}
                self.assertEqual(32 in confirmed, extra_samples == 100)


if __name__ == "__main__":
    unittest.main()
