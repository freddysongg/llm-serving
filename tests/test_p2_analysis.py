"""Check P2 curve completeness, matching, and raw-row validation routing."""

import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from harness import configuration_hash
from p2_analysis import (
    CONCURRENCIES, MATCH_FIELDS, POLICIES, REPEATS, analyze_rows, load_rows,
    main, plot_policy, publish_bundle, save_summary,
)


class P2AnalysisTests(unittest.TestCase):
    """Keep experimental comparisons tied to one validated trace."""

    results_root = Path("/p2-analysis-fixture")

    def row(self, policy: str, concurrency: int, repeat: int,
            *, is_sufficient: bool = True) -> tuple[Path, dict[str, object]]:
        """Build one compact published-row stand-in for pure summary tests."""
        settings = dict.fromkeys(MATCH_FIELDS, "fixed")
        settings.update({
            "policy": policy,
            "concurrency": concurrency,
            "repeat": repeat,
            "request_count": 128,
            "output_tokens": 256,
            "shared_source_sha256": {"p2_simulator.py": "fixed"},
        })
        if policy != POLICIES[-1]:
            settings["router_source_sha256"] = "a" * 64
        samples = 127 if is_sufficient else 31
        backend = {
            "selected_requests": 64,
            "counter_deltas": {
                "vllm:prefix_cache_hits_total": 10.0,
                "vllm:prefix_cache_queries_total": 100.0,
            },
            "peak_waiting_requests": 0,
            "peak_running_requests": 1,
            "metrics_sample_count": 2,
        }
        row = {
            "configuration": settings,
            "config_hash": configuration_hash(settings),
            "backend_metrics": [backend, backend],
            "offered_requests": 128,
            "measured_requests": samples,
            "successful_requests": samples,
            "errored_requests": 0,
            "incomplete_requests": 0,
            "ttft_sample_count": samples,
            "itl_sample_count": samples,
            "ttft_p95_seconds": 0.5,
            "itl_p95_seconds": 0.05,
            "output_tokens_per_second": 20.0 + repeat,
            "goodput_tokens_per_second": 10.0 + repeat if is_sufficient else None,
            "p95_evidence": "sufficient" if is_sufficient else "provisional",
            "slo_qualified": True if is_sufficient else None,
            "metrics_scrape_failures": 0,
        }
        row_path = self.results_root / "p2" / row["config_hash"] / (
            f"{policy}-c{concurrency}-r{repeat}.json"
        )
        return row_path, row

    def test_full_grid_has_repeat_spread_without_a_global_winner(self) -> None:
        """Summarize all paired points without promoting simulator results."""
        rows = [self.row(policy, concurrency, repeat)
                for policy in POLICIES for concurrency in CONCURRENCIES
                for repeat in REPEATS]
        summary = analyze_rows(rows, self.results_root)
        self.assertTrue(summary["complete"])
        self.assertTrue(summary["all_points_p95_sufficient"])
        self.assertEqual(summary["observed_point_count"], 32)
        self.assertEqual(summary["missing_points"], [])
        self.assertNotIn("winner", summary)
        self.assertEqual(summary["runs"][0]["cache_hit_ratio"], 0.1)
        self.assertEqual(summary["runs"][0]["cache_query_tokens"], 200.0)
        self.assertEqual(summary["repeat_spread"][0]["output_tokens_per_second"], {
            "min": 20.0, "max": 21.0, "span": 1.0,
        })
        self.assertTrue(summary["repeat_spread"][0]["both_repeats_slo_qualified"])

    def test_missing_points_and_provisional_tail_remain_explicit(self) -> None:
        """One pilot-sized row cannot acquire a qualified p95 or repeat range."""
        summary = analyze_rows([self.row("round_robin", 1, 0,
                                         is_sufficient=False)], self.results_root)
        self.assertFalse(summary["complete"])
        self.assertFalse(summary["all_points_p95_sufficient"])
        self.assertEqual(len(summary["missing_points"]), 31)
        self.assertEqual(summary["runs"][0]["p95_evidence"], "provisional")
        self.assertIsNone(summary["runs"][0]["goodput_tokens_per_second"])
        self.assertIsNone(summary["repeat_spread"][0]["ttft_p95_seconds"])
        self.assertIsNone(summary["repeat_spread"][0]["both_repeats_slo_qualified"])

    def test_mismatched_trace_and_duplicate_point_fail(self) -> None:
        """No curve combines different offered requests or duplicate identities."""
        first = self.row("round_robin", 1, 0)
        second = self.row("least_waiting", 1, 0)
        second[1]["configuration"]["request_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "fixed workload"):
            analyze_rows([first, second], self.results_root)
        with self.assertRaisesRegex(ValueError, "duplicate point"):
            analyze_rows([first, first], self.results_root)
        second = self.row("least_waiting", 1, 0)
        second[1]["configuration"]["shared_source_sha256"] = {
            "p2_simulator.py": "changed",
        }
        with self.assertRaisesRegex(ValueError, "fixed workload"):
            analyze_rows([first, second], self.results_root)

    def test_policy_setting_drift_fails(self) -> None:
        """A policy must keep the same router settings across its curve."""
        first = self.row("prefix_affinity", 1, 0)
        second = self.row("prefix_affinity", 2, 0)
        second[1]["configuration"]["max_inflight_gap"] = 2
        with self.assertRaisesRegex(ValueError, "settings changed"):
            analyze_rows([first, second], self.results_root)

    def test_custom_policies_require_one_router_source(self) -> None:
        """A policy curve cannot compare different local proxy implementations."""
        round_robin = self.row("round_robin", 1, 0)
        least_waiting = self.row("least_waiting", 1, 0)
        least_waiting[1]["configuration"]["router_source_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "custom router source"):
            analyze_rows([round_robin, least_waiting], self.results_root)

    def test_short_tail_cannot_claim_sufficient_p95(self) -> None:
        """A direct caller cannot promote fewer than 100 observations."""
        short = self.row("round_robin", 1, 0, is_sufficient=False)
        short[1]["p95_evidence"] = "sufficient"
        with self.assertRaisesRegex(ValueError, "inconsistent p95"):
            analyze_rows([short], self.results_root)

    def test_loader_calls_owning_raw_validator(self) -> None:
        """A published marker alone cannot stand in for its raw bundle."""
        custom = self.row("round_robin", 1, 0)
        reference = self.row(POLICIES[-1], 1, 0)
        with tempfile.TemporaryDirectory() as directory:
            results_root = Path(directory)
            for namespace, entry in (("p2", custom), ("p2_reference", reference)):
                row_path = results_root / namespace / "hash" / entry[0].name
                row_path.parent.mkdir(parents=True, exist_ok=True)
                row_path.write_text(json.dumps(entry[1]), encoding="utf-8")
            with (patch("p2_analysis.validate_custom_point") as custom_validator,
                  patch("p2_analysis.validate_reference_point") as reference_validator):
                self.assertEqual(len(load_rows(results_root)), 2)
                custom_validator.assert_called_once()
                reference_validator.assert_called_once()
                reference_validator.side_effect = ValueError("raw digest mismatch")
                with self.assertRaisesRegex(ValueError, "raw digest mismatch"):
                    load_rows(results_root)

    def test_summary_replacement_is_atomic(self) -> None:
        """A partial analysis never remains as a completion artifact."""
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "analysis" / "summary.json"
            save_summary({"complete": False}, output_path)
            save_summary({"complete": True}, output_path)
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")),
                             {"complete": True})
            self.assertEqual(list(output_path.parent.glob("*.tmp")), [])

    def test_policy_plot_shows_repeats_latency_limits_and_errors(self) -> None:
        """A saved curve must expose load, repeat spread, and SLO context."""
        rows = [self.row("round_robin", concurrency, repeat,
                         is_sufficient=(concurrency, repeat) != (8, 1))
                for concurrency in CONCURRENCIES for repeat in REPEATS]
        rows[-1][1]["errored_requests"] = 2
        summary = analyze_rows(rows, self.results_root)
        with tempfile.TemporaryDirectory() as directory:
            from matplotlib import pyplot  # pylint: disable=import-outside-toplevel

            with patch.object(pyplot, "close") as close_figure:
                plot_path = plot_policy(summary, "round_robin", Path(directory))
                figure = pyplot.gcf()
                self.assertTrue(plot_path.is_file())
                self.assertGreater(plot_path.stat().st_size, 0)
                self.assertEqual(len(figure.axes), 4)
                self.assertEqual(list(figure.axes[0].lines[0].get_xdata()),
                                 list(CONCURRENCIES))
                self.assertEqual(list(figure.axes[3].lines[1].get_ydata()),
                                 [0, 0, 0, 2])
                self.assertEqual(list(figure.axes[1].lines[-1].get_ydata()),
                                 [3.0, 3.0])
                self.assertEqual(list(figure.axes[2].lines[-1].get_ydata()),
                                 [150.0, 150.0])
                self.assertNotEqual(
                    len(figure.axes[0].collections[0].get_paths()[0].vertices),
                    len(figure.axes[0].collections[-1].get_paths()[0].vertices),
                )
                self.assertIn("x provisional",
                              figure.axes[0].get_legend().get_title().get_text())
                close_figure.assert_called_once_with(figure)
            pyplot.close(figure)

    def test_cli_replaces_missing_policy_curve_with_no_data_plot(self) -> None:
        """A shorter rerun refreshes every policy without touching other files."""
        with tempfile.TemporaryDirectory() as directory:
            work_root = Path(directory)
            one_point_root = work_root / "one_point"
            empty_root = work_root / "empty"
            empty_root.mkdir()
            for policy in POLICIES:
                row_path, row = self.row(policy, 1, 0)
                namespace = "p2_reference" if policy == POLICIES[-1] else "p2"
                published_row = (one_point_root / namespace / row["config_hash"]
                                 / row_path.name)
                published_row.parent.mkdir(parents=True, exist_ok=True)
                published_row.write_text(json.dumps(row), encoding="utf-8")
            output_path = work_root / "analysis" / "summary.json"
            with (patch("p2_analysis.validate_custom_point"),
                  patch("p2_analysis.validate_reference_point")):
                with patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                        str(one_point_root), "--output",
                                        str(output_path)]):
                    main()
            first_digests = {
                policy: sha256((output_path.parent / f"{policy}-curve.png")
                               .read_bytes()).hexdigest()
                for policy in POLICIES
            }
            sentinel = output_path.parent / "unrelated.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                    str(empty_root), "--output", str(output_path)]):
                main()
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8"))[
                "observed_point_count"], 0)
            for policy in POLICIES:
                plot_path = output_path.parent / f"{policy}-curve.png"
                self.assertNotEqual(sha256(plot_path.read_bytes()).hexdigest(),
                                    first_digests[policy])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_cli_keeps_published_artifacts_on_plot_render_failure(self) -> None:
        """A failed plot save cannot publish a newer summary or partial image."""
        from matplotlib import pyplot  # pylint: disable=import-outside-toplevel
        from matplotlib.figure import Figure  # pylint: disable=import-outside-toplevel

        with tempfile.TemporaryDirectory() as directory:
            one_point_root = Path(directory) / "one_point"
            empty_root = Path(directory) / "empty"
            empty_root.mkdir()
            row_path, row = self.row("round_robin", 1, 0)
            published_row = one_point_root / "p2" / row["config_hash"] / row_path.name
            published_row.parent.mkdir(parents=True)
            published_row.write_text(json.dumps(row), encoding="utf-8")
            output_path = Path(directory) / "analysis" / "summary.json"
            with (patch("p2_analysis.validate_custom_point"),
                  patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                     str(one_point_root), "--output",
                                     str(output_path)])):
                main()
            old_artifacts = {
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in output_path.parent.iterdir() if path.is_file()
            }
            original_savefig = Figure.savefig
            save_count = 0

            def fail_second_save(figure, filename, *args, **kwargs):
                nonlocal save_count
                save_count += 1
                if save_count == 2:
                    Path(filename).write_bytes(b"partial png")
                    raise OSError("injected plot save failure")
                return original_savefig(figure, filename, *args, **kwargs)

            open_figures = set(pyplot.get_fignums())
            with (patch.object(Figure, "savefig", fail_second_save),
                  patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                     str(empty_root), "--output", str(output_path)])):
                with self.assertRaisesRegex(OSError, "injected plot save failure"):
                    main()
            self.assertEqual({
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in output_path.parent.iterdir() if path.is_file()
            }, old_artifacts)
            self.assertEqual({path.name for path in output_path.parent.iterdir()},
                             set(old_artifacts))
            self.assertEqual(set(pyplot.get_fignums()), open_figures)

    def test_cli_restores_prior_bundle_on_final_replace_failure(self) -> None:
        """One failed final rename cannot leave mixed plot generations."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row_path, row = self.row("round_robin", 1, 0)
            published_row = (root / "one_point" / "p2" / row["config_hash"]
                             / row_path.name)
            published_row.parent.mkdir(parents=True)
            published_row.write_text(json.dumps(row), encoding="utf-8")
            (root / "empty").mkdir()
            output_path = root / "analysis" / "summary.json"
            with (patch("p2_analysis.validate_custom_point"),
                  patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                     str(root / "one_point"), "--output",
                                     str(output_path)])):
                main()
            sentinel = output_path.parent / "unrelated.txt"
            sentinel.write_text("keep", encoding="utf-8")
            old_artifacts = {
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in output_path.parent.iterdir()
            }
            original_replace = os.replace
            publish_count = 0

            def fail_second_publish(source, destination):
                nonlocal publish_count
                if Path(destination).parent == output_path.parent:
                    publish_count += 1
                    if publish_count == 2:
                        raise OSError("injected final replace failure")
                return original_replace(source, destination)

            with (patch("p2_analysis.os.replace", fail_second_publish),
                  patch("sys.argv", ["p2_analysis.py", "--results-dir",
                                     str(root / "empty"), "--output",
                                     str(output_path)])):
                with self.assertRaisesRegex(OSError, "injected final replace failure"):
                    main()
            self.assertEqual({
                path.name: sha256(path.read_bytes()).hexdigest()
                for path in output_path.parent.iterdir() if path.is_file()
            }, old_artifacts)
            self.assertEqual({path.name for path in output_path.parent.iterdir()},
                             set(old_artifacts))

    def test_unrepairable_rollback_reports_and_retains_backup(self) -> None:
        """A failed restore must expose the original bytes for manual repair."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_path = root / "analysis" / "summary.json"
            output_path.parent.mkdir()
            staged_directory = root / "staged"
            staged_directory.mkdir()
            filenames = [f"{policy}-curve.png" for policy in POLICIES]
            filenames.append(output_path.name)
            for filename in filenames:
                (output_path.parent / filename).write_bytes(b"old")
                (staged_directory / filename).write_bytes(b"new")
            original_replace = os.replace
            publish_count = 0

            def fail_publish_and_restore(source, destination):
                nonlocal publish_count
                if Path(source).parent == staged_directory:
                    publish_count += 1
                    if publish_count == 2:
                        raise OSError("publish failed")
                if Path(source).suffix == ".bak":
                    raise OSError("restore failed")
                return original_replace(source, destination)

            with patch("p2_analysis.os.replace", fail_publish_and_restore):
                with self.assertRaises(ExceptionGroup) as caught:
                    publish_bundle(staged_directory, output_path)
            self.assertIn("rollback incomplete", str(caught.exception))
            self.assertEqual(len(caught.exception.exceptions), 3)
            backups = list(output_path.parent.glob("*.bak"))
            self.assertEqual(len(backups), 5)
            self.assertTrue(all(backup.read_bytes() == b"old" for backup in backups))


if __name__ == "__main__":
    unittest.main()
