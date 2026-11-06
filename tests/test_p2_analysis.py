"""Check P2 curve completeness, matching, and raw-row validation routing."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import configuration_hash
from p2_analysis import (
    CONCURRENCIES, MATCH_FIELDS, POLICIES, REPEATS, analyze_rows, load_rows,
    save_summary,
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


if __name__ == "__main__":
    unittest.main()
