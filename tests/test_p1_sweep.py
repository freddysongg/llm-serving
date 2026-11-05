"""Bounded P1 matrix scheduling without GPU use."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from p1_sweep import (
    BASELINE_POINTS,
    FULL_POINTS,
    POINT_WAIT_SECONDS,
    run_baseline_sweep,
    run_full_sweep,
    run_validation_batch,
    run_validation_pair,
)


class BaselineSweepTests(unittest.TestCase):
    """Run bounded, resumable BF16 baseline chunks in one Modal app."""

    def test_cli_requires_explicit_chunk(self) -> None:
        """Bare sweep invocation cannot start a GPU without a chunk bound."""
        script = Path(__file__).resolve().parents[1] / "p1_sweep.py"
        modal_cli = Path(sys.executable).with_name("modal")
        command = subprocess.run(
            [str(modal_cli), "run", str(script)],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertNotEqual(command.returncode, 0)
        self.assertIn("Missing option '--max-points'", command.stderr)

    def test_matrix_order_and_nonzero_chunk(self) -> None:
        """A later chunk reaches RAG instead of replaying the first points."""
        self.assertEqual(len(BASELINE_POINTS), 20)
        self.assertEqual(BASELINE_POINTS[0], ("chat", 1, 0))
        self.assertEqual(BASELINE_POINTS[9], ("chat", 16, 1))
        self.assertEqual(BASELINE_POINTS[10], ("rag", 1, 0))
        self.assertEqual(BASELINE_POINTS[19], ("rag", 16, 1))
        with (
            patch("p1_sweep.benchmark_point.spawn") as spawn,
            patch("builtins.print"),
        ):
            spawn.return_value.get.return_value = {
                "point_name": "test", "p95_evidence": "provisional",
            }
            run_baseline_sweep(start_index=10, max_points=2)
        self.assertEqual(spawn.call_args_list, [
            call(workload="rag", concurrency=1, repeat=0,
                 model_format="bf16", setting="baseline"),
            call(workload="rag", concurrency=1, repeat=1,
                 model_format="bf16", setting="baseline"),
        ])
        self.assertEqual(spawn.return_value.get.call_count, 2)
        spawn.return_value.get.assert_called_with(timeout=POINT_WAIT_SECONDS)

    def test_rejects_invalid_chunk_bounds(self) -> None:
        """A typo cannot silently launch an empty or oversized sweep."""
        for start_index, max_points in ((-1, 1), (20, 1), (0, 0), (0, 21)):
            with self.subTest(start_index=start_index, max_points=max_points):
                with self.assertRaises(ValueError):
                    run_baseline_sweep(start_index=start_index, max_points=max_points)

    def test_timeout_cancels_remote_call_and_stops(self) -> None:
        """An unscheduled or hung point cannot continue after the client gives up."""
        with (
            patch("p1_sweep.benchmark_point.spawn") as spawn,
            patch("builtins.print"),
        ):
            spawn.return_value.get.side_effect = TimeoutError("no L4")
            with self.assertRaisesRegex(TimeoutError, "no L4"):
                run_baseline_sweep(start_index=0, max_points=2)
        self.assertEqual(spawn.call_count, 1)
        spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)

    def test_remote_error_stops_before_next_point(self) -> None:
        """A failed point leaves the rest of its chunk unsubmitted."""
        with (
            patch("p1_sweep.benchmark_point.spawn") as spawn,
            patch("builtins.print"),
        ):
            spawn.return_value.get.side_effect = RuntimeError("bad report")
            with self.assertRaisesRegex(RuntimeError, "bad report"):
                run_baseline_sweep(start_index=0, max_points=2)
        self.assertEqual(spawn.call_count, 1)


class FullSweepTests(unittest.TestCase):
    """Keep the P1 matrix complete, bounded, and resumable by index."""

    def test_matrix_covers_each_requested_comparison_once(self) -> None:
        """A full pass includes all formats and the BF16 one-factor controls."""
        self.assertEqual(len(FULL_POINTS), 140)
        self.assertEqual(len(set(FULL_POINTS)), 140)
        self.assertEqual(FULL_POINTS[0], ("bf16", "baseline", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[20], ("fp8", "baseline", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[40], ("awq", "baseline", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[60], ("bf16", "baseline", "chat_prefix", 1, 0))
        self.assertEqual(FULL_POINTS[70],
                         ("bf16", "prefix_cache_on", "chat_prefix", 1, 0))
        self.assertEqual(FULL_POINTS[80], ("bf16", "ngram", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[100],
                         ("bf16", "max_num_seqs_4", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[120],
                         ("bf16", "max_num_seqs_16", "chat", 1, 0))
        self.assertEqual(FULL_POINTS[-1],
                         ("bf16", "max_num_seqs_16", "rag", 16, 1))

    def test_full_chunk_starts_at_requested_point(self) -> None:
        """A later chunk does not replay earlier formats."""
        with (patch("p1_sweep.benchmark_point.spawn") as spawn,
              patch("builtins.print")):
            spawn.return_value.get.return_value = {
                "point_name": "test", "p95_evidence": "provisional",
            }
            run_full_sweep(start_index=60, max_points=2)
        self.assertEqual(spawn.call_args_list, [
            call(workload="chat_prefix", concurrency=1, repeat=0,
                 model_format="bf16", setting="baseline"),
            call(workload="chat_prefix", concurrency=1, repeat=1,
                 model_format="bf16", setting="baseline"),
        ])
        self.assertEqual(spawn.return_value.get.call_count, 2)

    def test_full_chunk_rejects_invalid_or_unbounded_range(self) -> None:
        """A typo cannot start a different or excessively long GPU chunk."""
        for start_index, max_points in (
            (-1, 1), (140, 1), (0, 0), (0, 21), (139, 2), (True, 1), (0, True),
        ):
            with self.subTest(start_index=start_index, max_points=max_points):
                with self.assertRaises(ValueError):
                    run_full_sweep(start_index=start_index, max_points=max_points)

    def test_full_chunk_stops_on_first_remote_error(self) -> None:
        """A failed point does not submit later work in the chunk."""
        with (patch("p1_sweep.benchmark_point.spawn") as spawn,
              patch("builtins.print")):
            spawn.return_value.get.side_effect = RuntimeError("bad report")
            with self.assertRaisesRegex(RuntimeError, "bad report"):
                run_full_sweep(start_index=20, max_points=2)
        spawn.assert_called_once_with(
            workload="chat", concurrency=1, repeat=0,
            model_format="fp8", setting="baseline",
        )


class ValidationPairTests(unittest.TestCase):
    """Run exactly two long repeats within one bounded Modal app."""

    def test_validation_cli_requires_selection(self) -> None:
        """The pair command exposes every selector before any GPU work."""
        script = Path(__file__).resolve().parents[1] / "p1_validation.py"
        modal_cli = Path(sys.executable).with_name("modal")
        command = subprocess.run(
            [str(modal_cli), "run", f"{script}::validation_pair", "--help"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(command.returncode, 0, command.stderr)
        for option in ("--model-format", "--workload", "--setting",
                       "--concurrency", "--measured-seconds"):
            self.assertIn(f"{option} ", command.stdout)

    def test_pair_submits_each_repeat_once_and_waits_sequentially(self) -> None:
        """The second repeat starts only after the first completion returns."""
        events: list[tuple[str, int]] = []

        def spawn_point(**arguments: str | int) -> Mock:
            repeat = arguments["repeat"]
            events.append(("spawn", repeat))
            point_call = Mock()

            def complete_point(*, timeout: int) -> dict[str, str]:
                self.assertEqual(timeout, 6000)
                events.append(("complete", repeat))
                return {"point_name": "test", "p95_evidence": "sufficient"}

            point_call.get.side_effect = complete_point
            return point_call

        with (patch("p1_sweep.benchmark_point.spawn", side_effect=spawn_point) as spawn,
              patch("builtins.print")):
            run_validation_pair("bf16", "rag", "baseline", 2, 1200)
        self.assertEqual(spawn.call_args_list, [
            call(workload="rag", concurrency=2, repeat=0,
                 model_format="bf16", setting="baseline", measured_seconds=1200),
            call(workload="rag", concurrency=2, repeat=1,
                 model_format="bf16", setting="baseline", measured_seconds=1200),
        ])
        self.assertEqual(events, [
            ("spawn", 0), ("complete", 0), ("spawn", 1), ("complete", 1),
        ])

    def test_pair_rejects_invalid_selection_before_submitting(self) -> None:
        """The command cannot accidentally launch a 60s or invalid point."""
        invalid = (
            ("bf16", "rag", "baseline", 2, 60),
            ("bf16", "rag", "baseline", 2, 1201),
            ("other", "rag", "baseline", 2, 900),
            ("bf16", "other", "baseline", 2, 900),
            ("bf16", "rag", "other", 2, 900),
            ("bf16", "rag", "baseline", 0, 900),
        )
        with patch("p1_sweep.benchmark_point.spawn") as spawn:
            for selection in invalid:
                with self.subTest(selection=selection), self.assertRaises(ValueError):
                    run_validation_pair(*selection)
        spawn.assert_not_called()

    def test_pair_stops_on_first_failure_and_cancels_timeout(self) -> None:
        """A failed first repeat never schedules the second."""
        with (patch("p1_sweep.benchmark_point.spawn") as spawn,
              patch("builtins.print")):
            spawn.return_value.get.side_effect = TimeoutError("no L4")
            with self.assertRaisesRegex(TimeoutError, "no L4"):
                run_validation_pair("bf16", "rag", "baseline", 2, 900)
        self.assertEqual(spawn.call_count, 1)
        spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)


class ValidationBatchTests(unittest.TestCase):
    """Run selected repeat pairs in one bounded Modal app."""

    def test_batch_submits_selected_pairs_in_order(self) -> None:
        """Sparse selections retain paired repeats and one measured duration."""
        with (patch("p1_sweep.benchmark_point.spawn") as spawn,
              patch("builtins.print")):
            spawn.return_value.get.return_value = {
                "point_name": "test", "p95_evidence": "sufficient",
            }
            run_validation_batch("6,26", 300)
        self.assertEqual(spawn.call_args_list, [
            call(workload="chat", concurrency=8, repeat=0,
                 model_format="bf16", setting="baseline", measured_seconds=300),
            call(workload="chat", concurrency=8, repeat=1,
                 model_format="bf16", setting="baseline", measured_seconds=300),
            call(workload="chat", concurrency=8, repeat=0,
                 model_format="fp8", setting="baseline", measured_seconds=300),
            call(workload="chat", concurrency=8, repeat=1,
                 model_format="fp8", setting="baseline", measured_seconds=300),
        ])
        spawn.return_value.get.assert_called_with(timeout=6000)

    def test_batch_rejects_invalid_selection_before_submitting(self) -> None:
        """Malformed, duplicated, odd, or oversized selections never reach GPU."""
        invalid = ("", "14,", "15", "140", "-2", "14,14", ",".join(
            str(index) for index in range(0, 22, 2)
        ))
        with patch("p1_sweep.benchmark_point.spawn") as spawn:
            for pair_indices in invalid:
                with self.subTest(pair_indices=pair_indices), self.assertRaises(ValueError):
                    run_validation_batch(pair_indices, 300)
            with self.assertRaises(ValueError):
                run_validation_batch("14", 60)
        spawn.assert_not_called()

    def test_batch_validates_all_points_before_submitting(self) -> None:
        """One invalid later point cannot cause partial GPU spending."""
        with (patch("p1_sweep.point_configuration", side_effect=[{}, {}, ValueError("bad")])
              as configure, patch("p1_sweep.benchmark_point.spawn") as spawn):
            with self.assertRaisesRegex(ValueError, "bad"):
                run_validation_batch("14,34", 300)
        self.assertEqual(configure.call_count, 3)
        spawn.assert_not_called()
