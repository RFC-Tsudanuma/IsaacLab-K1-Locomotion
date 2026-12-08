import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import task_runner as runner


class ExecutionOrderTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            runner.TaskSpec(task="flat", name="flat"),
            runner.TaskSpec(task="uneven", name="uneven"),
        ]
        self.entries = runner._build_sweep_entries(
            {}, self.tasks, runner.SweepAxis([10, 112]), runner.SweepAxis([5, 12.57]), True
        )

    def test_default_preserves_indexes_and_configured_order(self):
        self.assertEqual(runner._execution_entries(self.entries, "ascending"), self.entries)

    def test_descending_preserves_stages_and_canonical_indexes(self):
        ordered = runner._execution_entries(self.entries, "descending")
        self.assertEqual([entry.index for entry in ordered], [6, 7, 4, 5, 2, 3, 0, 1])
        self.assertEqual(
            [(entry.effort, entry.velocity, entry.task_spec.name) for entry in ordered[:4]],
            [(112, 12.57, "flat"), (112, 12.57, "uneven"), (112, 5, "flat"), (112, 5, "uneven")],
        )
        self.assertEqual([entry.index for entry in self.entries], list(range(8)))

    def test_no_limit_sweep_preserves_task_order(self):
        entries = runner._build_sweep_entries(
            {}, self.tasks, runner.SweepAxis([None]), runner.SweepAxis([None]), True
        )
        self.assertEqual(runner._execution_entries(entries, "descending"), entries)

    def test_invalid_order_is_reported(self):
        with self.assertRaisesRegex(ValueError, "execution_order"):
            runner._execution_entries(self.entries, "reverse")

    def test_flat_config_dry_run_orders_and_filters(self):
        script = Path(runner.__file__)
        for args, expected in [
            ([], list(range(21))),
            (["--execution-order", "descending"], list(reversed(range(21)))),
            (["--execution-order", "descending", "--index-ranges", "18-20", "--limit", "2"], [20, 19]),
        ]:
            with self.subTest(args=args):
                result = subprocess.run(
                    [
                        sys.executable, str(script), "--config",
                        str(script.with_name("task_runner_config_flat_torque.yaml")),
                        "--dry-run", "--ignore-completed", *args,
                    ],
                    capture_output=True, text=True, check=True,
                )
                indexes = re.findall(r"^\[(\d+)\] task=", result.stdout, re.MULTILINE)
                self.assertEqual([int(index) for index in indexes], expected)
                if "--execution-order" in args:
                    self.assertIn("effort_limit=112.0, velocity_limit=12.57", result.stdout)

    def test_descending_chain_and_checkpoint_resume(self):
        script = Path(runner.__file__)
        config = runner._load_yaml(script.with_name("task_runner_config_flat_torque.yaml"))
        config["base"]["execution_order"] = "descending"
        config["sweep"].update(
            tasks=[
                {"task": "Isaac-Velocity-Flat-K1-v0", "name": "flat"},
                {"task": "Isaac-Velocity-Uneven10cm-K1-v0", "name": "uneven"},
            ],
            chain_resume=True,
            effort_limit={"values": [10, 112]},
            velocity_limit={"values": [5, 12.57]},
        )
        with tempfile.TemporaryDirectory() as directory:
            config["base"]["experiment_name"] = directory
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(runner.yaml.safe_dump(config), encoding="utf-8")
            checkpoint = Path(directory) / "flat_knee_eff112_vel5" / "model_5000.pt"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            for args, expected in [
                ([], [6, 7, 4, 5, 2, 3, 0, 1]),
                (["--resume-checkpoint", str(checkpoint)], [4, 5, 2, 3, 0, 1]),
            ]:
                with self.subTest(args=args):
                    result = subprocess.run(
                        [sys.executable, str(script), "--config", str(config_path),
                         "--dry-run", "--ignore-completed", *args],
                        capture_output=True, text=True, check=True,
                    )
                    indexes = re.findall(r"^\[(\d+)\] task=", result.stdout, re.MULTILINE)
                    self.assertEqual([int(index) for index in indexes], expected)
                    self.assertIn("<latest checkpoint of [4] flat_knee_eff112_vel5>", result.stdout)
                    self.assertNotIn("] blocked", result.stdout)


if __name__ == "__main__":
    unittest.main()
