"""No-network, no-publish rehearsal of the exact refresh workflow's season handoff."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github/workflows/thursday-nfl-edge.yml").read_text()
FANTASY_STEPS = {
    "Run fantasy ROS model": "fantasy_ros.py",
    "Build opponent-adjusted fantasy leaderboard": "fantasy_leaderboard.py",
    "Build current-week fantasy trade market": "fantasy_trade_market.py",
    "Build EPA-based fantasy ROS and playoff SOS": "fantasy_epa_sos.py",
}


def run_block(name):
    step = WORKFLOW.split("      - name: " + name + "\n", 1)[1].split("\n      - name:", 1)[0]
    body = step.split("        run: |\n", 1)[1]
    return "\n".join(line[10:] for line in body.splitlines() if line.startswith("          "))


class TestNFLModelContext(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "src").mkdir()
        (self.root / "outputs").mkdir()
        (self.root / "src/resolve_model_context.py").write_text(
            (ROOT / "src/resolve_model_context.py").read_text()
        )
        self.report = self.root / "outputs/model_report.json"
        self.env_file = self.root / "github-env"
        self.env = dict(os.environ, GITHUB_ENV=str(self.env_file),
                        REQUESTED_SEASON="", REQUESTED_WEEK="")
        # Simulate January 1, 2027 even when the test is run at another time.
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        date = bin_dir / "date"
        date.write_text("#!/bin/sh\nprintf '2027\\n'\n")
        date.chmod(0o755)
        python = bin_dir / "python"
        python.write_text("#!/bin/sh\nexec " + sys.executable + ' "$@"\n')
        python.chmod(0o755)
        self.env["PATH"] = str(bin_dir) + os.pathsep + self.env["PATH"]

    def run_step(self, name):
        return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", run_block(name)],
                              cwd=self.root, env=self.env, capture_output=True, text=True)

    def write_report(self, season=2026, week=17):
        self.report.write_text(json.dumps({"current_season": season, "target_week": week}))

    def handoff(self):
        result = self.run_step("Resolve season and week from weekly model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.env.update(line.split("=", 1) for line in self.env_file.read_text().splitlines())

    def rehearse_consumers(self, season):
        for name, filename in FANTASY_STEPS.items():
            with self.subTest(step=name):
                (self.root / "src" / filename).write_text(
                    "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
                )
                result = self.run_step(name)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = json.loads(result.stdout)
                self.assertEqual(args[args.index("--season") + 1], str(season))
                if filename in ("fantasy_trade_market.py", "fantasy_epa_sos.py"):
                    self.assertEqual(args[args.index("--end-week") + 1], "17")

    def test_january_rollover_all_four_consumers(self):
        self.write_report()
        self.handoff()
        self.assertEqual(self.env["NFL_MODEL_WEEK"], "17")
        self.rehearse_consumers(2026)

    def test_explicit_override(self):
        self.write_report(2025, 16)
        self.env.update(REQUESTED_SEASON="2025", REQUESTED_WEEK="16")
        self.handoff()
        self.assertEqual(self.env["NFL_MODEL_WEEK"], "16")
        self.rehearse_consumers(2025)

    def test_missing_or_malformed_or_mismatched_report_fails_closed(self):
        cases = [None, "{", "[]", '{"current_season": "2026", "target_week": 17}',
                 '{"current_season": 2026, "target_week": true}',
                 '{"current_season": 2026, "target_week": 0}',
                 '{"current_season": 2027, "target_week": 17}',
                 '{"current_season": 2026, "target_week": 18}']
        self.env.update(REQUESTED_SEASON="2026", REQUESTED_WEEK="17")
        for value in cases:
            with self.subTest(report=value):
                if self.report.exists():
                    self.report.unlink()
                if value is not None:
                    self.report.write_text(value)
                if self.env_file.exists():
                    self.env_file.unlink()
                result = self.run_step("Resolve season and week from weekly model")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.env_file.read_text(), "")

    def test_stale_report_removed_before_weekly_model(self):
        self.write_report()
        (self.root / "src/nfl_edge.py").write_text("pass\n")
        result = self.run_step("Run weekly model")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.report.exists())
        result = self.run_step("Resolve season and week from weekly model")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.env_file.read_text(), "")

    def test_workflow_removes_old_report_and_handoff_precedes_consumers(self):
        self.assertLess(run_block("Run weekly model").index("rm -f outputs/model_report.json"),
                        run_block("Run weekly model").index("python src/nfl_edge.py"))
        self.assertLess(WORKFLOW.index("Resolve season and week from weekly model"),
                        WORKFLOW.index("Publish independent team forecasts"))
        for name in FANTASY_STEPS:
            self.assertNotIn("date +%Y", run_block(name))
            self.assertIn('--season "$NFL_MODEL_SEASON"', run_block(name))
        self.assertIn('--week "$NFL_MODEL_WEEK"', run_block("Build quarterback matchup scenarios"))


if __name__ == "__main__":
    unittest.main()
