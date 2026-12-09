"""Package relocation must preserve entry points, configuration and prompts."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client import cli, config, paths
from lumine2_client.model import client


class PackageTests(unittest.TestCase):
    def test_config_and_prompts_resolve_from_another_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            code = (
                "from lumine2_client import paths, cli, config; import json; "
                "games = cli.list_games(); config.read_config(None, games); "
                "print(json.dumps([str(paths.CONFIG_PATH), str(paths.PROMPT_ROOT), len(games)]))"
            )
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=directory,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                capture_output=True, text=True, check=True,
            )
        config_path, prompt_path, count = json.loads(result.stdout)
        self.assertEqual(Path(config_path), ROOT / "config.json")
        self.assertEqual(Path(prompt_path), ROOT / "prompts")
        self.assertEqual(count, len(list((ROOT / "prompts" / "games").glob("*.txt"))))

    def test_every_game_loads_both_mode_endings(self):
        for game in cli.list_games():
            for mode in ("reasoning", "instant"):
                with self.subTest(game=game, mode=mode), redirect_stdout(io.StringIO()):
                    template = cli.load_prompt(game, mode)
                    prompt = cli.build_system_prompt(template, "migration test", history_rounds=15)
                    self.assertIn("migration test", prompt)
                    self.assertNotIn("<instruction>", prompt)
                    self.assertNotIn("<history_rounds>", prompt)

    def test_cli_overrides_still_win_over_game_defaults(self):
        args = cli.parse_args(["--game", "genshin_impact_cn", "--instruction", "override", "--process-name", "Test.exe"])
        config.apply_config(args, cli.list_games())
        self.assertEqual(args.instruction, "override")
        self.assertEqual(args.process_name, "Test.exe")
        # Per-game defaults still apply for anything the CLI did not set. Compare
        # against config.json instead of assuming a non-empty handoff key list,
        # since deployments may legitimately clear it.
        game_config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))["games"]["genshin_impact_cn"]
        merged = cli.parse_args(["--game", "genshin_impact_cn"])
        config.apply_config(merged, cli.list_games())
        self.assertEqual(merged.instruction, game_config["instruction"])
        self.assertEqual(sorted(merged.handoff_release_keys),
                         sorted(game_config.get("handoff_release_keys", [])))

    def test_existing_launch_script_and_module_entry_have_the_same_options(self):
        outputs = []
        for command in ([sys.executable, str(ROOT / "run.py"), "--help"],
                        [sys.executable, "-m", "lumine2_client", "--help"]):
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
            outputs.append(result.stdout.split("options:", 1)[1])
        self.assertEqual(*outputs)
        self.assertIn("--game", outputs[0])
        self.assertIn("--config", outputs[0])

    def test_local_modules_do_not_shadow_the_client_package(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("config", "cli", "model", "env", "step_log"):
                (Path(directory) / f"{name}.py").write_text("raise AssertionError('wrong module')\n")
            subprocess.run(
                [sys.executable, "-m", "lumine2_client", "--help"], cwd=directory,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                capture_output=True, text=True, check=True,
            )

    def test_dotenv_locations_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            work = Path(directory) / "work"
            project.mkdir()
            work.mkdir()
            (project / ".env").write_text("MODEL_BASE_URL=http://project\nMODEL_NAME=project\n")
            (work / ".env").write_text("MODEL_BASE_URL=http://work\nMODEL_NAME=work\n")
            with patch.object(client, "CLIENT_ROOT", project), patch.object(Path, "cwd", return_value=work):
                self.assertEqual(client._dotenv_candidates(), [project / ".env", work / ".env"])
                with patch.dict(os.environ, {"MODEL_BASE_URL": "http://explicit"}, clear=True), \
                        patch.object(client, "_DOTENV_LOADED", False):
                    client._load_dotenv()
                    self.assertEqual(os.environ["MODEL_BASE_URL"], "http://explicit")
                    self.assertEqual(os.environ["MODEL_NAME"], "work")

    def test_check_server_config_logs_optional_sampling_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            for reasoning, expected_keys, omitted_keys in (
                (True, ("reasoning_temperature", "reasoning_top_p", "action_temperature", "action_top_p"), ()),
                (False, ("action_temperature", "action_top_p"), ("reasoning_temperature", "reasoning_top_p")),
            ):
                log_path = Path(directory) / f"run_{reasoning}.jsonl"
                mc = client.ModelClient("http://127.0.0.1:8000/v1/chat/completions", "Lumine2")
                health = {
                    "reasoning": reasoning,
                    "force_thinking_steps": 120 if reasoning else -1,
                    "action_window_frames": 120 if reasoning else 135,
                    "reasoning_history_rounds": 15,
                    "max_len": 131072,
                    "reasoning_temperature": 1.0,
                    "reasoning_top_p": 0.95,
                    "action_temperature": 1.0,
                    "action_top_p": 0.99,
                }
                response = type("Resp", (), {
                    "raise_for_status": lambda self: None,
                    "json": lambda self: health,
                })()
                buf = io.StringIO()
                with patch.object(mc, "_request", return_value=response), redirect_stdout(buf):
                    cfg = mc.check_server_config(log_path=log_path)
                for key in expected_keys:
                    self.assertEqual(cfg[key], health[key])
                    self.assertIn(f'"{key}"', buf.getvalue())
                for key in omitted_keys:
                    self.assertNotIn(key, cfg)
                saved = json.loads(Path(f"{log_path}.server.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual(saved["server_config"], cfg)


if __name__ == "__main__":
    unittest.main()
