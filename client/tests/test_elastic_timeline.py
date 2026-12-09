"""Elastic action timeline: hold/tap classification and interval-aware execution.

The batch protocol is time-relative (six slices, 200 ms in total). On hardware
where a decision takes longer than that, the executor must stretch the batch over
the measured interval and keep the difference between a deliberate hold and a
one-shot tap, otherwise clicks become charged attacks and holds are cut short.
"""

from concurrent.futures import Future
import sys
from threading import Event
import time
import unittest
from unittest.mock import patch

WINDOWS_ONLY = unittest.skipUnless(sys.platform == "win32", "Windows input layer")


def batch(spec, mouse=(0, 0, 0)):
    return [(tuple(mouse), list(keys)) for keys in spec]


class FakeGame:
    """Minimal stand-in for GeneralGameEnv used by run._execute_batch."""

    action_duration = 1 / 30

    def __init__(self, active_keys, held_ms, holds=()):
        self.active_keys = set(active_keys)
        self.held_ms_map = dict(held_ms)
        self.last_hold_keys = set(holds)
        self.stop_event = Event()
        self.released = []
        self.retained = None

    def _check_realtime_input(self):
        pass

    def held_ms(self, key):
        return self.held_ms_map.get(key, 0.0)

    def _release_keys(self, keys):
        for key in set(keys):
            self.active_keys.discard(key)
            self.released.append(key)

    def nudge_mouse(self, dx, dy):
        pass

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None,
             target_ms=None):
        if on_batch_complete is not None:
            on_batch_complete()
        if keep_inputs is not None:
            self.retained = keep_inputs()


@WINDOWS_ONLY
class ElasticTimelineTests(unittest.TestCase):
    def _env(self, tap_ms=90):
        from lumine2_client.env.game_env import GeneralGameEnv

        env = object.__new__(GeneralGameEnv)
        env.tap_ms = tap_ms
        env.active_keys = set()
        env._key_pressed_at = {}
        env.last_hold_keys = set()
        env._executing_realtime = True
        env.action_duration = 1 / 30
        env.recorded = []

        def record(mouse, desired, deadline):
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            env.recorded.append((frozenset(desired), mouse))

        env._apply_slice = record
        return env

    def test_classify_splits_holds_from_taps(self):
        env = self._env()
        cases = [
            (batch([["LMB"]] * 6), {"LMB"}),
            (batch([["LMB"], [], [], [], [], []]), set()),
            (batch([[], [], ["W"], ["W"], ["W"], ["W"]]), set()),
            (batch([["W"], ["W", "F"], ["W"], ["W"], ["W"], ["W"]]), {"w"}),
        ]
        for action, expected in cases:
            with self.subTest(action=action):
                holds, _spans = env.classify_action(action)
                self.assertEqual(holds, expected)

    def test_tap_is_not_stretched_by_the_interval(self):
        env = self._env()
        action = batch([[], ["LMB"], ["LMB"], ["LMB"], ["LMB"], ["LMB"]])
        env._execute_elastic(action, 400.0)
        pressed = [index for index, (desired, _m) in enumerate(env.recorded) if "LMB" in desired]
        self.assertEqual(len(env.recorded), 6)
        # 90 ms of press inside a 400 ms batch covers roughly two slices, not five.
        self.assertLessEqual(len(pressed), 3)
        self.assertGreaterEqual(len(pressed), 1)

    def test_hold_spans_the_batch_and_is_recorded(self):
        env = self._env()
        env._execute_elastic(batch([["W"]] * 6), 400.0)
        pressed = [index for index, (desired, _m) in enumerate(env.recorded) if "w" in desired]
        self.assertEqual(pressed, [0, 1, 2, 3, 4, 5])
        self.assertEqual(env.last_hold_keys, {"w"})

    def test_mouse_total_delta_is_unchanged_by_the_stretch(self):
        env = self._env()
        env._execute_elastic(batch([[]] * 6, mouse=(10, -4, 0)), 400.0)
        total = sum(mouse[0] for _desired, mouse in env.recorded)
        self.assertEqual(total, 60)

    def test_hold_is_exempt_from_release_keys_at_the_boundary(self):
        from lumine2_client.run import _execute_batch

        game = FakeGame({"w"}, {"w": 500.0}, holds={"w"})
        pending = Future()
        timing = {"action_started_monotonic": time.perf_counter(), "action_target_duration_ms": 200}
        with patch("lumine2_client.run.INPUT_HANDOFF_GRACE_SECONDS", 0.02):
            _execute_batch(game, batch([["W"]] * 6), timing, {"w"}, next_response=pending)
        self.assertNotIn("w", game.released)
        self.assertIn("w", game.active_keys)

    def test_tap_is_released_at_the_boundary(self):
        from lumine2_client.run import _execute_batch

        game = FakeGame({"LMB"}, {"LMB": 100.0}, holds=())
        pending = Future()
        timing = {"action_started_monotonic": time.perf_counter(), "action_target_duration_ms": 200}
        # The tap guard is off by default now, so enable it explicitly here.
        with (patch("lumine2_client.run.INPUT_HANDOFF_GRACE_SECONDS", 0.02),
              patch("lumine2_client.run.TAP_HOLD_MS", 250.0)):
            _execute_batch(game, batch([["LMB"]] * 6), timing, set(), next_response=pending)
        self.assertIn("LMB", game.released)


if __name__ == "__main__":
    unittest.main()
