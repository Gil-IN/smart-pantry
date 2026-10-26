import unittest

from pantry.vision.state_machine import Action, ScannerStateMachine, State, Thresholds

FPS = 10
DT = 1 / FPS


def run(sm, segments, t0=0.0):
    """segments: list of (seconds, motion, presence). Returns list of actions."""
    t, actions = t0, []
    for secs, motion, presence in segments:
        for _ in range(int(round(secs * FPS))):
            actions.append(sm.step(t, motion, presence))
            t += DT
    return actions, t


class StateMachineTest(unittest.TestCase):
    def setUp(self):
        self.sm = ScannerStateMachine(Thresholds())

    def test_idle_learns_background(self):
        actions, _ = run(self.sm, [(1, 0.0, 0.0)])
        self.assertEqual(self.sm.state, State.IDLE)
        self.assertTrue(all(a is Action.LEARN_BACKGROUND for a in actions))

    def test_no_scan_while_hand_is_moving(self):
        actions, _ = run(self.sm, [(2, 0.2, 0.3)])
        self.assertNotIn(Action.SCAN, actions)
        self.assertEqual(self.sm.state, State.MOTION)

    def test_scan_after_item_settles(self):
        actions, _ = run(self.sm, [(0.5, 0.2, 0.3), (0.6, 0.001, 0.3)])
        self.assertIn(Action.SCAN, actions)
        self.assertEqual(self.sm.state, State.SCANNING)

    def test_hand_wave_returns_to_idle_without_scan(self):
        actions, _ = run(self.sm, [(0.5, 0.2, 0.3), (1.0, 0.0, 0.0)])
        self.assertNotIn(Action.SCAN, actions)
        self.assertEqual(self.sm.state, State.IDLE)

    def test_one_item_held_long_registers_once(self):
        _, t = run(self.sm, [(0.5, 0.2, 0.3), (0.5, 0.001, 0.3)])
        self.assertEqual(self.sm.state, State.SCANNING)
        self.sm.scan_succeeded(t)
        actions, _ = run(self.sm, [(10, 0.001, 0.3)], t0=t)  # still holding it
        self.assertNotIn(Action.SCAN, actions)
        self.assertEqual(self.sm.state, State.COOLDOWN)

    def test_rearms_after_item_leaves(self):
        _, t = run(self.sm, [(0.5, 0.2, 0.3), (0.5, 0.001, 0.3)])
        self.sm.scan_succeeded(t)
        _, t = run(self.sm, [(1.0, 0.0, 0.0)], t0=t)
        self.assertEqual(self.sm.state, State.IDLE)
        actions, _ = run(self.sm, [(0.5, 0.2, 0.3), (0.5, 0.001, 0.3)], t0=t)
        self.assertIn(Action.SCAN, actions)

    def test_gives_up_after_timeout(self):
        actions, _ = run(self.sm, [(0.5, 0.2, 0.3), (4, 0.001, 0.3)])
        self.assertIn(Action.GIVE_UP, actions)
        self.assertEqual(actions.count(Action.GIVE_UP), 1)
        self.assertEqual(self.sm.state, State.COOLDOWN)

    def test_rotating_item_rescans(self):
        actions, _ = run(self.sm, [(0.5, 0.2, 0.3), (0.5, 0.001, 0.3), (0.3, 0.1, 0.3), (0.5, 0.001, 0.3)])
        self.assertEqual(self.sm.state, State.SCANNING)
        kinds = [s for _, _, s in self.sm.transitions]
        self.assertGreaterEqual(kinds.count(State.SCANNING), 2)

    def test_lighting_change_resets_background(self):
        actions, _ = run(self.sm, [(0.2, 0.9, 0.95), (0.6, 0.0, 0.95)])
        self.assertIn(Action.RESET_BACKGROUND, actions)
        self.assertNotIn(Action.SCAN, actions)
        self.assertIn(State.IDLE, [new for _, old, new in self.sm.transitions if old is State.MOTION])

    def test_item_left_on_counter_is_absorbed(self):
        _, t = run(self.sm, [(0.5, 0.2, 0.3), (0.5, 0.001, 0.3)])
        self.sm.scan_succeeded(t)
        actions, _ = run(self.sm, [(20.3, 0.0, 0.3)], t0=t)  # presence drops to 0 after the reset in real life
        self.assertEqual(actions.count(Action.RESET_BACKGROUND), 1)
        self.assertNotIn(Action.SCAN, actions)
        self.assertIn((State.COOLDOWN, State.IDLE), [(o, n) for _, o, n in self.sm.transitions])


if __name__ == "__main__":
    unittest.main()
