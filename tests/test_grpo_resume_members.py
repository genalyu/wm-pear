from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pear.envs.robodojo.start_guard import launch
from pear.models.n0.replicas import recover_member, run_group
from pear.models.n0.episode_policy import Recorded


class LaunchTest(unittest.TestCase):
    @patch("builtins.open")
    @patch("fcntl.flock")
    @patch("subprocess.Popen")
    @patch("os.killpg")
    def test_expiry_only_before_first_frame(self, kill, start, lock, opened):
        stalled, good = MagicMock(pid=123), MagicMock(pid=456)
        stalled.poll.return_value = None
        good.wait.return_value = 0
        start.side_effect = [stalled, good]
        with patch.object(Path, "exists", side_effect=[False, False, False, False, True, True, True]):
            with patch("time.monotonic", side_effect=[1, 99, 100]):
                self.assertEqual(launch(["cmd"], "lock", timeout=10), 0)
        kill.assert_called_once_with(123, 9)
        good.wait.assert_called_once()
        self.assertEqual(start.call_count, 2)

    @patch("builtins.open")
    @patch("fcntl.flock")
    @patch("subprocess.Popen")
    def test_no_retry_after_observation(self, start, lock, opened):
        start.return_value.wait.return_value = 4
        with patch.object(Path, "exists", side_effect=[False, True, True, True]):
            self.assertEqual(launch(["cmd"], "lock"), 4)
        start.assert_called_once()


class GroupTest(unittest.TestCase):
    def setUp(self):
        self.reqs = [dict(directory=Path(f"new/case-37-{i}"), case=dict(split="train", task="cover_blocks"),
                          temperature=.8, policy_id="v", seed=i) for i in range(4)]

    def load(self, path):
        i = int(path.parent.name.split("-")[-1])
        return SimpleNamespace(root=path.parent, episode=dict(
            split="train", task="cover_blocks", seed=i, policy_id="v", temperature=.8, success=False,
            steps=[0], frames=[{"rgb": ["a.png"]}, {"rgb": ["b.png"]}], old_logp=[[]], actions=[{}]))

    def test_resume_identity(self):
        req = self.reqs[0]
        with patch.object(Path, "is_file", return_value=True), patch.object(Recorded, "load", self.load):
            self.assertIsNotNone(recover_member(Path("old"), req))
            for bad in (dict(case={"split":"test"}), dict(case={"split":"train", "task":"other"}),
                        dict(policy_id="w"), dict(temperature=1.), dict(seed=22)):
                self.assertIsNone(recover_member(Path("old"), {**req, **bad}))
        with patch.object(Path, "is_file", side_effect=[True, False]), patch.object(Recorded, "load", self.load):
            self.assertIsNone(recover_member(Path("old"), req))

    def test_only_missing_members_sampled(self):
        main = MagicMock(version="v")
        main.run.return_value = "v"
        pool = MagicMock()
        pool.submit.return_value.result.return_value = "v"
        def present(p):
            return p.name != "episode.json" or p.parent.name.endswith(("-1", "-3"))
        with patch.object(Path, "is_file", present), patch.object(Recorded, "load", self.load):
            rows = run_group(main, [pool], "checkpoint", self.reqs, previous=Path("old"))
        self.assertEqual([r.episode["seed"] for r in rows], [0, 1, 2, 3])
        self.assertEqual([r.root.parent.name for r in rows], ["new", "old", "new", "old"])
        main.run.assert_called_once_with("checkpoint", [self.reqs[0]])
        self.assertEqual(pool.submit.call_args.args[-1], [self.reqs[2]])
