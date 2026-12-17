import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from pear.models.n0.replicas import partition, run_group
from pear.models.n0.stream_run import cases, resume_meta, schedule
from pear.models.n0.unified_sft import REQUIRED
from pear.models.n0.stream_grpo import advantages


class GroupTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(partition(list("01234567"), 2), ["0,1,2,3", "4,5,6,7"])
        for devices in ("0011", "012", "01"):
            with self.assertRaises(ValueError):
                partition(list(devices), 2)

    def test_versions(self):
        sampler = Mock()
        sampler.run.return_value = "old"
        pool = Mock()
        pool.submit.return_value.result.return_value = "other"
        requests = [dict(policy_id="old", seed=i) for i in range(4)]
        with self.assertRaisesRegex(RuntimeError, "Drifting"):
            run_group(sampler, [pool], Path("policy"), requests)
        self.assertEqual(sampler.run.call_args.args[1], requests[::2])
        self.assertEqual(pool.submit.call_args.args[-1], requests[1::2])

    def test_resume(self):
        names = ["press_by_number", "cover_blocks"] + [str(i) for i in range(52)]
        layouts = dict.fromkeys(names, 10)
        queue = list(cases("train", layouts, 7))
        self.assertEqual({(c["suite"], c["task"]) for c in queue}, REQUIRED)
        self.assertEqual(len(queue), 132)
        self.assertEqual(len(list(cases("test", layouts, 7))), 368)
        args = SimpleNamespace(resume=Path("progress.pt"), checkpoint=Path("model.pt"),
                               seed=7, group_size=4, temperature=.8, lr=1e-6)
        state = dict(meta=dict(stage="sampling", initial="123", queue=queue, schedule=schedule(args),
                               index=1, sampled=[(queue[0]["suite"], queue[0]["task"])], optimizer={}))
        with patch.object(torch, "load", return_value=state), patch("pear.models.n0.stream_run.digest", return_value="123"):
            self.assertEqual(resume_meta(args, queue)["index"], 1)
            args.temperature = .9
            with self.assertRaises(ValueError):
                resume_meta(args, queue)
            args.temperature = .8
            state["meta"]["sampled"] = []
            with self.assertRaises(ValueError):
                resume_meta(args, queue)

    def test_holdout(self):
        d = dict(suite="robodojo", task="press_by_number", policy_id="v", split="train", temperature=.8,
                 old_logp=[[0]], actions=[{}], layout_set=1, layout_id=0, random_seed=7, config_name="arx_x5",
                 instruction="press")
        group = [SimpleNamespace(episode=dict(d, success=bool(i), seed=i)) for i in range(2)]
        self.assertGreater(advantages(group, "v")[1].item(), 0.)
        for record in group:
            record.episode["layout_set"] = 0
        with self.assertRaisesRegex(ValueError, "X5 training"):
            advantages(group, "v")


if __name__ == "__main__":
    unittest.main()
