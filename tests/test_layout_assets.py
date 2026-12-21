import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from pear.envs.robodojo.layout_assets import dependencies, listing, stage


class SceneAssets(unittest.TestCase):
    def test_external_actor(self):
        for actor_task in ("imitate_sorting_sequence", "make_kong", "play_tic_tac_toe"):
            tasks = {f"task_{i}": 4 for i in range(53)}
            tasks[actor_task] = 4
            with patch.object(Path, "read_text", return_value='{"Room":{"default":"Simple_Room"}}'):
                for ids in ((0, 1), (2, 3)):
                    self.assertEqual(dependencies(Path("Assets"), tasks, ids),
                                     ["Robots/franka", "Room/Simple_Room", "Traj/RoboDojo/" + actor_task])

    def test_layout(self):
        tasks = {f"task_{i}": 4 for i in range(54)}
        data = {"Room": {"default": "Simple_Room_azure"}, "Table": {"default": "material_0016"},
                "Ground": {"materials": {"default": "material_0057"}}}
        with patch.object(Path, "read_text", return_value=json.dumps(data)) as read:
            self.assertEqual(dependencies(Path("Assets"), tasks, (0, 1)),
                             ["Material/material_0016", "Material/material_0057", "Room/Simple_Room_azure"])
            self.assertEqual(read.call_count, 108)
        data["Room"]["default"] = "../invalid"
        with patch.object(Path, "read_text", return_value=json.dumps(data)), self.assertRaises(ValueError):
            dependencies(Path("Assets"), tasks, (2, 3))

    def test_external_actor_paths(self):
        actors = {"imitate_sorting_sequence", "make_kong", "play_tic_tac_toe"}
        tasks = dict.fromkeys(actors | {f"task_{i}" for i in range(51)}, 4)
        layout = json.dumps({"Room": {"default": "Simple_Room_blue"}})
        with patch.object(Path, "read_text", return_value=layout):
            folders = dependencies(Path("Assets"), tasks, (0, 1))
        self.assertEqual(set(folders), {"Room/Simple_Room_blue", "Robots/franka"} | {"Traj/RoboDojo/" + s for s in actors})

    def test_reject_missing_or_wrong_tree(self):
        data = {"Data": {"Files": []}, "TotalCount": 0}
        with patch("pear.envs.robodojo.layout_assets.retry", return_value=data), self.assertRaises(ValueError):
            listing("Room/Simple_Room_pink")
        data["Data"]["Files"].append({"Type": "blob", "Path": "Assets/Room/Simple_Room_pink/../other", "Sha256": "a"*64})
        with patch("pear.envs.robodojo.layout_assets.retry", return_value=data), self.assertRaises(ValueError):
            listing("Room/Simple_Room_pink")

    def test_bad_download(self):
        files = {"Assets/Room/Simple_Room_pink/texture.png": (3, "0"*64)}
        with patch("pear.envs.robodojo.layout_assets.retry", side_effect=lambda fn, url: fn(io.BytesIO(b"ABC"))), \
                patch.object(Path, "mkdir"), patch.object(Path, "is_file", return_value=False), \
                patch.object(Path, "open", return_value=io.BytesIO()), patch.object(Path, "replace") as move:
            with self.assertRaisesRegex(ValueError, "Checksum"):
                stage(Path("Assets"), files)
            move.assert_not_called()
