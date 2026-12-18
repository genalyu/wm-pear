"""RoboDojo simulator process for the official evaluation environment in RLinf's X5 runtime."""

import argparse
import json
import os
import sys
import types
from pathlib import Path


def launch():
    from robodojo_runtime import assets_root, source_root

    os.environ["ROBODOJO_ROOT"] = str(source_root())
    os.environ["ROBODOJO_SOURCE_ROOT"] = str(source_root())
    os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets_root())
    sys.path.insert(0, str(source_root()))
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])
    args.headless = args.enable_cameras = True
    args.device = "cuda:0"
    args.kit_args = "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
    return AppLauncher(args).app


def backend(app, case):
    # The standalone runtime may omit the websocket package. PEAR runs its controller in-process.
    try:
        from src.eval_client import eval_env
    except ModuleNotFoundError as exc:
        if not exc.name.startswith("client_server"):
            raise
        for package in ("client_server", "client_server.ws", "client_server.ws.model_client"):
            sys.modules.setdefault(package, types.ModuleType(package))
        sys.modules["client_server.ws.model_client"].WsModelClient = None
        from src.eval_client import eval_env

    from pear.envs.robodojo.env import RoboDojoEnv

    class X5(RoboDojoEnv):
        def _observe(self):
            # This runtime renders synchronously inside eval_env.get_obs_batch.
            return self.env.get_obs()

    args = [case[k] for k in ("task", "config_name", "layout_set", "layout_id", "random_seed")]
    sim = X5(*args)
    sim.app = app
    return sim


def run(sim, receive, send, *, pure=False):
    from PIL import Image
    from pear.agent_loop.protocol import JsonBlockProtocol

    tick = 0
    frames, steps = [], []

    def capture(obs):
        paths = []
        for key, name in sim.CAMERA_NAME_BY_KEY.items():
            path = f"{tick}-{name}.png"
            Image.fromarray(obs["vision"][key]["color"]).convert("RGB").save(path, compress_level=1)
            paths.append(path)
        return dict(t=tick, state=controller.state(), rgb=paths)

    try:
        result = sim.open()
        controller = sim.controller
        send(dict(frames=[capture(sim.observation)], steps=[], done=False, success=False,
                  instruction=result["instruction"], cameras=sim.CAMERAS))
        original = controller._step

        def step(waypoints):
            nonlocal tick
            original(waypoints)
            tick += 1
            steps.append(dict(joints={k: v.tolist() for k, v in controller.joint_targets.items()},
                              openings=dict(controller.grip_commands)))
            if 0 in sim.env.unstable_envs:
                raise RuntimeError("Unstable scene")
            if not pure:
                obs = (sim.env.get_obs_batch(env_idx_list=[0], last_frame=True)[0]
                       if controller._ended() else sim._observe())
                frames.append(capture(obs))

        controller._step = step
        if not pure:
            controller.MAX_ACTION_STEP_N = 4
        while True:
            steps, frames = [], []
            action = receive()
            JsonBlockProtocol.check_action(action, sim.SCHEMA)
            controller.move(action)
            if pure:
                if not controller._ended():
                    frames.append(capture(sim._observe()))
            else:
                while not controller._ended() and len(steps) < 4:
                    controller._step({})
                if not 1 <= len(steps) <= 4 or len(frames) != len(steps):
                    raise ValueError("Invalid X5 segment")
            done = controller._ended()
            if 0 in sim.env.unstable_envs:
                raise RuntimeError("Unstable scene")
            send(dict(frames=frames, steps=steps, done=bool(done), success=bool(done and sim.env.success[0])))
            if done:
                break
    finally:
        sim.close()


def main():
    case = json.loads(sys.argv[1])
    if case.get("suite") != "robodojo":
        raise ValueError("Expected a RoboDojo case")
    layout = Path(os.environ["ROBODOJO_ASSETS_ROOT"]) / "Assets/Eval_Layout/RoboDojo/arx_x5"
    if not (layout / str(case["layout_set"]) / f'{case["task"]}_{case["layout_id"]}.json').is_file():
        raise FileNotFoundError("Missing X5 layout")
    import traceback

    def send(obs):
        payload = json.dumps(obs, allow_nan=False)
        if not obs["steps"] and not obs["done"]:
            Path("scene-ready").touch()
        print("OBS " + payload, flush=True)

    app = launch()
    try:
        run(backend(app, case), lambda: json.loads(input()), send, pure=case.get("pure", False))
    except Exception:
        # Isaac Kit can exit the interpreter in app.close(), masking reset errors.
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
