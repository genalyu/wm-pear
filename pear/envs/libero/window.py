"""LIBERO rolling execution, separate from the upstream single-action evaluator."""

from dataclasses import dataclass

import numpy as np

from .controller import MotionController


@dataclass
class Execution:
    observation: dict
    native: list
    rewards: list
    samples: list
    outcome: str


def execute_window(scene, observation, answer, clock, start, budget, capture):
    """Run only the committed prefix. capture(tick, scene, obs) returns actual sensor frames."""
    if budget <= 0:
        raise ValueError("Episode budget exhausted")
    actions = clock.parse(answer, MotionController.SCHEMA)
    native, rewards, samples = [], [], []
    for action in actions[: clock.execute]:
        control = MotionController(scene, observation, action)
        for _ in range(clock.ticks_per_segment):
            command = np.concatenate([control._arm_offsets(), [control._grip_direction()]])
            observation, reward, done, _ = scene.step(command)
            control.observation = observation
            if not done:
                control._step_outcome()  # refresh the measured pose and velocity before the next tick
            native.append(command.tolist())
            rewards.append(float(reward))
            tick = start + len(native)
            if len(native) % clock.sensor_period == 0:
                samples.append(capture(tick, scene, observation))
            if done or len(native) == budget:
                return Execution(observation, native, rewards, samples, "done" if done else "budget")
    return Execution(observation, native, rewards, samples, "replan")


def system_prompt(clock, environment, instruction):
    """Change only the action format and execution timing of the PEAR template."""
    from pathlib import Path

    from pear.agent_loop.protocol import JsonBlockProtocol

    template = Path(__file__).parents[1].joinpath("system_prompt.md").read_text()
    prefix, rest = template.split("## EXECUTION", 1)
    tail = rest[rest.index("{environment}") :]
    rules = (
        "## EXECUTION\n\n"
        f"Predict {clock.segments} consecutive relative actions. Each starts from its measured pose and lasts "
        f"{clock.ticks_per_segment} control ticks at 20 Hz. Only the first {clock.execute} actions execute "
        "before the next observation. Recompute the remaining motion then.\n\n"
        "## RESPONSE FORMAT\n\n"
        'End with exactly one fenced json block containing {"actions": [...]} with '
        f"{clock.segments} complete action objects in execution order.\n\n"
    )
    return JsonBlockProtocol.system_prompt(prefix + rules + tail, environment, instruction)


def rollout(env, clock, decide):
    """Run a complete trial. decide(messages, instruction, clips) returns the decoded reply."""
    import re

    from PIL import Image

    from pear.agent_loop.protocol import JsonBlockProtocol

    def capture(tick, scene, observation):
        views = [observation[env.OBSERVATION_KEY_BY_CAMERA[name]][::-1, ::-1] for name in env.CAMERAS]
        return {"tick": tick, "rgb": np.stack(views)}

    limit = env.MAX_STEP_N_BY_SUITE[env.suite]
    instruction = re.sub(
        r"\b(left|right)\b",
        lambda m: env.MIRRORED_SIDE_BY_SIDE[m.group(1)],
        str(env._benchmark().get_task(env.task_id).language),
    )
    messages = [{"role": "system", "content": system_prompt(clock, env.ENVIRONMENT_PROMPT, instruction)}]
    steps = 0
    try:
        observation = env._open_scene()
        clips = [[capture(0, env.scene, observation)]]
        while steps < limit:
            state = MotionController.state(env.scene, observation)
            text = JsonBlockProtocol.turn_text(
                state,
                f"The last interval executed {clock.execute if steps else 0} segments. "
                f"Return {clock.segments} actions in one json block.",
            )
            content = [{"type": "text", "text": text}]
            for name, view in zip(env.CAMERAS, clips[-1][-1]["rgb"], strict=True):
                content.extend(
                    [{"type": "text", "text": f"[{name}]"}, {"type": "image", "image": Image.fromarray(view)}]
                )
            messages.append({"role": "user", "content": content})
            answer = decide(messages, instruction, clips)
            result = execute_window(env.scene, observation, answer, clock, steps, limit - steps, capture)
            steps += len(result.native)
            if result.outcome != "replan":
                return {"success": sum(result.rewards) > 0, "steps": steps, "outcome": result.outcome}
            reasoning, marker, action = answer.rpartition("</think>")
            messages.append(
                {
                    "role": "assistant",
                    "reasoning_content": reasoning.strip() if marker else "",
                    "content": action.partition("<|im_end|>")[0].strip(),
                }
            )
            observation = result.observation
            clips.append(result.samples)
    finally:
        env._close_scene()
