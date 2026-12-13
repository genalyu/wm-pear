"""Timed PEAR action chunks. All timestamps count native simulator ticks."""

from dataclasses import dataclass
import json

from pear.agent_loop.protocol import JsonBlockProtocol


@dataclass(frozen=True)
class Window:
    segments: int = 4
    ticks_per_segment: int = 4
    sensor_period: int = 2
    execute: int = 2

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in vars(self).values()) or self.execute > self.segments:
            raise ValueError("Invalid action window")
        if self.horizon % self.sensor_period or self.interval % self.sensor_period:
            raise ValueError("The sensor clock must reach both decision and forecast boundaries")
        if self.horizon // self.sensor_period != 8 or self.interval // self.sensor_period != 4:
            raise ValueError("N0 requires two forecast groups and one observed group per update")

    @property
    def horizon(self):
        return self.segments * self.ticks_per_segment

    @property
    def interval(self):
        return self.execute * self.ticks_per_segment

    def ticks(self, start, duration):
        return range(start + self.sensor_period, start + duration + 1, self.sensor_period)

    def parse(self, answer, schema):
        matches = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer.rpartition("</think>")[2])
        if not matches:
            raise ValueError("Missing PEAR action chunk")
        obj = json.loads(matches[-1])
        if not isinstance(obj, dict) or set(obj) != {"actions"} or not isinstance(obj["actions"], list):
            raise ValueError("Expected one actions array")
        if len(obj["actions"]) != self.segments:
            raise ValueError("Incomplete action horizon")
        for action in obj["actions"]:
            JsonBlockProtocol.check_action(action, schema)
        return obj["actions"]

    def validate(self, row, schema):
        turns = row["decision_ticks"]
        if not turns or type(turns[0]) is not int or turns[0] < 0:
            raise ValueError("Missing decision time")
        answers = [m for m in row["messages"] if m["role"] == "assistant"]
        for i, (t, seen, future, answer) in enumerate(zip(turns, row["observed"], row["future"], answers, strict=True)):
            if t != turns[0] + i * self.interval:
                raise ValueError("Unexpected Qwen cadence")
            expected = [t] if i == 0 else list(self.ticks(turns[i - 1], self.interval))
            if [x["tick"] for x in seen] != expected:
                raise ValueError("Observed history must end at the decision with no gaps")
            if [x["tick"] for x in future] != list(self.ticks(t, self.horizon)):
                raise ValueError("Forecast and action horizons differ")
            self.parse(answer["content"], schema)


def bind_observations(turns, clips, stride):
    """Attach only recorded observations. Future targets never enter shared attention."""
    result = []
    for (position, _), clip in zip(turns, clips, strict=True):
        initial = not result or position[0] != result[-1][0][0]
        if len(clip) != (1 if initial else stride):
            raise ValueError("Expected one seed then complete causal VAE groups")
        frame = dict(clip[-1])
        if not initial:
            frame["observed_since_decision"] = clip
        result.append((position, frame))
    return result
