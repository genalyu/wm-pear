"""Shared action codec and observation boundary for live, SFT and GRPO calls."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from pear.agent_loop.protocol import JsonBlockProtocol
from .streaming import Cadence, Event


@lru_cache(maxsize=2)
def family(name):
    if name == "libero":
        from pear.envs.libero.controller import MotionController
        cameras = ("agentview", "wrist")
    elif name == "robodojo":
        from pear.envs.robodojo.controller import MotionController
        cameras = ("head", "left_wrist", "right_wrist")
    else:
        raise ValueError(name)
    root = Path(__file__).resolve().parents[2] / "envs"
    template = (root / "system_prompt.md").read_text().split("## EXECUTION")[0]
    template = template.replace("the next action.", "the next sequence of actions.")
    template += (
        "## EXECUTION\n\nEach change is relative to the start of its own segment. "
        "Execute four successive actions, four control steps each. New visual information "
        "arrives between actions.\n\n## RESPONSE FORMAT\n\n"
        'Return one fenced json block with {"actions": [<action>, <action>, <action>, <action>]}.'
        "\n\n{environment}## TASK\n\n{instruction}"
    )
    facts = (root / name / "environment_prompt.md").read_text().strip()
    return MotionController, cameras, template, facts


@dataclass
class Decision:
    position: int
    choices: tuple
    selected: int


class ActionCodec:
    """Every varying symbol is a native Qwen token. Replay the identical grammar for likelihoods."""

    def __init__(self, tokenizer, controller):
        self.tok = tokenizer
        self.schema = controller.SCHEMA
        self.precision = controller.DECIMAL_N_BY_QUANTITY
        self.alphabet = {}
        self.joint_sign = False
        self.lead = None
        for c in "-0123456789.":
            ids = self.encode(c)
            if len(ids) != 1 or tokenizer.decode(ids) != c:
                raise ValueError("Expected a digit tokenizer")
            self.alphabet[c] = ids[0]

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def begin_segment(self, first):
        # The array and first opening brace can be one token. The closing braces
        # before a comma likewise stay together at the next observation boundary.
        self.joint_sign = True
        self.lead = " [" if first else " "

    def run(self, action=None, *, sample=None, finish=None):
        """Return action ids and numeric decisions. sample(new_ids, alternatives) returns an index."""
        if (sample is None) == (action is None):
            raise ValueError("Supply either a teacher or a sampler")
        if action is not None:
            JsonBlockProtocol.check_action(action, self.schema)
        ids, decisions = [], []
        self.field_sizes = {}
        sent = 0

        def choose(symbols):
            nonlocal sent
            options = tuple(self.alphabet[s] for s in symbols)
            if sample is None:
                index = symbols.index(teacher.pop(0))
            else:
                index = int(sample(ids[sent:], options))
                sent = len(ids)
                if not 0 <= index < len(options):
                    raise ValueError("Invalid sampled index")
            decisions.append(Decision(len(ids), options, index))
            ids.append(options[index])
            return symbols[index]

        digits = "0123456789"
        for i, (part, quantities) in enumerate(self.schema.items()):
            for j, key in enumerate(quantities):
                prefix = ", " if j else ("{" if not i else "}, ") + json.dumps(part) + ": {"
                if not i and not j and self.lead is not None:
                    prefix = self.lead + prefix
                ids.extend(self.encode(prefix + json.dumps(key) + (":" if self.joint_sign else ": ")))
                decimals = self.precision[key]
                teacher = []
                if action is not None:
                    v = float(action[part][key])
                    number = f"{v:.{decimals}f}"
                    if abs(v) >= 100 or float(number) != v:
                        raise ValueError(f"Value outside PEAR precision or range: {part}.{key}={v}")
                    teacher = list(number)
                start = len(decisions)
                if self.joint_sign:
                    for marker in (" ", " -"):
                        token = self.encode(marker)
                        if len(token) != 1 or self.tok.decode(token) != marker:
                            raise ValueError("Expected separate whitespace and signed whitespace tokens")
                        self.alphabet[marker] = token[0]
                    if action is not None:
                        teacher.insert(0, " -" if teacher[0] == "-" else " ")
                        if teacher[0] == " -":
                            teacher.pop(1)
                    choose((" ", " -"))
                    first = choose(digits)
                else:
                    first = choose("-" + digits)
                    if first == "-":
                        first = choose(digits)
                if first == "0" or choose("." + digits) != ".":
                    ids.append(self.alphabet["."])
                    if action is not None and teacher.pop(0) != ".":
                        raise ValueError("Invalid decimal")
                for _ in range(decimals):
                    choose(digits)
                self.field_sizes[part, key] = len(decisions) - start
                if teacher:
                    raise ValueError("Extra teacher symbols")
        if self.lead is None:
            ids.extend(self.encode("}}"))
        if finish is not None:
            finish(ids[sent:])
        text = self.tok.decode(ids)
        if self.lead is not None:
            if not text.startswith(self.lead) or self.encode(text) != ids:
                raise ValueError("Segment disagrees with native Qwen tokenization")
            text = text[len(self.lead):] + "}}"
        parsed = json.loads(text)
        JsonBlockProtocol.check_action(parsed, self.schema)
        if action is not None and parsed != action:
            raise ValueError("Action failed its round trip")
        return parsed, ids, decisions


def verify_chunk(codec, actions):
    """Assert one-shot tokenization, replay and incremental sampling agree on a four-action JSON."""
    if len(actions) != 4:
        raise ValueError("Expected four segments")
    ids = codec.encode('{"actions":')
    for i, action in enumerate(actions):
        codec.begin_segment(i == 0)
        if i:
            ids.extend(codec.encode("}},"))
        _, target, decisions = codec.run(action)
        remaining = iter(decisions)

        def sample(block, choices):
            d = next(remaining)
            if choices != d.choices:
                raise ValueError("Different replay grammar")
            return d.selected

        sampled, tokens, choices = codec.run(sample=sample, finish=lambda _: None)
        if sampled != action or tokens != target or choices != decisions:
            raise ValueError("Online and teacher token sequences differ")
        ids.extend(tokens)
    ids.extend(codec.encode("}}]}"))
    text = codec.tok.decode(ids)
    if json.loads(text) != {"actions": actions} or codec.encode(text) != ids:
        raise ValueError("Native JSON differs across streaming boundaries")


class Transcript:
    """Construct only the new tokens at a boundary. No previous images or actions are formatted again."""

    def __init__(self, processor, name, instruction, *, native=False):
        self.native = native
        self.processor = processor
        self.clock = Cadence()
        controller, self.cameras, template, facts = family(name)
        self.system = JsonBlockProtocol.system_prompt(template, facts, instruction)
        self.codec = ActionCodec(processor.tokenizer, controller)

    def prefix(self, tick, frames, state=None):
        views = len(self.cameras)
        if [x["tick"] for x in frames] != self.clock.observed(tick):
            raise ValueError("Incorrect sensor frame times")
        if any(f["rgb"].shape[1] != views for f in frames):
            raise ValueError("Incorrect sensor count")
        if self.native:
            self.codec.begin_segment(self.clock.qwen(tick))
        if not self.clock.qwen(tick):
            if state is not None:
                raise ValueError("Intermediate segments receive only new N0 video")
            data = {"input_ids": torch.tensor([self.codec.encode("}}," if self.native else ", ")])}
            views = 0
        else:
            JsonBlockProtocol.check_action(state, self.codec.schema)
            text = JsonBlockProtocol.turn_text(state, "The current camera frames follow. Give the next four actions.")
            content = [{"type": "text", "text": text}]
            for cam in self.cameras:
                content.extend([{"type": "text", "text": f"[{cam}]"}, {"type": "image"}])
            messages = [{"role": "system", "content": self.system}, {"role": "user", "content": content}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if tick:
                prompt = ("}}" if self.native else "") + "]}\n```<|im_end|>\n" + prompt[prompt.index("<|im_start|>user\n"):]
            if prompt.rstrip().endswith("<think>"):
                prompt += "\n</think>\n\n"
            prompt += '```json\n{"actions":' + ("" if self.native else " [")
            images = [x.cpu().numpy() for x in frames[-1]["rgb"][0]]
            data = dict(self.processor(text=[prompt], images=images, return_tensors="pt", padding=False))
        data.pop("attention_mask", None)  # a single sequence with no padding
        length = data["input_ids"].size(1)
        event = Event(tick, length, length, frames, views)
        event.check(self.clock, tick)
        return data, event

    def teacher(self, tick, frames, state, action):
        data, event = self.prefix(tick, frames, state)
        _, ids, choices = self.codec.run(action)
        for key in ("input_ids", "token_type_ids", "mm_token_type_ids"):
            if key in data:
                tail = data[key].new_tensor([ids]) if key == "input_ids" else data[key].new_zeros(1, len(ids))
                data[key] = torch.cat((data[key], tail), dim=1)
        event.length += len(ids)
        return data, event, choices


def score(logits, decisions, temperature=1.):
    """Log probability at each stochastic digit, in the same order as online sampling."""
    if temperature <= 0 or logits.shape[:2] != (1, len(decisions)):
        raise ValueError("Expected logits at each decision")
    width = max(len(d.choices) for d in decisions)
    index = torch.tensor([list(d.choices) + [-1] * (width - len(d.choices)) for d in decisions],
                         device=logits.device)
    chosen = torch.tensor([d.selected for d in decisions], device=logits.device)
    candidates = logits[0].gather(1, index.clamp_min(0)).float().masked_fill(index < 0, -torch.inf)
    return (candidates / temperature).log_softmax(-1).gather(1, chosen[:, None]).flatten()
