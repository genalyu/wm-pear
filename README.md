# WM-PEAR · Qwen3.8-27B + N0

This tree starts from PEAR `ed270e0`. The policy uses PEAR's original messages,
assistant action JSON, parser, environment, reward and three RL recipes.
The changes are the two N0 sensory experts, their model adapters and Stage 0.

```text
   Qwen tokens          Video tokens         Tactile tokens
        ↕                    ↕                     ↕
   ┌─────────────────────────────────────────────────────┐
   │  Shared attention over Qwen + video + tactile       │
   │  plus observed K/V history from this trajectory     │
   └─────────────────────────────────────────────────────┘
        ↓                    ↓                     ↓
   PEAR action          Future RGB           Future tactile
```

[Shared attention](pear/models/n0/native_model.py) concatenates all three sets
of Q, K and V along the sequence axis. Every query sees every current token
and the same past keys and values. The split happens after attention.
Each group retains its own token positions. The model never rewrites a prior
answer with a later observation. Targets and denoised predictions never enter
the policy. [The heads](pear/models/n0/joint.py) branch at the last shared
block, with a separate CUDA stream for the two WM outputs. Only PEAR actions
go to the simulator. The N0 bundle has both experts. RGB-only observations
leave the tactile group empty.

## Stage 0

Use the [PEAR environment](docs/getting_started/installation.md) with
`n0_twam` (MoT checkpoint loader, Wan VAE and FlowMatchScheduler), diffusers,
sentencepiece and accelerate installed. Make the N0 bundle with transformer,
vae, tokenizer and text_encoder accessible on every worker. Set `N0_BUNDLE`
if its location differs from the one stored in the checkpoint.

```bash
python -m pear.models.n0.sft --model "$BASE" --bundle "$N0_BUNDLE" \
  --data "$DEMOS" --output "$STAGE0" --lr "$LR" --flow-steps "$FLOW_STEPS"
```

Stage 0 uses one process and distributes the 27B model across visible GPUs.
On six or more GPUs, device 0 holds the sensory models and the other devices
split the language and vision backbone. As in PEAR, AdamW updates FP32 master
weights with FP32 moments streamed from pinned host memory. Allow at least
205 GiB of host memory for the moments alone for the 27B run, plus allocator
and data overhead. The model export is for inference and the next PEAR stage.
It does not include optimizer state.

Use a fresh output directory. Each JSONL line holds a complete PEAR
`messages` transcript ending in an assistant demonstration, the task
`instruction`, and `future`, one array of subsequent frames per observation
turn. Use image paths relative to the JSONL file. Each future frame maps
`rgb` and, when present, `tactile` to ordered lists of image paths. Supply
complete causal VAE groups. For tactile data pass `--tactile-sensors` with the
sensor names in order and put these views last in each observation.
Train on prefixes from the same demonstration, including prefixes with
previous observations and their actual actions. End each prefix with the
action to learn. Match the rollout camera order, orientation and resolution.
The processor renders the history and current observation with the rollout
generation prompt before encoding the final answer separately. Only the last
assistant completion contributes to action cross entropy. All observation
turns contribute to sensory flow matching. Future clips never enter the prompt.
The checkpoint contains the PEAR base and `model.n0.*` tensors.

## PEAR RL and verification status

Pass `MODEL="$STAGE0"` to the [original recipes](examples/models/qwen3_8_27b_pear/train/README.md).
No custom RL schedule or action head is used. The actor and rollout adapters
activate on a `pear_n0` checkpoint. Full multimodal prefill is supported by
the adapter. A partial vLLM prefix without matching N0 history raises an
error. Cached or chunked multi-turn rollout, the separate optimized deployment
kernels and a full distributed 27B training run are not validated.
The upstream documentation below describes PEAR itself.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pear_logo_dark.png">
    <img alt="PEAR" src="docs/assets/pear_logo_light.png" width="360">
  </picture>
</p>

<h3 align="center">
a Post-training Engine for Agentic Robotics
</h3>

<p align="center">
| <a href="https://mit-han-lab.github.io/pear-blog/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2611.18562"><b>Paper</b></a> | <a href="https://huggingface.co/collections/mit-han-lab/pear"><b>Model</b></a> | <a href="docs/README.md"><b>Documentation</b></a> |
</p>

---

## About

PEAR is a post-training engine for agentic robotics: it trains reasoning models to natively use robots, with
reinforcement learning in simulation.

PEAR is the training infrastructure behind
[Training Reasoning Models in Simulation to Natively Use Real Robots](https://mit-han-lab.github.io/pear-blog/), where
an open 27B reasoning model learns to use real robots entirely in simulation, with zero demonstrations.

PEAR trains with:

- Fully asynchronous RL on [verl](https://github.com/volcengine/verl)
- GRPO, dynamic sampling, and score centering
- FSDP and sequence parallelism for long-context training
- Memory-efficient training with gradient checkpointing and activation offloading
- Prefix caching across rounds, with [LMCache](https://github.com/LMCache/LMCache) offloading the KV cache to CPU
  memory
- Rollouts with MTP speculative decoding
- Optimized kernels for H100, H200 and GB300
- Simulators on the same Ray cluster: MuJoCo on CPUs, Isaac Sim on GPUs

PEAR evaluates with:

- Robotic benchmarks: LIBERO, LIBERO-Plus, LIBERO-Pro, RoboDojo and RoboLab-120
- General benchmarks: nine reasoning, coding and vision benchmarks through [EvalScope](https://github.com/modelscope/evalscope)

PEAR deploys with:

- A [model server](examples/models/qwen3_8_27b_pear/deploy/README.md): vLLM server on one GB300, RTX PRO 6000 or RTX 5090, with decode megakernels
- A [robot station](examples/models/qwen3_8_27b_pear/deploy/README.md#drive-a-robot): the agent loop that drives a YAM or an SO-101 robot

## News

- [2026/11] The model server now supports the [RTX PRO 6000](examples/models/qwen3_8_27b_pear/deploy/README.md#hardware), which holds the model's full 260k-token context on one GPU. With a megakernel, the NVFP4 model decodes at **264 tokens/s** with a bf16 KV cache and **276 tokens/s** with an FP8 KV cache.
- [2026/11] PEAR now trains with [MTP speculative decoding](examples/models/qwen3_8_27b_pear/train/README.md#variables) by default, which makes **end-to-end training ~40% faster**.
- [2026/11] We released a [DFlash2 checkpoint](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-DFlash2) for Qwen3.8-27B-PEAR. With it, the NVFP4 model decodes at **921 tokens/s** on one GB300 and **262 tokens/s** on one RTX 5090.
- [2026/11] The robot station can now serve the model through [Claude Code](examples/models/qwen3_8_27b_pear/deploy/README.md#serve-through-claude-code), which compacts a task's conversation whenever the context fills, supporting tasks of unlimited length!

## Getting Started

Install PEAR and everything a LIBERO run needs, on a GPU node:

```bash
git clone https://github.com/mit-han-lab/pear.git && cd pear
export WORK_DIR=<a directory every node sees>   # the model, the environments and the runs go here
bash scripts/install.sh libero_run              # installs the model, LIBERO and the training environment
```

Then start a Ray cluster and launch your first run:

- [Installation](docs/getting_started/installation.md)
- [Quick Start](docs/getting_started/quickstart.md)
- [Recipes](examples/README.md)

## Supported Models

| Model | Recipes |
| --- | --- |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | [train](examples/models/qwen3_8_27b_pear/train), [deploy](examples/models/qwen3_8_27b_pear/deploy) |

## Supported Environments

| Environment | Robot | Simulator | Used for |
| --- | --- | --- | --- |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | Franka | MuJoCo | training, evaluation |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | Franka | MuJoCo | evaluation |
| [LIBERO-Pro](https://github.com/Zxy-MLlab/LIBERO-PRO) | Franka | MuJoCo | evaluation |
| [RoboDojo](https://arxiv.org/abs/2607.04434) | dual-arm ARX | Isaac Sim | training, evaluation |
| [RoboLab-120](https://github.com/NVlabs/RoboLab) | Franka with a Robotiq gripper | Isaac Sim | evaluation |

## Supported Embodiments for Deployment

| Robot | Arms | Used for |
| --- | --- | --- |
| [YAM](https://github.com/i2rt-robotics/i2rt) | two, with grippers | deployment |
| [SO-101](https://github.com/TheRobotStudio/SO-ARM100) | one, with a gripper | deployment |

## Supported Hardware

| Platform | Hardware |
| --- | --- |
| NVIDIA Blackwell | GB300, RTX PRO 6000 and RTX 5090 (the model server) |
| NVIDIA Hopper | H100, H200 |

## Acknowledgment

PEAR is built upon [verl](https://github.com/volcengine/verl) and [LMCache](https://github.com/LMCache/LMCache), and
uses [vLLM](https://github.com/vllm-project/vllm), and [Ray](https://github.com/ray-project/ray).
