#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd -P)
: "${PEAR_RUNTIME_ROOT:?node-local runtime directory}"
: "${PEAR_PROJECT_ROOT:?persistent Qwen4 project directory}"
: "${PEAR_TR_ROOT:?TR checkout containing trstack}"
: "${PEAR_VIDEO_BUNDLE:?N0 video bundle}"
: "${PEAR_N0_SOURCE:?checkout containing n0_twam}"
test -d "$PEAR_N0_SOURCE/n0_twam"
: "${RAY_ADDRESS:?address of the dedicated PEAR Ray head}"
: "${RUN:?COS directory for this PEAR training run}"

export WORK_DIR="$PEAR_RUNTIME_ROOT/pear-rl"
export LOCAL_DIR="$PEAR_RUNTIME_ROOT/cluster"
export VERL_ENV="$WORK_DIR/envs/verl"
export PYTHONPYCACHEPREFIX="$PEAR_RUNTIME_ROOT/pycache"
# The native CUDA wheel stores runtime libraries under lib, while FlashInfer
# searches lib64 first when linking extensions.
cuda_lib="$VERL_ENV/lib/python3.12/site-packages/nvidia/cu13/lib"
test -r "$cuda_lib/libcudart.so"
test -r "$cuda_lib/libnvrtc.so"
export MODEL_FILE="$root/examples/models/qwen4_video_pear/qwen4_video.sh"
export PEAR_QWEN4_PROCESSOR="$PEAR_PROJECT_ROOT/models/Qwen4-35B-A3B"
export MODEL="${PEAR_QWEN4_POLICY:-$PEAR_PROJECT_ROOT/models/Qwen4-35B-A3B-PEAR-video}"
export GPU=h100
export TRAINER_NNODES="${TRAINER_NNODES:-4}" ROLLOUT_NNODES="${ROLLOUT_NNODES:-4}"
export PEAR_GPUS_PER_NODE="${PEAR_GPUS_PER_NODE:-4}"
export LOGGER='["console","file","tensorboard","wandb"]'
export PYTHONPATH="$PEAR_RUNTIME_ROOT/vllm-image-site:$root:$PEAR_RUNTIME_ROOT/verl:$PEAR_TR_ROOT:$PEAR_N0_SOURCE${PYTHONPATH:+:$PYTHONPATH}"

wandb_env=("++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_BASE_URL=https://api.wandb.ai")
if [[ -n "${PEAR_WANDB_PROXY:-}" ]]; then
  wandb_env+=("++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_WANDB_PROXY=$PEAR_WANDB_PROXY")
fi

checkpoint_root="$PEAR_RUNTIME_ROOT/ckpt/$(basename "$RUN")"
mkdir -p "$RUN/ckpt" "$checkpoint_root"
test -s "$PEAR_QWEN4_PROCESSOR/MODEL-READY.json"
if [[ ! -f "$MODEL/model.safetensors.index.json" ]]; then
  "$VERL_ENV/bin/python" "$root/scripts/qwen4/prepare_qwen4_video.py" \
    "$PEAR_QWEN4_PROCESSOR" "$PEAR_VIDEO_BUNDLE" "$MODEL"
fi

resume=()
if [[ -s "$RUN/ckpt/latest_checkpointed_iteration.txt" ]]; then
  step=$(cat "$RUN/ckpt/latest_checkpointed_iteration.txt")
  if [[ ! "$step" =~ ^[0-9]+$ ]]; then
    echo "Invalid COS checkpoint tracker" >&2
    exit 1
  fi
  path="$RUN/ckpt/global_step_$step"
  test -s "$path/checkpoint.ready.json"
  resume=(trainer.resume_mode=resume_path "trainer.resume_from_path=$path")
fi

exec bash "$root/examples/models/qwen3_8_27b_pear/train/run_stage1.sh" \
  "trainer.default_local_dir=$checkpoint_root" \
  "trainer.default_hdfs_dir=$RUN/ckpt" \
  "trainer.checkpoint_callback_class=pear.trainer.cos_commit.COSCheckpointCallback" \
  "actor_rollout_ref.actor.checkpoint.async_save=true" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_ROLLOUT_SLEEP_DIR=$PEAR_RUNTIME_ROOT/rollout-sleep" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.LIBRARY_PATH=$cuda_lib" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.MODELING_BACKEND=hf" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPYCACHEPREFIX=$PYTHONPYCACHEPREFIX" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_WANDB_KEY_FILE=$PEAR_RUNTIME_ROOT/wandb-key" \
  "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH='$root/pear/utils/sitecustomize:$PEAR_RUNTIME_ROOT/vllm-image-site:$root:$PEAR_RUNTIME_ROOT/verl:$PEAR_TR_ROOT:$PEAR_N0_SOURCE'" \
  "${wandb_env[@]}" "${resume[@]}" "$@"
