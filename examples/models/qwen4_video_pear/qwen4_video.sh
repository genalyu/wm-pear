#!/usr/bin/env bash
# Source from the original PEAR LIBERO stage-1 launcher.
source "$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh"

: "${PEAR_VIDEO_BUNDLE:?path to the N0 video bundle}"
: "${PEAR_QWEN4_PROCESSOR:?path to the official, verified Qwen4 snapshot}"
: "${PEAR_TR_ROOT:?path to the TR checkout providing trstack}"

# A physical node may provide multiple TP4 rollout replicas.
GPUS_PER_NODE=${PEAR_GPUS_PER_NODE:-4}
TP=4

MODEL_ARGS=(
  +qwen3_5=config
  "actor_rollout_ref.model.path=$MODEL"
  actor_rollout_ref.model.trust_remote_code=true
  '+actor_rollout_ref.model.override_config.attn_implementation={text_config: eager, vision_config: sdpa}'
  +data.apply_chat_template_kwargs.enable_thinking=true
)

MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.hybrid_engine=true
  trainer.v1.trainer_mode=colocate_async
  trainer.v1.colocate_async.num_warmup_batches=0
  "actor_rollout_ref.rollout.tensor_model_parallel_size=$TP"
  actor_rollout_ref.rollout.enable_sleep_mode=true
  actor_rollout_ref.rollout.free_cache_engine=true
  +actor_rollout_ref.rollout.retain_weights_in_sleep=true
  actor_rollout_ref.rollout.enforce_eager=true
  '+actor_rollout_ref.rollout.custom.lmcache={enable: false}'
  actor_rollout_ref.rollout.kernels=pear.models.qwen4.rollout.Qwen4VideoRolloutKernels
  actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85
)
if (( SPECULATIVE_TOKENS > 0 )); then
  MODEL_ROLLOUT_ARGS+=(
    actor_rollout_ref.model.mtp.enable_rollout=true
    actor_rollout_ref.model.mtp.method=mtp
    "actor_rollout_ref.model.mtp.num_speculative_tokens=$SPECULATIVE_TOKENS"
  )
fi

MODEL_TRAINING_ARGS=(
  actor_rollout_ref.model.enable_activation_offload=true
  actor_rollout_ref.model.gradient_checkpointing_retain_attention=false
  actor_rollout_ref.actor.veomni.kernels=pear.models.qwen4.training.Qwen4VideoTrainingKernels
  actor_rollout_ref.actor.veomni.fp32_residual=false
  actor_rollout_ref.actor.veomni.ulysses_parallel_size=1
  "actor_rollout_ref.actor.veomni.fsdp_size=$((TRAINER_NNODES * GPUS_PER_NODE))"
  actor_rollout_ref.actor.veomni.param_offload=true
  actor_rollout_ref.actor.veomni.broadcast_model_weights_from_rank0=true
  actor_rollout_ref.actor.veomni.optimizer_offload=true
  actor_rollout_ref.actor.veomni.optimizer_offload_step=true
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN"
  '+transfer_queue.backend.SimpleStorage.required_node_resource=trainer'
  "++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_ADAM_STATE_DIR=$WORK_DIR/adam-state"
  "++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_VIDEO_BUNDLE=$PEAR_VIDEO_BUNDLE"
  "++ray_kwargs.ray_init.runtime_env.env_vars.PEAR_QWEN4_PROCESSOR=$PEAR_QWEN4_PROCESSOR"
)

# Keep the official stage's dataset, GRPO, filter, score centering, optimizer,
# batch size, rollout count, and context budget in the stage entry point.
export PYTHONPATH="$PEAR_TR_ROOT${PYTHONPATH:+:$PYTHONPATH}"
