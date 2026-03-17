#!/bin/bash
# Experiment 1 & 3: Divergence comparison on multiple benchmarks
# Compares KL, chi2, hellinger with 5 beta values and 3 seeds on Qwen2.5-VL-2B
#
# Usage:
#   bash examples/divergence/run_exp.sh \
#       --dataset scienceqa \
#       --divergence chi2 \
#       --beta 0.04 \
#       --seed 0 \
#       --gpus 0,1,2,3
#
# Divergence types (kl_loss_type):
#   kl        → forward KL (k1 approximation)
#   low_var_kl → KL k3 (Schulman low-variance, default GRPO)
#   chi2      → chi-squared divergence
#   hellinger → squared Hellinger divergence

set -e

# ---- Parse args ----
DATASET="scienceqa"
DIVERGENCE="low_var_kl"
BETA="0.04"
SEED="0"
GPUS=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}
SMOKE=false
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)   DATASET="$2";    shift 2 ;;
        --divergence) DIVERGENCE="$2"; shift 2 ;;
        --beta)      BETA="$2";       shift 2 ;;
        --seed)      SEED="$2";       shift 2 ;;
        --gpus)      GPUS="$2";       shift 2 ;;
        --smoke)     SMOKE=true;      shift ;;
        *)           EXTRA_ARGS+=("$1"); shift ;;
    esac
done

export CUDA_VISIBLE_DEVICES=$GPUS
export TMPDIR=/suanfs/usrhome/jrguo/tmp
export TEMP=$TMPDIR
export TMP=$TMPDIR
export RAY_TMPDIR=$TMPDIR
mkdir -p $TMPDIR
# Disable torch.compile on MACA platform (MetaX C500)
export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1

# ---- Paths (all under /suanfs/usrhome/jrguo) ----
MODEL_PATH=/suanfs/usrhome/jrguo/models/Qwen2.5-VL-3B-Instruct
DATA_ROOT=/suanfs/usrhome/jrguo/datasets/verl_processed
CKPT_ROOT=/suanfs/usrhome/jrguo/checkpoints/divergence_exp
mkdir -p $CKPT_ROOT

TRAIN_DATA=$DATA_ROOT/${DATASET}_train.parquet
VAL_DATA=$DATA_ROOT/${DATASET}_val.parquet

if [ ! -f "$TRAIN_DATA" ]; then
    echo "ERROR: train data not found: $TRAIN_DATA"
    exit 1
fi

# ---- Experiment name ----
EXP_NAME="${DATASET}_${DIVERGENCE}_beta${BETA}_seed${SEED}"

if [ "$SMOKE" = true ]; then
    TOTAL_EPOCHS=1
    TRAIN_BATCH=32
    PPO_MINI_BATCH=32
    N_SAMPLES=4
    SAVE_FREQ=999
    TEST_FREQ=5
    EXP_NAME="${EXP_NAME}_smoke"
    echo "=== SMOKE TEST: $EXP_NAME ==="
else
    TOTAL_EPOCHS=5
    TRAIN_BATCH=32
    PPO_MINI_BATCH=32
    N_SAMPLES=8
    SAVE_FREQ=194
    TEST_FREQ=10
fi

echo "=== Running: $EXP_NAME ==="
echo "    dataset=$DATASET  divergence=$DIVERGENCE  beta=$BETA  seed=$SEED"
echo "    GPUs=$GPUS"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=2048 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$BETA \
    actor_rollout_ref.actor.kl_loss_type=$DIVERGENCE \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=$N_SAMPLES \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    \
    algorithm.use_kl_in_reward=False \
    \
    reward_model.reward_manager=naive \
    \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='divergence_exp' \
    trainer.experiment_name=$EXP_NAME \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir=$CKPT_ROOT/$EXP_NAME \
    +trainer.seed=$SEED \
    "${EXTRA_ARGS[@]}"
