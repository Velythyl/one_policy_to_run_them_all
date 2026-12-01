#!/bin/bash
# ModuMorph port throughput / smoke: full jitted PPO iteration, 6 timed iterations per spec.
#   sbatch --job-name=urma-mm-bench mm_bench.sbatch "<robots>:<nr_envs>:<model>:<arm>[:extra args]" ...
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --constraint=lovelace
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/network/scratch/c/charlie.gauthier/urma_context/jobs/%x-%j.out
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl URMA_WANDB=0
export PYTHONPATH=/network/scratch/c/charlie.gauthier/urma_context/urma-modumorph-wt
export WARP_CACHE_PATH=/network/scratch/c/charlie.gauthier/urma_context/mjx/warp_cache JAX_COMPILATION_CACHE_DIR=/network/scratch/c/charlie.gauthier/urma_context/mjx/jax_cache
export XDG_CACHE_HOME=/network/scratch/c/charlie.gauthier/urma_context/mjx/xdg_cache
F=/network/scratch/c/charlie.gauthier/urma_context/mjx/frozen/55e6b80_c6
export URMA_MJX_CFG=$F/configs URMA_MJX_CFG_EXTRA=$F/gen/configs
nvidia-smi -L
for spec in "$@"; do
  IFS=':' read -r ROBOTS NENVS MODEL ARM EXTRA <<< "$spec"
  TAG=$(echo "${MODEL}_${ARM}_${NENVS}_$(echo $ROBOTS | head -c 40)" | tr ',@/' '+__')
  OUT=/network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/bench/${SLURM_JOB_ID}/$TAG
  echo "### $spec"
  mkdir -p $(dirname $OUT); nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 > $OUT.gpu.csv &
  SMI=$!
  timeout ${BENCH_TIMEOUT:-3000} /network/scratch/c/charlie.gauthier/urma_context/venv_mjx/bin/python \
    /network/scratch/c/charlie.gauthier/urma_context/urma-modumorph-wt/one_policy_to_run_them_all/mjx/train_mjx.py \
    --robots $ROBOTS --nr_envs $NENVS --nr_steps 16 --model $MODEL --context_arm $ARM --latent_dir $F/latents \
    --bench_iters ${BENCH_ITERS:-6} --out $OUT $EXTRA 2>&1 | grep -v -E "solver iterations limit|To disable the print" \
    | grep -E '^\{"robots|"model"|compile|"iter"|sps|Error|error:|Traceback|File "|DONE|RESOURCE|Out of memory' | cut -c1-700
  kill $SMI 2>/dev/null
  echo "peak_vram_MiB $(sort -n -t, -k1 $OUT.gpu.csv | tail -1 | cut -d, -f1)"
done
