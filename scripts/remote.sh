#!/usr/bin/env bash
# Slurm-aware remote runner for NousGPT on `gpu-workstation` (RTX 5070 Ti).
# Workflow: edit locally -> sync code -> prep data on CPU / submit GPU job via Slurm -> stream logs -> pull artifacts.
# Never runs continuous 2-way auto-sync on checkpoints or large data shards.
set -euo pipefail

HOST="${NOUSGPT_HOST:-gpu-workstation}"
REMOTE_DIR="${NOUSGPT_REMOTE_DIR:-~/NousGPT}"
JOB_FILE="logs/remote_job.id"
PREP_PID="logs/prep.pid"
PREP_LOG="logs/prep.log"
PY=".venv/bin/python"

cmd="${1:-help}"
shift || true

sync_code() {
  echo "[remote] Syncing code -> ${HOST}:${REMOTE_DIR} ..."
  rsync -az --delete \
    --exclude '.git/' \
    --exclude '.venv/' \
    --exclude 'data/' \
    --exclude 'models/' \
    --exclude 'logs/' \
    --exclude 'slurm-*.out' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.ipynb_checkpoints/' \
    ./ "${HOST}:${REMOTE_DIR}/"
}

submit_slurm() {
  local gres="gpu:1"
  local walltime="06:00:00"
  local jobname="nousgpt"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gres) gres="$2"; shift 2 ;;
      --time) walltime="$2"; shift 2 ;;
      --name) jobname="$2"; shift 2 ;;
      --) shift; break ;;
      *) break ;;
    esac
  done
  local run_cmd="${*:-}"
  [[ -n "$run_cmd" ]] || { echo "Usage: $0 submit [--gres gpu:1|shard:5] [--time 06:00:00] [--name nousgpt] \"${PY} scripts/train.py ...\""; exit 1; }

  sync_code
  echo "[remote] Submitting Slurm job (gres=${gres}, time=${walltime}, name=${jobname}) ..."
  local jobid
  jobid="$(ssh "$HOST" "cd ${REMOTE_DIR} && mkdir -p logs && \
    cat > logs/${jobname}.sbatch <<'SBATCH_EOF'
#!/bin/bash
#SBATCH --job-name=${jobname}
#SBATCH --gres=${gres}
#SBATCH --time=${walltime}
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.out

set -euo pipefail
cd ${REMOTE_DIR}
echo \"[slurm] Job \$SLURM_JOB_ID started on \$(hostname) at \$(date) | CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-unset}\"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || true
${run_cmd}
echo \"[slurm] Job \$SLURM_JOB_ID finished at \$(date)\"
SBATCH_EOF
    jid=\$(sbatch --parsable logs/${jobname}.sbatch) && echo \"\$jid\" > ${JOB_FILE} && echo \"\$jid\"")"
  echo "[remote] Submitted Slurm job ${jobid} -> logs/slurm-${jobid}.out"
  echo "[remote] Waiting for log file (Ctrl+C detaches safely without cancelling job) ..."
  ssh "$HOST" "cd ${REMOTE_DIR} && \
    while [ ! -f logs/slurm-${jobid}.out ]; do \
      state=\$(squeue -h -j ${jobid} -o '%T (%R)' 2>/dev/null || true); \
      if [ -z \"\$state\" ]; then echo '[remote] Job exited before writing log.'; exit 0; fi; \
      echo \"[remote] Waiting in queue: \$state\"; sleep 5; \
    done; \
    tail -n 50 -f logs/slurm-${jobid}.out"
}

case "$cmd" in
  sync)
    sync_code
    ;;
  push-data)
    # One-way upload for small curated datasets (e.g. data/sft_v2_hybrid)
    src="${1:?Usage: $0 push-data <local_path>}"
    dst="${src%/}"
    echo "[remote] Pushing data ${dst} -> ${HOST}:${REMOTE_DIR}/${dst} ..."
    ssh "$HOST" "mkdir -p ${REMOTE_DIR}/$(dirname "$dst")"
    rsync -az --info=progress2 "$dst" "${HOST}:${REMOTE_DIR}/$(dirname "$dst")/"
    ;;
  prep)
    # Run CPU-only data preparation detached (does not occupy a Slurm GPU slot)
    run_cmd="${*:-}"
    [[ -n "$run_cmd" ]] || { echo "Usage: $0 prep \"${PY} scripts/data/prepare_data.py ...\""; exit 1; }
    sync_code
    echo "[remote] Starting detached CPU prep job on ${HOST} ..."
    ssh "$HOST" "cd ${REMOTE_DIR} && mkdir -p logs; \
      if [ -f ${PREP_PID} ] && kill -0 \$(cat ${PREP_PID}) 2>/dev/null; then \
        echo 'ERROR: prep job already running (PID '\$(cat ${PREP_PID})'). Use logs prep or stop prep.'; exit 1; \
      fi; \
      : > ${PREP_LOG}; \
      setsid nohup env PYTHONUNBUFFERED=1 bash -lc $(printf '%q' "$run_cmd") >> ${PREP_LOG} 2>&1 < /dev/null & \
      echo \$! > ${PREP_PID}; \
      echo \"[remote] Started CPU prep PID \$(cat ${PREP_PID}) -> ${PREP_LOG}\""
    echo "[remote] Streaming ${PREP_LOG} (Ctrl+C detaches safely) ..."
    ssh "$HOST" "cd ${REMOTE_DIR} && tail -n 50 -f ${PREP_LOG}"
    ;;
  submit)
    submit_slurm "$@"
    ;;
  run)
    # Convenience alias for full-GPU Slurm submission
    submit_slurm --gres gpu:1 "$@"
    ;;
  logs)
    target="${1:-}"
    if [[ "$target" == "prep" ]]; then
      ssh "$HOST" "cd ${REMOTE_DIR} && tail -n 80 -f ${PREP_LOG}"
    else
      ssh "$HOST" "cd ${REMOTE_DIR} && \
        jid='${target}'; [ -n \"\$jid\" ] || jid=\$(cat ${JOB_FILE} 2>/dev/null || true); \
        [ -n \"\$jid\" ] || { echo 'No saved job ID.'; exit 1; }; \
        echo \"[remote] Tailing logs/slurm-\${jid}.out\"; \
        tail -n 80 -f logs/slurm-\${jid}.out"
    fi
    ;;
  status|board)
    ssh "$HOST" "cd ${REMOTE_DIR} && gpu-board && echo '---' && \
      if [ -f ${PREP_PID} ] && kill -0 \$(cat ${PREP_PID}) 2>/dev/null; then \
        echo 'CPU PREP RUNNING PID:' \$(cat ${PREP_PID}); tail -n 5 ${PREP_LOG}; \
      else echo 'CPU PREP: idle'; fi"
    ;;
  btop)
    ssh -t "$HOST" "jid=\$(cat ${REMOTE_DIR}/${JOB_FILE} 2>/dev/null || true); \
      if [ -n \"\$jid\" ] && squeue -h -j \"\$jid\" 2>/dev/null | grep -q .; then \
        exec srun --pty --overlap --jobid=\"\$jid\" btop; \
      else exec btop; fi"
    ;;
  gpu)
    ssh -t "$HOST" "jid=\$(cat ${REMOTE_DIR}/${JOB_FILE} 2>/dev/null || true); \
      if [ -n \"\$jid\" ] && squeue -h -j \"\$jid\" 2>/dev/null | grep -q .; then \
        exec srun --pty --overlap --jobid=\"\$jid\" watch -n 1 nvidia-smi; \
      else exec watch -n 2 gpu-board; fi"
    ;;
  pull)
    target="${1:-eval/reports/}"
    echo "[remote] Pulling ${HOST}:${REMOTE_DIR}/${target} -> ./${target} ..."
    mkdir -p "$(dirname "${target%/}")"
    rsync -az --info=progress2 --exclude '*.tmp' "${HOST}:${REMOTE_DIR}/${target}" "./$(dirname "${target%/}")/"
    ;;
  stop)
    target="${1:-}"
    if [[ "$target" == "prep" ]]; then
      ssh "$HOST" "cd ${REMOTE_DIR} && \
        if [ -f ${PREP_PID} ] && kill -0 \$(cat ${PREP_PID}) 2>/dev/null; then \
          PID=\$(cat ${PREP_PID}); kill -TERM -- -\$PID 2>/dev/null || kill -TERM \$PID; \
          echo \"Stopped CPU prep PID \$PID\"; rm -f ${PREP_PID}; \
        else echo 'No running CPU prep job.'; fi"
    else
      ssh "$HOST" "cd ${REMOTE_DIR} && \
        jid='${target}'; [ -n \"\$jid\" ] || jid=\$(cat ${JOB_FILE} 2>/dev/null || true); \
        [ -n \"\$jid\" ] || { echo 'No saved Slurm job ID.'; exit 1; }; \
        scancel \"\$jid\" && echo \"Cancelled Slurm job \$jid\""
    fi
    ;;
  *)
    cat <<EOF
Usage: ./scripts/remote.sh <command>

  sync                       Sync code (laptop -> gpu-workstation, skips data/models/.venv)
  push-data <path>           Push a small dataset folder (e.g. data/sft_v2_hybrid)
  prep "<cmd>"               Run CPU-only job detached (e.g. prepare_data.py) — keeps GPU free
  submit [opts] "<cmd>"      Submit Slurm GPU job (--gres gpu:1|shard:5, --time HH:MM:SS, --name N)
  run "<cmd>"                Shortcut for: submit --gres gpu:1 "<cmd>"
  logs [job_id|prep]         Stream live Slurm job output or CPU prep log
  status | board             Show Slurm gpu-board + CPU prep status
  btop                       Open remote btop in your local terminal
  gpu                        Watch live Slurm gpu-board every 2s
  pull <path>                Pull completed checkpoint or eval/reports/ (skips *.tmp)
  stop [job_id|prep]         scancel Slurm job (or stop CPU prep job)
EOF
    ;;
esac
