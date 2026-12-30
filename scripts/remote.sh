#!/usr/bin/env bash
# Minimal remote runner for NousGPT on `gpu-workstation`.
# Workflow: edit code locally -> run on RTX 5070 Ti -> stream logs / btop / nvidia-smi -> pull finished artifacts.
# Never runs continuous 2-way auto-sync on checkpoints or large data shards.
set -euo pipefail

HOST="${NOUSGPT_HOST:-gpu-workstation}"
REMOTE_DIR="${NOUSGPT_REMOTE_DIR:-~/NousGPT}"
LOG_FILE="logs/remote_run.log"
PID_FILE="logs/remote_run.pid"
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
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.ipynb_checkpoints/' \
    ./ "${HOST}:${REMOTE_DIR}/"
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
  run)
    run_cmd="${*:-}"
    [[ -n "$run_cmd" ]] || { echo "Usage: $0 run \"${PY} scripts/train.py ...\""; exit 1; }
    sync_code
    echo "[remote] Starting detached job on ${HOST} (survives disconnect) ..."
    ssh "$HOST" "cd ${REMOTE_DIR} && mkdir -p logs && \
      if [ -f ${PID_FILE} ] && kill -0 \$(cat ${PID_FILE}) 2>/dev/null; then \
        echo 'ERROR: job already running (PID '\$(cat ${PID_FILE})'). Use stop or logs.'; exit 1; \
      fi && \
      : > ${LOG_FILE} && \
      setsid nohup bash -lc $(printf '%q' "$run_cmd") >> ${LOG_FILE} 2>&1 < /dev/null & \
      echo \$! > ${PID_FILE} && \
      echo \"[remote] Started PID \$(cat ${PID_FILE}) -> ${LOG_FILE}\""
    echo "[remote] Streaming logs (Ctrl+C detaches safely without stopping training) ..."
    ssh "$HOST" "cd ${REMOTE_DIR} && tail -n 50 -f ${LOG_FILE}"
    ;;
  logs)
    ssh "$HOST" "cd ${REMOTE_DIR} && tail -n 80 -f ${LOG_FILE}"
    ;;
  status)
    ssh "$HOST" "cd ${REMOTE_DIR} && \
      if [ -f ${PID_FILE} ] && kill -0 \$(cat ${PID_FILE}) 2>/dev/null; then \
        echo 'RUNNING PID:' \$(cat ${PID_FILE}); ps -o pid,etime,pcpu,pmem,cmd -p \$(cat ${PID_FILE}); \
      else echo 'IDLE (no active job)'; fi && \
      (nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv 2>&1 || true)"
    ;;
  btop)
    ssh -t "$HOST" btop
    ;;
  gpu)
    ssh -t "$HOST" "watch -n 1 nvidia-smi"
    ;;
  pull)
    target="${1:-eval/reports/}"
    echo "[remote] Pulling ${HOST}:${REMOTE_DIR}/${target} -> ./${target} ..."
    mkdir -p "$(dirname "${target%/}")"
    rsync -az --info=progress2 --exclude '*.tmp' "${HOST}:${REMOTE_DIR}/${target}" "./$(dirname "${target%/}")/"
    ;;
  stop)
    ssh "$HOST" "cd ${REMOTE_DIR} && \
      if [ -f ${PID_FILE} ] && kill -0 \$(cat ${PID_FILE}) 2>/dev/null; then \
        PID=\$(cat ${PID_FILE}); kill -TERM -- -\$PID 2>/dev/null || kill -TERM \$PID; \
        echo \"Stopped job PID \$PID\"; rm -f ${PID_FILE}; \
      else echo 'No running job.'; fi"
    ;;
  *)
    cat <<EOF
Usage: ./scripts/remote.sh <command>

  sync              Sync code (laptop -> gpu-workstation, skips data/models/.venv)
  push-data <path>  Push a small dataset folder (e.g. data/sft_v2_hybrid)
  run "<cmd>"       Sync code, start detached job, and stream live logs (Ctrl+C safe)
  logs              Re-attach to live training output
  status            Check active PID + GPU utilization
  btop              Open remote btop right inside your local terminal
  gpu               Live watch -n 1 nvidia-smi
  pull <path>       Pull completed checkpoint or eval/reports/ (skips *.tmp)
  stop              Stop the active remote job cleanly
EOF
    ;;
esac
