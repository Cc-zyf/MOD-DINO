#!/bin/bash
# 新增四组消融 · 自动接力链
# 对给定沙盒，依次跑 BUSI -> DDTI -> UDIAT -> TN3K（可用参数改顺序）
#
# 用法: chain_abl_full.sh <SANDBOX> [DS1 DS2 ...]
#
# 行为:
#   1) 若该 (沙盒,数据集) 正在运行 -> 先等它结束（每 60s 轮询）
#   2) 若 5 折产物已齐全（ckpt/foldK_best.pth + metrics/foldK_summary.json）-> 跳过
#   3) 否则以 SKIP_DONE=1 启动 runner（已完成的折自动跳过，只补未完成的）
#   4) 启动前若 GPU 空闲显存 < 3GB，最多等 60 分钟（超时后记警告并继续）
#
# 日志: 五折/logs_chain_full_<SANDBOX>.log
set -uo pipefail
WF=/home/zyf/Desktop/compara_model/segdino/五折
RUNNER="$WF/_driver/run_abl_internal.sh"
SB="${1:?用法: chain_abl_full.sh <SANDBOX> [DS...]}"
shift
if [ $# -gt 0 ]; then DS_LIST=("$@"); else DS_LIST=(BUSI DDTI UDIAT TN3K); fi

LOG="$WF/logs_chain_full_${SB}.log"
log() { echo "[$(date '+%F %T')] [chain/$SB] $*" >> "$LOG"; }

folds_done() {  # 输出已完成折数（0..5）
  local sb="$1" ds="$2" d="$WF/模块内部消融/$sb/result/$ds" n=0
  for k in 0 1 2 3 4; do
    if [ -f "$d/ckpt/fold${k}_${ds}_best.pth" ] && [ -f "$d/metrics/fold${k}_${ds}_summary.json" ]; then
      n=$((n + 1))
    fi
  done
  echo "$n"
}

wait_gpu_free() {  # $1=需要的空闲显存 MB（默认 12000）；最多等 18 小时
  local need="${1:-12000}" free i
  for i in $(seq 1 1080); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "${free:-}" ] && [ "$free" -ge "$need" ]; then return 0; fi
    if [ $((i % 30)) -eq 1 ]; then log "[wait] 等待 GPU 空闲释放（free=${free:-?}MB < ${need}MB）"; fi
    sleep 60
  done
  return 1
}

log "########## 接力启动: $SB  顺序=${DS_LIST[*]} ##########"
for DS in "${DS_LIST[@]}"; do
  # 1) 等待正在运行的同一 (沙盒,数据集)
  while pgrep -f "run_abl_internal.sh $SB $DS" >/dev/null 2>&1; do sleep 60; done
  # 2) 已完成则跳过
  n=$(folds_done "$SB" "$DS")
  if [ "$n" -eq 5 ]; then
    log "[SKIP] $SB/$DS 已完成 5/5 折"
    continue
  fi
  # 3) 显存等待：新 4 组为 EM=on（4 通道约 9.6GB），故要求空闲 >= 12GB
  if ! wait_gpu_free 12000; then
    log "[ERROR] $SB/$DS 等待 GPU 空闲超时（18h），跳过该数据集，需人工处理"
    continue
  fi
  # 4) 启动
  log ">>> 启动 $SB / $DS（当前完成 $n/5 折）"
  SKIP_DONE=1 TN3K_FOLD=1 bash "$RUNNER" "$SB" "$DS"
  rc=$?
  n=$(folds_done "$SB" "$DS")
  log "<<< 结束 $SB / $DS (exit=$rc, 完成 $n/5 折)"
  if [ "$n" -lt 5 ]; then log "[WARN] $SB/$DS 未跑满 5 折，请检查"; fi
done
log "########## 接力结束: $SB ##########"
