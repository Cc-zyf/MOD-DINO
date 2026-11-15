#!/bin/bash
# 模块内部消融总队列：8 臂组 × 3 数据集 = 24 个通道任务，并发 6
# 任务排序：先 UDIAT（最小最快，早出结果）→ BUSI → DDTI；组内先 off 配置（轻）后 on 配置（重）
# 断点续跑：SKIP_DONE=1
set -uo pipefail
WF=/home/zyf/Desktop/compara_model/segdino/五折
RUNNER="$WF/_driver/run_abl_internal.sh"
LOG="$WF/logs/queue_abl_internal.log"
MAXJOBS=6
mkdir -p "$WF/logs"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

TASKS=(
  # ---- 第 1 波：UDIAT（每折仅 26 iter，最快）----
  "abl2_mrf_gn:base:UDIAT"
  "abl3_mrf_dil111:base:UDIAT"
  "abl6_mrf_layers:shallow:UDIAT"
  "abl6_mrf_layers:deep:UDIAT"
  "abl1_density_vs_info:base:UDIAT"
  "abl4_patch_kernel8:base:UDIAT"
  "abl5_tap_layers:shallow:UDIAT"
  "abl5_tap_layers:deep:UDIAT"
  # ---- 第 2 波：BUSI ----
  "abl2_mrf_gn:base:BUSI"
  "abl3_mrf_dil111:base:BUSI"
  "abl6_mrf_layers:shallow:BUSI"
  "abl6_mrf_layers:deep:BUSI"
  "abl1_density_vs_info:base:BUSI"
  "abl4_patch_kernel8:base:BUSI"
  "abl5_tap_layers:shallow:BUSI"
  "abl5_tap_layers:deep:BUSI"
  # ---- 第 3 波：DDTI ----
  "abl2_mrf_gn:base:DDTI"
  "abl3_mrf_dil111:base:DDTI"
  "abl6_mrf_layers:shallow:DDTI"
  "abl6_mrf_layers:deep:DDTI"
  "abl1_density_vs_info:base:DDTI"
  "abl4_patch_kernel8:base:DDTI"
  "abl5_tap_layers:shallow:DDTI"
  "abl5_tap_layers:deep:DDTI"
)

log "########## 模块内部消融队列启动（${#TASKS[@]} 个任务，并发 $MAXJOBS）##########"
for spec in "${TASKS[@]}"; do
  IFS=':' read -r sb arm ds <<< "$spec"
  # 等空位（pgrep 只匹配 runner，不会匹配本队列脚本）
  while [ "$(pgrep -cf 'run_abl_internal.sh')" -ge "$MAXJOBS" ]; do sleep 60; done
  case "$sb" in
    abl5_tap_layers) setsid nohup env SKIP_DONE=1 TN3K_FOLD=1 TAP_SET="$arm" bash "$RUNNER" "$sb" "$ds" >/dev/null 2>&1 & ;;
    abl6_mrf_layers) setsid nohup env SKIP_DONE=1 TN3K_FOLD=1 MRF_LAYERS="$arm" bash "$RUNNER" "$sb" "$ds" >/dev/null 2>&1 & ;;
    *)               setsid nohup env SKIP_DONE=1 TN3K_FOLD=1 bash "$RUNNER" "$sb" "$ds" >/dev/null 2>&1 & ;;
  esac
  log "已派发 $sb / $arm / $ds（当前运行 $(pgrep -cf 'run_abl_internal.sh') 个）"
  sleep 15
done
log "全部任务已派发，等待收尾..."
while [ "$(pgrep -cf 'run_abl_internal.sh')" -gt 0 ]; do sleep 120; done
log "########## 全部 24 个任务完成 ##########"
