#!/bin/bash
# GPU 候补启动器：等待显存空闲后自动续跑剩余的 25 折
# - 每 5 分钟检查一次空闲显存，≥16GB（够 8 通道：4×EM=on 2.5G + 4×EM=off 1.2G + 余量）才拉起
# - 若检测到我们自己的训练已在跑，直接退出（防止重复启动）
# - 拉起后本脚本退出；日志：五折/logs_wait_resume.log
LOG=/home/zyf/Desktop/compara_model/segdino/五折/logs_wait_resume.log
WF=/home/zyf/Desktop/compara_model/segdino/五折
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "=== 候补启动器开始（每 5 分钟检查，等待空闲显存 ≥ 16000MB）==="

if pgrep -f "segdino310/bin/python.*train_segdino" >/dev/null 2>&1; then
  log "检测到我们自己的训练已在跑 → 退出（无需候补）"
  exit 0
fi

while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "${free:-}" ] && [ "$free" -ge 16000 ]; then
    log "GPU 空闲 ${free}MB ≥ 16000MB → 拉起剩余任务"
    break
  fi
  sleep 300
done

cd "$WF" || exit 3
# 新 4 组（EM=on，各剩 1-2 折）
for sb in abl9_deform_fixed abl10_deform_dwconv abl8_mrf_dil111_full abl7_mrf_gn_full; do
  setsid nohup env TN3K_FOLD=1 SKIP_DONE=1 bash _driver/run_abl_internal.sh "$sb" TN3K >/dev/null 2>&1 &
  sleep 2
  log "已拉起 run_abl_internal.sh $sb TN3K"
done
# 第6/7次（EM=off，各剩 4-5 折）
for RND in 第六次 第七次; do
  for spec in "A:plain" "v1v3:mrf"; do
    IFS=':' read -r g mm <<< "$spec"
    OUT="$WF/results/五折TN3K重新跑/$g/TN3K/$RND"
    setsid nohup env TN3K_FOLD=1 SKIP_DONE=1 bash _driver/run_abl.sh "$g" off "$mm" TN3K "$OUT" >/dev/null 2>&1 &
    sleep 2
    log "已拉起 run_abl.sh $g ($mm) TN3K → $RND"
  done
done
log "=== 8 通道全部拉起，候补启动器退出 ==="
