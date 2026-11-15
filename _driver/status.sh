#!/bin/bash
# 五折进度：8 组 × 5 折 × 4 集 = 160 任务
WF="$(cd "$(dirname "$0")/.." && pwd)"
PY=/home/zyf/anaconda3/envs/segdino310/bin/python
DSLIST="${1:-BUSI DDTI UDIAT}"
total=0; done_n=0
for DS in $DSLIST; do
  echo "===== $DS ====="
  printf "%-8s" "组"
  for F in 0 1 2 3 4; do printf " %-12s" "fold$F"; done; echo
  for G in A only1 only2 only3 v1v2 v1v3 v2v3 all; do
    printf "%-8s" "$G"
    for F in 0 1 2 3 4; do
      S="-"; total=$((total+1))
      FJ=$(ls "$WF/results/$G/fold${F}_${DS}/results"/*/summary.json 2>/dev/null | tail -1)
      if [ -n "$FJ" ]; then
        D=$("$PY" -c "import json;print('%.4f'%json.load(open('$FJ'))['dice'])" 2>/dev/null)
        S="✓$D"; done_n=$((done_n+1))
      elif [ -f "$WF/results/$G/fold${F}_${DS}/runs/ckpts/best.pth" ]; then S="待测"
      elif [ -f "$WF/results/$G/fold${F}_${DS}/logs/train.log" ]; then S="训练中"
      fi
      printf " %-12s" "$S"
    done; echo
  done
done
echo "完成: $done_n / $total"
pgrep -af train_segdino | grep -oE "五折/code/[A-Za-z0-9]+" | sort | uniq -c
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader | awk '{print "GPU: "$0}'
