#!/bin/bash
# 四通道启动（通道=数据集）。用法: bash start.sh          # 正式 50 epoch
#                        EP=1 bash start.sh            # 冒烟（1 epoch）
DRV="$(cd "$(dirname "$0")" && pwd)"
WF="$(dirname "$DRV")"
EP="${EP:-50}"
for DS in BUSI DDTI UDIAT; do
  setsid nohup bash "$DRV/run_channel.sh" "$DS" "$EP" > "$WF/channel_${DS}.out" 2>&1 < /dev/null &
  echo "通道 $DS 已启动 (pid $!, epochs=$EP)"
done
