#!/bin/bash
# 消融任务 runner：单组 × 单数据集
# 用法: run_abl.sh <GROUP> <EM> <MM> <DS> [OUT_ROOT]
#   EM: on|off   MM: mrf|plain   DS: BUSI|DDTI|UDIAT|TN3K
#   DS=TN3K 默认 -> 单次官方 614 (splits_folds/TN3K_fixed)，输出到 $OUT_ROOT (默认 results/$GROUP/TN3K)
#   TN3K_FOLD=1 DS=TN3K -> 官方 JSON 五折协议（trainval 2879 内部五折，test 固定官方 614）
#       数据: splits_folds/TN3K_foldK  (每折 train 2303 / val 576 / test 614)
#       输出: $OUT_ROOT/foldK_TN3K     (默认 results/$GROUP/TN3K，与单次产物共存不冲突)
#   其他 DS  -> 五折，输出到 $OUT_ROOT/foldK_$DS (默认 results/$GROUP/$DS)
set -uo pipefail
GROUP="$1"; EM="$2"; MM="$3"; DS="$4"; OUT_ROOT="${5:-}"
TN3K_FOLD="${TN3K_FOLD:-0}"   # =1 时 TN3K 走官方 JSON 五折
ROOT=/home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
PY=/home/zyf/anaconda3/envs/segdino310/bin/python
WF="$ROOT/五折"
CODE="$WF/code/$GROUP"
[ -f "$CODE/train_segdino.py" ] || { echo "沙盒不存在: $CODE"; exit 3; }
case "$DS" in DDTI) EXT=.PNG ;; TN3K) EXT=.jpg ;; *) EXT=.png ;; esac
if [ -z "$OUT_ROOT" ]; then
  if [ "$DS" = "TN3K" ] && [ "$TN3K_FOLD" = "1" ]; then
    OUT_ROOT="$WF/results/五折TN3K重新跑/$GROUP/TN3K"    # TN3K 五折：每组独立子目录
  elif [ "$DS" = "TN3K" ]; then
    OUT_ROOT="$WF/results/$GROUP/TN3K"                   # TN3K 单次（旧行为不变）
  else
    OUT_ROOT="$WF/results/$GROUP/$DS"
  fi
fi
mkdir -p "$WF/logs"
SLOG="$WF/logs_abl_${GROUP}_${DS}.log"
log() { echo "[$(date '+%F %T')] [$GROUP/$DS] $*" >> "$SLOG"; }

run_one() {  # $1=TAG  $2=DATA_DIR  $3=OUT
  local TAG="$1" DD="$2" OUT="$3"
  local RUN="$OUT/runs"
  mkdir -p "$OUT"
  if [ "${SKIP_DONE:-0}" = "1" ] && ls "$OUT/results"/*/summary.json >/dev/null 2>&1; then
    log "[SKIP] $TAG 已有结果"; return 0
  fi
  local T0=$(date +%s)
  log ">>> $TAG 训练开始 (50ep, EM=$EM MM=$MM)"
  MRF_MODE=$MM MRF_DIL=1,2,3 "$PY" "$CODE/train_segdino.py" \
    --data_dir "$DD" --dataset "$DS" \
    --input_h 256 --input_w 256 --dino_size s \
    --repo_dir "$S2/dinov3" --dino_ckpt "$S2/web_pth/dinov3_vits16_pretrain.pth" \
    --img_dir_name img --label_dir_name mask --mask_ext "$EXT" \
    --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
    --mode unfrozen --experiment_mode "$EM" \
    --save_dir "$RUN" > "$OUT/logs_train.log" 2>&1
  local TR=$?
  if [ -f "$RUN/ckpts/best.pth" ]; then
    log "<<< $TAG 训练完成(exit=$TR, $(( $(date +%s) - T0 ))s)，测试开始"
    MRF_MODE=$MM MRF_DIL=1,2,3 "$PY" "$CODE/test_segdino.py" \
      --data_dir "$DD" --dataset "$DS" \
      --input_h 256 --input_w 256 --dino_size s \
      --repo_dir "$S2/dinov3" --dino_ckpt "$S2/web_pth/dinov3_vits16_pretrain.pth" \
      --img_dir_name img --label_dir_name mask --mask_ext "$EXT" \
      --mode unfrozen --experiment_mode "$EM" \
      --save_root "$OUT/results" --ckpt "$RUN/ckpts/best.pth" \
      > "$OUT/logs_test.log" 2>&1
    local TS=$(grep -h "Test Summary" "$OUT/logs_test.log" 2>/dev/null | tail -1)
    log "[OK] $TAG 全程 $(( $(date +%s) - T0 ))s | ${TS:-无Summary}"
  else
    log "[FAIL] $TAG 训练失败(exit=$TR)"
  fi
}

log "########## $GROUP/$DS 启动 (EM=$EM MM=$MM) ##########"
if [ "$DS" = "TN3K" ] && [ "$TN3K_FOLD" != "1" ]; then
  run_one "TN3K" "$ROOT/闲置/TN3K_fixed" "$OUT_ROOT"
else
  for FOLD in 0 1 2 3 4; do
    run_one "fold${FOLD}_${DS}" "$WF/splits_folds/${DS}/${DS}_fold$FOLD" "$OUT_ROOT/fold${FOLD}_${DS}"
  done
fi
log "########## $GROUP/$DS 结束 ##########"
