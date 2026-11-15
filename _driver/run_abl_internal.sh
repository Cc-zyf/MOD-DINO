#!/bin/bash
# 模块内部消融 runner：每个沙盒自带配置（环境变量 + 输入尺寸 + 臂）
# 用法: run_abl_internal.sh <SANDBOX> <DS> [OUT_ROOT]
#   SANDBOX: abl1..abl6  旧臂（单创新点基础，基础模型 = A / only1 / only2）
#            abl7..abl10 新臂（完整模型基础 ①②③全开，每次只替换一个模块内部结构）
#   DS: BUSI | DDTI | UDIAT | TN3K
#   臂选择: abl5 用 TAP_SET=shallow|deep；abl6 用 MRF_LAYERS=shallow|deep
#
# 产物布局：
#   旧沙盒: <OUT_ROOT>/<arm>/<DS>/foldK_<DS>/{runs,results}
#           OUT_ROOT 默认 = 五折/模块内部消融/results/<SANDBOX>
#   新沙盒: <SANDBOX 目录>/result/<DS>/            ← ARTIFACT=1
#           ├── ckpt/foldK_<DS>_best.pth / _last.pth
#           ├── logs/foldK_<DS>_{train,test}.log
#           ├── metrics/foldK_<DS>_{metrics.csv,summary.json}
#           ├── preds/foldK_<DS>/*.png           （病例级预测 mask）
#           ├── splits/{train,val,test}_{img,mask}.txt + splits_manifest.json
#           ├── config_foldK_<DS>.json
#           ├── env.txt
#           └── runs/foldK_<DS>/                 （训练工作目录，含 ckpts/ 原始文件）
set -uo pipefail
SB="$1"; DS="$2"; OUT_ROOT="${3:-}"
TN3K_FOLD="${TN3K_FOLD:-0}"   # =1 时 TN3K 走五折（splits_folds/TN3K/TN3K_foldK），默认单次以兼容旧沙盒
ROOT=/home/zyf/Desktop/compara_model/segdino
S2=/home/zyf/Desktop/code/model_compare/segdino-main
PY=/home/zyf/anaconda3/envs/segdino310/bin/python
WF="$ROOT/五折"
CODE="$WF/模块内部消融/$SB"
[ -f "$CODE/train_segdino.py" ] || { echo "沙盒不存在: $CODE"; exit 3; }

ARTIFACT=0
case "$SB" in
  abl1_density_vs_info) MRF=plain; DIL=1,2,3; EM=off; SIZE=512; TAP=default; LAYERS=all; ARM=base ;;
  abl2_mrf_gn)           MRF=gn;    DIL=1,2,3; EM=off; SIZE=256; TAP=default; LAYERS=all; ARM=base ;;
  abl3_mrf_dil111)       MRF=mrf;   DIL=1,1,1; EM=off; SIZE=256; TAP=default; LAYERS=all; ARM=base ;;
  abl4_patch_kernel8)    MRF=plain; DIL=1,2,3; EM=on;  SIZE=256; TAP=default; LAYERS=all; ARM=base ;;
  abl5_tap_layers)       MRF=plain; DIL=1,2,3; EM=on;  SIZE=256; TAP="${TAP_SET:-shallow}"; LAYERS=all; ARM="$TAP" ;;
  abl6_mrf_layers)       MRF=mrf;   DIL=1,2,3; EM=off; SIZE=256; TAP=default; LAYERS="${MRF_LAYERS:-shallow}"; ARM="$LAYERS" ;;
  # --- 2026-10-10 新增：以「完整模型（①②③全开）」为基础，每次只替换一个模块的内部结构 ---
  abl7_mrf_gn_full)      MRF=gn;    DIL=1,2,3; EM=on;  SIZE=256; TAP=default; LAYERS=all; ARM=base; DEFORM=deform; ARTIFACT=1 ;;  # M1
  abl8_mrf_dil111_full)  MRF=mrf;   DIL=1,1,1; EM=on;  SIZE=256; TAP=default; LAYERS=all; ARM=base; DEFORM=deform; ARTIFACT=1 ;;  # M2
  abl9_deform_fixed)     MRF=mrf;   DIL=1,2,3; EM=on;  SIZE=256; TAP=default; LAYERS=all; ARM=base; DEFORM=fixed;  ARTIFACT=1 ;;  # D1
  abl10_deform_dwconv)   MRF=mrf;   DIL=1,2,3; EM=on;  SIZE=256; TAP=default; LAYERS=all; ARM=base; DEFORM=dwconv; ARTIFACT=1 ;;  # D2
  *) echo "未知沙盒: $SB"; exit 3 ;;
esac

case "$DS" in DDTI) EXT=.PNG ;; TN3K) EXT=.jpg ;; *) EXT=.png ;; esac
if [ -z "$OUT_ROOT" ]; then
  if [ "$ARTIFACT" = "1" ]; then OUT_ROOT="$CODE/result"; else OUT_ROOT="$WF/模块内部消融/results/$SB"; fi
fi
mkdir -p "$WF/logs"
SLOG="$WF/logs_ablint_${SB}_${ARM}_${DS}.log"
log() { echo "[$(date '+%F %T')] [$SB/$ARM/$DS] $*" >> "$SLOG"; }

run_one() {  # $1=TAG $2=DATA_DIR $3=OUT（新: 数据集级目录；旧: 折目录）
  local TAG="$1" DD="$2" OUT="$3"
  local RUN SROOT ART
  if [ "$ARTIFACT" = "1" ]; then
    ART="$OUT/$DS"; RUN="$ART/runs/$TAG"; SROOT="$RUN/test"
  else
    ART=""; RUN="$OUT/runs"; SROOT="$OUT/results"
  fi
  local SOL="$RUN/logs_train.log" STL="$RUN/logs_test.log"
  mkdir -p "$RUN"
  if [ "${SKIP_DONE:-0}" = "1" ] && [ -f "$RUN/ckpts/best.pth" ] \
     && find "$SROOT" -name summary.json 2>/dev/null | grep -q .; then
    log "[SKIP] $TAG 已完成（ckpt + test summary 齐全）"; return 0
  fi
  local T0=$(date +%s)
  log ">>> $TAG 训练开始 (EM=$EM MRF=$MRF DIL=$DIL TAP=$TAP LAYERS=$LAYERS DEFORM=${DEFORM:-deform} size=$SIZE)"
  MRF_MODE=$MRF MRF_DIL=$DIL TAP_SET=$TAP MRF_LAYERS=$LAYERS DEFORM_MODE=${DEFORM:-deform} "$PY" "$CODE/train_segdino.py" \
    --data_dir "$DD" --dataset "$DS" \
    --input_h "$SIZE" --input_w "$SIZE" --dino_size s \
    --repo_dir "$S2/dinov3" --dino_ckpt "$S2/web_pth/dinov3_vits16_pretrain.pth" \
    --img_dir_name img --label_dir_name mask --mask_ext "$EXT" \
    --epochs 50 --batch_size 4 --lr 1e-4 --weight_decay 1e-4 --seed 42 \
    --mode unfrozen --experiment_mode "$EM" \
    --save_dir "$RUN" > "$SOL" 2>&1
  local TR=$?
  if [ -f "$RUN/ckpts/best.pth" ]; then
    log "<<< $TAG 训练完成(exit=$TR, $(( $(date +%s) - T0 ))s)，测试开始"
    MRF_MODE=$MRF MRF_DIL=$DIL TAP_SET=$TAP MRF_LAYERS=$LAYERS DEFORM_MODE=${DEFORM:-deform} "$PY" "$CODE/test_segdino.py" \
      --data_dir "$DD" --dataset "$DS" \
      --input_h "$SIZE" --input_w "$SIZE" --dino_size s \
      --repo_dir "$S2/dinov3" --dino_ckpt "$S2/web_pth/dinov3_vits16_pretrain.pth" \
      --img_dir_name img --label_dir_name mask --mask_ext "$EXT" \
      --mode unfrozen --experiment_mode "$EM" \
      --save_root "$SROOT" --ckpt "$RUN/ckpts/best.pth" \
      > "$STL" 2>&1
    local TS=$(grep -h "Test Summary" "$STL" 2>/dev/null | tail -1)
    log "[OK] $TAG 全程 $(( $(date +%s) - T0 ))s | ${TS:-无Summary}"
    if [ -n "$ART" ]; then
      mkdir -p "$ART/ckpt" "$ART/logs" "$ART/metrics" "$ART/preds/$TAG" "$ART/splits"
      cp -f "$RUN/ckpts/best.pth" "$ART/ckpt/${TAG}_best.pth" 2>/dev/null
      cp -f "$RUN/ckpts/last.pth" "$ART/ckpt/${TAG}_last.pth" 2>/dev/null
      cp -f "$SOL" "$ART/logs/${TAG}_train.log" 2>/dev/null
      cp -f "$STL" "$ART/logs/${TAG}_test.log" 2>/dev/null
      cp -f "$RUN/config.json" "$ART/config_${TAG}.json" 2>/dev/null
      cp -f "$RUN/env.txt" "$ART/env.txt" 2>/dev/null
      [ -d "$RUN/splits" ] && cp -rf "$RUN/splits/." "$ART/splits/" 2>/dev/null
      find "$SROOT" -name test_metrics.csv -exec cp -f {} "$ART/metrics/${TAG}_metrics.csv" \; 2>/dev/null
      find "$SROOT" -name summary.json -exec cp -f {} "$ART/metrics/${TAG}_summary.json" \; 2>/dev/null
      find "$SROOT/pred_masks" -name "*.png" -exec cp -f {} "$ART/preds/$TAG/" \; 2>/dev/null
      log "[ART] 产物已汇总到 $ART"
    fi
  else
    log "[FAIL] $TAG 训练失败(exit=$TR)"
  fi
}

if [ "$DS" = "TN3K" ]; then
  PROTO=$([ "$TN3K_FOLD" = "1" ] && echo "五折" || echo "单次官方614")
  DATA_ROOT="$WF/splits_folds/TN3K"
else
  PROTO="五折"
  DATA_ROOT="$WF/splits_folds/$DS"
fi
log "########## $SB / $ARM / $DS 启动 | 协议=$PROTO | 数据根=$DATA_ROOT | 输出根=$OUT_ROOT ##########"
if [ "$DS" = "TN3K" ] && [ "$TN3K_FOLD" != "1" ]; then
  # TN3K 单次（官方 614 test）—— 旧行为，向后兼容
  if [ "$ARTIFACT" = "1" ]; then
    run_one "TN3K" "$ROOT/闲置/TN3K_fixed" "$OUT_ROOT"
  else
    run_one "TN3K" "$ROOT/闲置/TN3K_fixed" "$OUT_ROOT/$ARM/TN3K"
  fi
else
  for FOLD in 0 1 2 3 4; do
    if [ "$ARTIFACT" = "1" ]; then
      run_one "fold${FOLD}_${DS}" "$WF/splits_folds/${DS}/${DS}_fold$FOLD" "$OUT_ROOT"
    else
      run_one "fold${FOLD}_${DS}" "$WF/splits_folds/${DS}/${DS}_fold$FOLD" "$OUT_ROOT/$ARM/$DS/fold${FOLD}_${DS}"
    fi
  done
fi
log "########## $SB / $ARM / $DS 结束 ##########"
