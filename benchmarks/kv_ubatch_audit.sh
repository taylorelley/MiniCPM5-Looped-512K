#!/usr/bin/env bash
# Phase 0.3 KV-semantics audit: does the looped runtime's output depend on ubatch size?
# Stock 28L is the numerical-noise control. Usage: run_audit.sh <out_dir>
set -u
BIN=${LLAMA_BIN:-./build-cpu/bin}/llama-perplexity
M=${BASE_GGUF:?set BASE_GGUF to MiniCPM5-15B-A2.5B-Q4_K_M.gguf}
AD=${LOOP_ADAPTER:?set LOOP_ADAPTER to a .loopbin}
TXT=${AUDIT_TEXT:?set AUDIT_TEXT (avoid memorised text such as licences)}
OUT=${1:-./kv_ubatch_audit_out}; mkdir -p "$OUT"
COMMON="-m $M -f $TXT -c 512 --chunks 2 -b 512 -t 4 --no-warmup"
run() { # name adapter ub [kl-base]
  local name=$1 ad=$2 ub=$3 mode=$4
  local env=(); [ "$ad" != none ] && env=(LLAMA_MINICPM5_LOOP_ADAPTER=$ad)
  if [ "$mode" = save ]; then extra="--kl-divergence-base $OUT/$name.base"; else extra="--kl-divergence-base $OUT/$mode.base --kl-divergence"; fi
  echo "=== $name ub=$ub ($(date +%T))"
  env "${env[@]}" $BIN $COMMON -ub $ub $extra > "$OUT/$name.ub$ub.log" 2>&1
  grep -E "Mean    KLD|Maximum KLD|Same top p|Mean PPL|Final estimate|RMS Δp|^\[1\]" "$OUT/$name.ub$ub.log" | head -8
}
run stock  none 512 save
run stock  none 32  stock
run looped $AD  512 save
run looped $AD  32  looped
run looped $AD  8   looped
run looped $AD  1   looped
run stock  none 1   stock
