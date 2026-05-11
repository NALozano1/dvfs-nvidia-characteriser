#!/usr/bin/env bash
# Append CSV line counts every 10m until no sweep workers remain (or max rounds).
# Log path must be writable without root (out_comprehensive_capture is often root:root).
set -euo pipefail
BASE="/home/alex/dvfs_nvidia/out_comprehensive_capture"
LOG="${CSV_WATCH_LOG:-/tmp/dvfs_nv_agent_csv_sampling.log}"
MAX_ROUNDS="${1:-144}" # 144 * 10m = 24h
round=0
{
  echo "session_start $(date -Is) max_rounds=${MAX_ROUNDS}"
} >>"$LOG"
while (( round < MAX_ROUNDS )); do
  {
    echo ""
    echo "=== round=${round} $(date -Is) ==="
    echo -n "sweep_pgrep_count="
    pgrep -fc 'dvfs_nvidia\.scripts\.sweep' 2>/dev/null || echo 0
    echo -n "multi_gpu_pgrep_count="
    pgrep -fc 'dvfs_nvidia\.scripts\.run_multi_gpu_sweep' 2>/dev/null || echo 0
    echo -n "run_capture_pgrep_count="
    pgrep -fc '/home/alex/dvfs_nvidia/run_capture\.sh' 2>/dev/null || echo 0
    while IFS= read -r dir; do
      [[ -d "$dir" ]] || continue
      bn=$(basename "$dir")
      if [[ -f "${dir}/results.csv" ]]; then
        lc=$(wc -l <"${dir}/results.csv")
        mt=$(stat -c '%y' "${dir}/results.csv")
        echo "${bn}: results.csv lines=${lc} mtime=${mt}"
      else
        echo "${bn}: results.csv MISSING"
      fi
    done < <(find "$BASE" -maxdepth 1 -type d -name 'sweep_*' -printf '%T@\t%p\n' 2>/dev/null | sort -nr | cut -f2 | head -6)
  } >>"$LOG"
  sweep_n=$(pgrep -fc 'dvfs_nvidia\.scripts\.sweep' 2>/dev/null || echo 0)
  if [[ "${sweep_n}" -eq 0 ]]; then
    echo "sweep_workers_gone exiting $(date -Is)" >>"$LOG"
    break
  fi
  (( round++ )) || true
  sleep 600
done
echo "watch_end $(date -Is)" >>"$LOG"
