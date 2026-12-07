#!/usr/bin/env bash
set -euo pipefail

LL=${LLAMA_BIN_DIR:?Set LLAMA_BIN_DIR to the folder containing llama-server}
M=${SPARK_MODEL:?Set SPARK_MODEL to the reference GGUF}
D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/../../.." && pwd)
O=${SPARK_REF_OUT:-$ROOT/target/deepseek-ref}
mkdir -p "$O"
exec 9>"${SPARK_GPU_LOCK:-${TMPDIR:-/tmp}/spark-reference-gpu.lock}"
flock 9

"$LL/llama-server" -m "$M" -ngl 99 --cpu-moe -c 4096 --port 8199 --temp 0 > "$O/long_server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
ready=false
for _ in $(seq 1 300); do
  if curl -fsS localhost:8199/health >/dev/null 2>&1; then ready=true; break; fi
  if ! kill -0 "$server_pid" 2>/dev/null; then echo "Reference server exited; see $O/long_server.log" >&2; exit 1; fi
  sleep 5
done
if ! "$ready"; then echo "Reference server did not become ready; see $O/long_server.log" >&2; exit 1; fi

jq -Rs '{prompt:.,n_predict:32,temperature:0,top_k:1,n_probs:5,cache_prompt:false}' "$D/long_prompt.txt" \
  | curl -fsS localhost:8199/completion -d @- > "$O/ref_long.json"
echo DONE
