#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
skill="$root/skills/qwen-iterate/SKILL.md"
export CONFIG="${CONFIG:-$root/configs/strata_iq2s_131k_recall.json}"
export PORT=8081 HOST=127.0.0.1 MODE=exact PROFILE=131k
export STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_PRIOR=0
rounds=${ROUNDS:-8}
[[ $rounds =~ ^[1-9][0-9]*$ ]] || exit 2
python3 - "$CONFIG" <<'PY'
import json,sys,pathlib,socket
provider=json.loads((pathlib.Path.home()/".pi/agent/models.json").read_text())["providers"]["local-qwen4"]
if provider["baseUrl"].rstrip("/")!="http://127.0.0.1:8081/v1" or not any(m["id"]=="qwen4-35b-a3b" and m["contextWindow"]==131072 for m in provider["models"]):
    sys.exit("Expected local-qwen4 at localhost:8081 with 131072 context")
a=json.load(open(sys.argv[1]))["args"]
if a[a.index("--max-context")+1]!="131072" or int(a[a.index("--spec")+1])>4:
    sys.exit("Expected 131072 context and draft length <= 4")
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    s.bind(("127.0.0.1",8081))
PY
log=$(mktemp -t qwen-pi.XXXXXXXX)
echo "Strata log $log" >&2
bash "$root/scripts/launch_strata.sh" >"$log" 2>&1 &
pid=$!
cleanup() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0;i<240;i++)); do
    kill -0 "$pid" 2>/dev/null || { tail -20 "$log" >&2; exit 1; }
    if curl -fsS --max-time 1 http://127.0.0.1:8081/health >/dev/null 2>&1; then
        opts=()
        if [[ $# == 1 && $1 != -* ]]; then opts=(-p); fi
        node "$HOME/.local/lib/node_modules/@earendil-works/pi-coding-agent/dist/cli.js" -ne --provider local-qwen4 --model qwen4-35b-a3b \
           --append-system-prompt "$skill" --append-system-prompt "Limit work to $rounds review rounds." \
           "${opts[@]}" "$@"
        exit 0
    fi
    sleep .5
done
tail -20 "$log" >&2
exit 1
