#!/usr/bin/env bash
# 供同一局域网内其他设备访问：监听 0.0.0.0（非仅本机 127.0.0.1）。
# 用法（在已激活含 torch 的 conda 环境后，于任意目录执行）:
#   bash /path/to/second/rock_web/run_lan_server.sh
# 可选环境变量:
#   ROCK_WEB_HOST   默认 0.0.0.0
#   ROCK_WEB_PORT   默认 8765
#   ROCK_WEB_PYTHON 解释器路径，默认 python3（请指向已安装依赖的环境）
#   网站路径前缀默认 /rock1.0，见 rock_web/app.py 中 ROCK_WEB_BASE_PATH
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# 默认 180-query 权重（out_mask2former_q180_v2）；旧版 out_mask2former_q180 已失效
export ROCK_CHECKPOINT="${ROCK_CHECKPOINT:-$ROOT/out_mask2former_q180_v2/checkpoint-4930}"
HOST="${ROCK_WEB_HOST:-0.0.0.0}"
PORT="${ROCK_WEB_PORT:-8765}"
BASE="${ROCK_WEB_BASE_PATH:-/rock1.0}"
PYTHON="${ROCK_WEB_PYTHON:-python3}"
LAN_IP=""
for iface in en0 en1 bridge0; do
  ip="$(ipconfig getifaddr "$iface" 2>/dev/null || true)"
  if [[ -n "$ip" ]]; then
    LAN_IP="$ip"
    break
  fi
done
echo "ROCK_CHECKPOINT=${ROCK_CHECKPOINT}"
echo "监听 ${HOST}:${PORT}（局域网访问需为 0.0.0.0，当前 HOST=${HOST}）"
if [[ "$HOST" == "0.0.0.0" && -n "$LAN_IP" ]]; then
  if [[ "$BASE" == "/" || -z "$BASE" ]]; then
    echo "同一 Wi-Fi / 局域网内他人浏览器打开: http://${LAN_IP}:${PORT}/"
  else
    echo "同一 Wi-Fi / 局域网内他人浏览器打开: http://${LAN_IP}:${PORT}${BASE}/"
  fi
else
  echo "本机访问: http://127.0.0.1:${PORT}${BASE}/"
fi
exec "$PYTHON" -m uvicorn rock_web.app:app --host "$HOST" --port "$PORT"
