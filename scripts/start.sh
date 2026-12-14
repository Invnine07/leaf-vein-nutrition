#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PORT="${DEPLOY_RUN_PORT:-${PORT:-3000}}"
echo "启动叶脉营养服务，端口 ${PORT}"
exec node server.js
