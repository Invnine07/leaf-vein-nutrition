#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PORT="${DEPLOY_RUN_PORT:-${PORT:-3000}}"

# 线上密钥：优先用平台注入的环境变量；没有时读部署包里的 .deploy.key（该文件不进 git）
if [ -z "${ZHIPU_API_KEY:-}" ] && [ -f .deploy.key ]; then
  export ZHIPU_API_KEY="$(tr -d '\r\n' < .deploy.key)"
fi

echo "启动叶脉营养服务，端口 ${PORT}"
exec node server.js
