#!/usr/bin/env bash
# ==============================================================================
# VSMask v2 One-Click Huawei Cloud ECS (Ubuntu 22.04) Automated Deploy Script
# Runs as root on a fresh 4c8g / 4c16g CPU ECS instance.
#
# Usage (on Huawei Cloud ECS after scp uploading vsmask_v2_cloud_bundle.tar.gz):
#   bash setup_huawei_ecs.sh /root/vsmask_v2_cloud_bundle.tar.gz
# ==============================================================================
set -euo pipefail

BUNDLE_PATH="${1:-/root/vsmask_v2_cloud_bundle.tar.gz}"
APP_DIR="/opt/vsmask"
PORT="${VSMASK_PORT:-8000}"

echo "=== [1/6] Checking system resources & optional swap ==="
MEM_MB=$(free -m | awk '/^Mem:/{print $2}')
SWAP_MB=$(free -m | awk '/^Swap:/{print $2}')
echo "Detected RAM=${MEM_MB} MB, Swap=${SWAP_MB} MB"
if [ "$MEM_MB" -lt 10000 ] && [ "$SWAP_MB" -lt 4000 ]; then
  echo "Creating 6GB swapfile for safe peak memory headroom on 8GB ECS..."
  fallocate -l 6G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=6144
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "=== [2/6] Installing system packages (ffmpeg, libsndfile1, python3-venv) ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ffmpeg libsndfile1 python3 python3-venv python3-pip curl fonts-noto-cjk

echo "=== [3/6] Extracting cloud bundle to ${APP_DIR} ==="
mkdir -p "${APP_DIR}"
tar -xzf "${BUNDLE_PATH}" -C "${APP_DIR}"
mkdir -p "${APP_DIR}/frontend/sessions"

echo "=== [4/6] Creating Python venv & installing CPU PyTorch + dependencies ==="
if [ ! -d "${APP_DIR}/venv" ]; then
  python3 -m venv "${APP_DIR}/venv"
fi
"${APP_DIR}/venv/bin/pip" install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"${APP_DIR}/venv/bin/pip" install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
"${APP_DIR}/venv/bin/pip" install -r "${APP_DIR}/deploy/requirements_cloud_cpu.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== [5/6] Configuring systemd background service (vsmask-demo) ==="
cat >/etc/systemd/system/vsmask-demo.service <<EOF
[Unit]
Description=VSMask v2 Real-Time Voice Privacy Demo Server
After=network.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment="VSMASK_DEVICE=cpu"
Environment="VSMASK_PORT=${PORT}"
Environment="HF_HUB_OFFLINE=1"
Environment="OMP_NUM_THREADS=4"
ExecStart=${APP_DIR}/venv/bin/python ${APP_DIR}/frontend/app.py --host 0.0.0.0 --port ${PORT} --device cpu
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable vsmask-demo
systemctl restart vsmask-demo

echo "=== [6/6] Waiting for health check on http://127.0.0.1:${PORT}/api/health ==="
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${PORT}/api/health" >/tmp/vsmask_health.json; then
    echo "SUCCESS! Health response:"
    cat /tmp/vsmask_health.json
    echo ""
    PUB_IP=$(curl -s --max-time 3 ifconfig.me || echo "<YOUR_ECS_PUBLIC_IP>")
    echo "=================================================================="
    echo "  VSMask v2 Web Studio is LIVE at: http://${PUB_IP}:${PORT}/"
    echo "  (Ensure Huawei Cloud Security Group allows Inbound TCP ${PORT})"
    echo "=================================================================="
    exit 0
  fi
  sleep 2
done

echo "ERROR: Service failed to respond in time. Inspect logs with: journalctl -u vsmask-demo -n 60"
journalctl -u vsmask-demo -n 40 --no-pager
exit 1
