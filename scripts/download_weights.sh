#!/bin/bash
# Tải trọng số policy + scene graph thật + căn bản đồ (file GitHub Release) và giải nén vào results/ và vast_results/.
#   bash scripts/download_weights.sh            # bản mặc định weights-v1
#   TAG=weights-v2 bash scripts/download_weights.sh
set -e
cd "$(dirname "$0")/.."
TAG=${TAG:-weights-v1}
URL="https://github.com/binh705-engineer/hsg-vla-mobile-robot/releases/download/$TAG/hsg_vla_weights_v1.zip"
TMP=$(mktemp -d)
echo "Tải $URL"
curl -fL --retry 3 -o "$TMP/w.zip" "$URL"
unzip -o -q "$TMP/w.zip" -d .
rm -rf "$TMP"
echo "Xong. Kiểm tra: ls results/q_dagger results/real/maps"
