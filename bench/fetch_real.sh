#!/usr/bin/env bash
# Real RPM-labelled engine loops (same car, engine-bay and exhaust microphones) for bench/eval_real.py.
# Source: github.com/ATG-Simulator/VehicleNoiseSynthesizer (MIT repo; audio credited there to Streiter_V12).
# The audio is fetched on demand and never committed here.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p _cache/real
if [ ! -d _cache/vns/.git ]; then
  [ -z "$(find _cache -maxdepth 1 -name '*:*')" ] || { echo "unexpected entry with ':' in _cache"; exit 1; }
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/ATG-Simulator/VehicleNoiseSynthesizer _cache/vns
  git -C _cache/vns sparse-checkout set Assets/DemoSceneNWHSample/CarSample
fi
for mic in eng exh; do
  for f in _cache/vns/Assets/DemoSceneNWHSample/CarSample/$mic/*.wav; do
    ffmpeg -nostdin -v error -y -i "$f" -ac 1 -ar 48000 -c:a pcm_s24le "_cache/real/vns_${mic}_$(basename "${f%.wav}").wav"
  done
done
ls _cache/real | wc -l
