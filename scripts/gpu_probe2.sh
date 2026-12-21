#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/gpu_probe2
xcrun swiftc -O native/gpu_probe2/probe.swift -o build/gpu_probe2/probe -framework Metal -framework Accelerate
build/gpu_probe2/probe
