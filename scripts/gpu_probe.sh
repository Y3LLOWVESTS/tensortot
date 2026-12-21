#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/gpu_probe
xcrun swiftc -O native/gpu_probe/probe.swift -o build/gpu_probe/probe -framework Metal -framework Accelerate
build/gpu_probe/probe
