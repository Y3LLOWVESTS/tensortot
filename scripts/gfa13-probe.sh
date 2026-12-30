#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
if [[ ${1:-} == review ]];then
    shasum -a 256 -s -c evidence/gfa13/SHA256SUMS
    awk -F '\t' '
        FNR==1 {next}
        NR==FNR {
            if(!seen[$1]++){unit+=$5;blocks+=$6}
            t[$7]+=$8
            next
        }
        {
            if($1~/ffn_gate|ffn_up/)m=(96*1024+64*8192+128*25600)/2
            else if($1~/ffn_down/)m=32*5120
            else if($1~/attn_output/)m=64*5120
            else if($1=="output.weight")m=151936+32*1024
            else exit 1
            if($3==$4)base[$3]+=$5
            else {panel[$3]+=$5;rows[$3]+=$5*m/$2;outputs+=$2*$3}
        }
        END{
            printf "Q4 unit blocks %d/%d | width 128 vs 24 %.3fx CPU time | %d distinct panel output comparisons\n",unit,blocks,t[128]/t[24],outputs/2
            print "Width  row_ms  panel16_ms  sample_gain  rough_projection_only_s"
            split("24 64 128 256",w," ")
            for(i=1;i<=4;i++){
                n=w[i]
                printf "%5d  %6.3f  %10.3f  %10.3fx  %23.2f\n",n,base[n]/2000,panel[n]/2000,base[n]/panel[n],rows[n]/2000000
            }
        }' evidence/gfa13/probe/{width,panels}.tsv
    exit 0
fi
[[ $# == 0 || ( $# == 1 && "$1" == panels ) ]] || { echo "Use [panels|review]" >&2;exit 2; }
d="$PWD/build/gfa13"
e=${GFA13_ENGINE:-"$d/runtime"}
name=Qwen3-32B-Q4_K_M.gguf
model=${QWEN_GGUF:-"$PWD/models/$name"}
if [[ ! -f "$model" && -z "${QWEN_GGUF:-}" ]];then model="$HOME/Downloads/$name";fi
[[ -f "$model" && "$(stat -f %z "$model")" == 19762149024 ]] || { echo "Expected $name" >&2;exit 1; }
[[ -f "$d/libggml-cpu.1.dylib" && -f "$e/bin/libggml-base.dylib" ]] || bash scripts/gfa13.sh build >&2
/usr/bin/c++ -std=c++17 -O3 -I"$e/_deps/llama_cpp-src/ggml/include" native/gfa13_probe/width.cpp "$d/libggml-cpu.1.dylib" "$e/bin/libggml-base.dylib" -Wl,-rpath,"$d" -Wl,-rpath,"$e/bin" -o "$d/width"
DYLD_LIBRARY_PATH="$d:$e/bin" "$d/width" "$model" "$@"
