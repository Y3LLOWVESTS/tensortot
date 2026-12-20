#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
case "${1:-saved}" in saved|latest) ;; *) exit 2 ;; esac
shasum -a 256 -qc native/tt21/base.sha256
shasum -a 256 -qc native/tt22/source.sha256
modes=(probe check refine curve confirm fresh stress isolate blind)
if [[ $# -ge 2 ]]; then modes=("$2"); fi
for m in "${modes[@]}"; do
    cases=8
    case "$m" in
        probe) cases=3; models=13 ;;
        check) models=13 ;;
        refine) models=12 ;;
        curve|confirm|fresh) models=10 ;;
        stress) cases=7; models=10 ;;
        isolate) cases=7; models=11 ;;
        blind) models=11 ;;
        *) exit 2 ;;
    esac
    ref="evidence/tt22/$m"
    d="$ref"
    (cd "$d" && shasum -a 256 -qc results.sha256)
    if [[ "${1:-saved}" == latest ]]; then
        d="$(cat "runs/tt22/$m")"
        [[ "$d" =~ ^runs/tt22/$m\.[a-zA-Z0-9]+$ && ! -L "$d" ]] || exit 1
        (cd "$d" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$OLDPWD/$ref/ids.sha256")
        diff -u <(cut -f1-4,8-11 "$ref/trials.tsv") <(cut -f1-4,8-11 "$d/trials.tsv")
    fi
    awk -F '\t' -v c="$cases" -v n="$models" '
    NR>1 {
        key=$1 SUBSEP $2
        if(NF!=11 || seen[key,$3]++ || ($3!=0 && $3!=1) || $4<0 || $6<=0 || $7<=0 || $5<$6+$7 || ($8!=0 && $8!=1) || ($8==1)!=($9==0) || $11<$4)exit 1
        if($2=="Dense" || $2=="TeamDense" || $2=="Simd")if(!$8)exit 1
        if(!counts[$1]++)nc++
        if(!paths[$2]++)np++
        if($3==0) base[key]=$4 FS $8 FS $9 FS $10 FS $11
        if($3==1 && base[key]!=($4 FS $8 FS $9 FS $10 FS $11))exit 1
    }
    END{if(nc!=c || np!=n || NR!=2*c*n+1 || !paths["Dense"] || !paths["TeamDense"] || !paths["Simd"])exit 1}' "$d/trials.tsv"
done
echo "TT22 | ${#modes[@]} screens verified (${1:-saved})"
