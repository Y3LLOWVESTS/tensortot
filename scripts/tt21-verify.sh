#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
mode="${1:-saved}"
[[ "$mode" == saved || "$mode" == latest ]] || exit 2
shasum -a 256 -qc native/tt21/base.sha256
for part in initial paired/{probe,dev} gate/{pairs,dev}; do
    (cd "evidence/tt21/$part" && shasum -a 256 -qc results.sha256)
done
for name in small confirm banks; do
    case "$name" in
        small) ref=evidence/tt21/small; latest=runs/tt21/small; sets=(probe dev pairs) ;;
        confirm) ref=evidence/tt21/confirm; latest=runs/tt21/confirm; sets=(test transfer) ;;
        banks) ref=evidence/tt21b; latest=runs/tt21b/latest; sets=(.) ;;
    esac
    (cd "$ref" && shasum -a 256 -qc results.sha256)
    d="$ref"
    if [[ "$mode" == latest ]]; then
        d="$(cat "$latest")"
        [[ "$d" =~ ^runs/tt21b?/[a-z]+\.[a-zA-Z0-9]+$ && ! -L "$d" ]] || exit 1
        (cd "$d" && shasum -a 256 -qc results.sha256 && shasum -a 256 -qc "$OLDPWD/$ref/ids.sha256")
    fi
    for build in "$ref/build.txt" "$d/build.txt"; do
        awk 'length($1)==64 && $2~/^(native|scripts)\//{print; n++} END{if(n<6)exit 1}' "$build" | shasum -a 256 -qc -
    done
    for group in "${sets[@]}"; do
        if [[ "$group" == . ]]; then
            awk -F '\t' '
            NR>1{
                if(NF!=13||$5<=0||$7+$8>$6||$4<0||$4>1||seen[$2,$3,$4]++)bad=1
                if(($11==0)!=$10||($12==0)!=$10||$12>$13||$11>$13)bad=1
                if($4==0){
                    ok[$2,$3]=$10;pos[$2,$3]=$11;missing[$2,$3]=$12
                    rows[$3]++;n[$3]+=$13
                }else if($10!=ok[$2,$3]||$11!=pos[$2,$3]||$12!=missing[$2,$3])bad=1
                if($3~/^(Dense|TeamDense|Simd)$/&&!$10)bad=1
            }
            END{
                split("Dense TeamDense Simd Base Next Reserve All",m," ")
                for(i=1;i<=7;i++)if(rows[m[i]]!=19||n[m[i]]!=736)bad=1
                if(bad||NR!=267)exit 1
            }' "$d/trials.tsv"
        else
            case "$group" in
                probe) n=3; cap=32 ;;
                dev) n=8; cap=32 ;;
                pairs|transfer) n=16; cap=1 ;;
                test) n=8; cap=48 ;;
            esac
            awk -F '\t' -v n="$n" -v limit="$cap" '
            NR==FNR{
                if(FNR==1)next
                if(NF!=10||$2!=limit||$5!=$6+$7-$8||$5>$3||$3>$2||$9>$2||$10>$2||($4==0)!=($3==$2))bad=1
                gate[$1]=$5;cases++;next
            }
            FNR>1{
                if(NF!=14||!( $1 in gate)||seen[$1,$2]++||$3!=($2~/^(Dense|TeamDense|Simd)$/?1:128)||$4<$14||$14<=0||$8!=limit)bad=1
                if($5>limit||$5<=0||($7==0)!=$6||$13!=($6?$8:$7-1)||$13>$8)bad=1
                if($2=="Recall")base[$1]=$9
                if($3>1&&($9!=base[$1]+$10-$11||$9>$8||$10>$9||$11>base[$1]||$12>1))bad=1
                if($3==1&&!$6)bad=1
                if($2=="Gate"&&$9!=gate[$1])bad=1
                cnt[$2]++
            }
            END{
                k=split("Dense TeamDense Simd Recall Wide Last Pair Four Eight Decay Spin Mix Gate Dual Topic Link Broad Select Fuse Route",m," ")
                for(i=1;i<=k;i++)if(cnt[m[i]]!=n)bad=1
                if(cases!=n||bad||FNR!=n*k+1)exit 1
            }' "$d/$group/coverage.tsv" "$d/$group/trials.tsv"
            if [[ "$mode" == latest ]]; then cmp "$d/$group/coverage.tsv" "$ref/$group/coverage.tsv"; fi
        fi
        if [[ "$mode" == latest ]]; then
            awk -F '\t' -v bank="$name" '
            NR==FNR{
                if($2=="Dense"){p[$1]=$3;cap[$1]=$4;gold[$1]=$5}
                if(p[$1]!=$3||cap[$1]!=$4||seen[$1,$2]++)bad=1
                seq[$1,$2]=$5;traces++;next
            }
            FNR>1{
                if(bank=="banks"){if($4!=0)next;id=$2;m=$3;match_id=$10;diff=$11}
                else{id=$1;m=$2;match_id=$6;diff=$7}
                a=gold[id];b=seq[id,m]
                if(!length(a)||!length(b)||(a==b)!=match_id)bad=1
                gsub(/\[|\]|,/," ",a);gsub(/\[|\]|,/," ",b)
                na=split(a,x," ");nb=split(b,y," ")
                j=1
                while(j<=na&&j<=nb&&x[j]==y[j])j++
                if(diff!=(match_id?0:j)||nb>cap[id]||nb-(y[nb]==2)!=$5||(y[nb]!=2&&nb!=cap[id]))bad=1
                trials++
            }
            END{if(bad||trials!=traces)exit 1}' "$d/$group/output.ids" "$d/$group/trials.tsv"
        fi
    done
done
echo "TT21 | $mode | 19 short replies, 16 subject pairs, 736 multi-token decisions | TT21B two passes"
