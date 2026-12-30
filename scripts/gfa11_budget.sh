#!/bin/bash
set -euo pipefail
export LC_ALL=C
kit="$(cd "$(dirname "$0")/.." && pwd)"
base="${1:-$kit/evidence/gfa11}"
cd "$base"
for record in fresh.tsv wide.tsv; do
    if [[ ! -f "$record" ]]; then continue; fi
    awk -F '\t' '
    function ceil(n){return int(n)+(int(n)<n)}
    FNR>1{us[$1,$3]=$5; good[$1,$3]=($6==0 && $8>=14568653);layer[$1]=1}
    END{
        for(w=8;w<=24;w+=8){
            r="read" w; ok=0; n=0; safe14=0; safe20=0;win14=0;win20=0
            for(l in layer){
                if(!(us[l,r]>0))continue
                n++
                if(!good[l,r]||!good[l,"map1"])continue
                ok++
                z=us[l,"map1"]/us[l,r]
                if(14/z>safe14)safe14=14/z
                if(20/z>safe20)safe20=20/z
                if(w*z>=14)win14++
                if(w*z>=20)win20++
            }
            if(ok>0)printf "Projection %2d | cold pairs %d/%d | full-use 14x %d/%d, 20x %d/%d | all pairs need %d and %d useful\n",w,ok,n,win14,ok,win20,ok,ceil(safe14),ceil(safe20)
            else if(n>0)printf "Projection %d | no qualifying cold pairs\n",w
        }
    }' "$record"
done
if [[ -f ffn.tsv && -f cold.tsv ]]; then
    awk -F '\t' '
    NR==FNR && FNR>1{if($3==0&&$8>=213066548)m[$1]=$6;next}
    NR!=FNR&&FNR>1{
        if($2==0&&$7>=213066548&&m[$1+1]>0){
            z=m[$1+1]/$5
            printf "FFN %d vs adjacent %d | %.3fx per pass | need %.2f/16 for 14x and %.2f/16 for 20x\n",$1,$1+1,z,14/z,20/z
        }else printf "FFN %d | cold comparison unavailable\n",$1
    }' cold.tsv ffn.tsv
fi
if [[ -f edit.tsv ]]; then
    awk -F '\t' 'FNR>1{
        if($12!=1)bad[$1,$4]=1
        us[$1,$4]+=$10; d[$1,$4]+=$5; n[$1,$4]+=$6
    }END{split("rename product",a," "); for(i=1;i<=2;i++){
        k=a[i]
        if(!bad[k,16]&&n[k,16]>0&&d[k,16]==d[k,1]&&us[k,1]>0)
            printf "SmolLM2 %s | %.2f decisions/call | %.3fx decode with prior available\n",k,d[k,16]/n[k,16],us[k,1]/us[k,16]
        else print "No matching pair for "k
    }}' edit.tsv
fi
echo "Projection and FFN estimates exclude every other operator and proposal cost."
