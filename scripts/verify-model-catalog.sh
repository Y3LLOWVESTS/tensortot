#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -qc native/model_catalog/source.sha256
(cd evidence/tt25/user-frontier && shasum -a 256 -qc results.sha256)
awk -F '\t' 'NR==1{next}
NF!=13||seen[$1]++||$5>$6||$6>$4||$7>$8||$8!=15||$13!=($12>=600){bad=1}
{if($2!="SEED"&&(!accepted[$2]||$3!=depth[$2]+1))bad=1;depth[$1]=$3;n++;if($13==1){h++;accepted[$1]=1};if($7==$8&&$13==1)w++}
END{if(bad||n!=2572||h!=2328||w!=0)exit 1}' evidence/tt25/user-frontier/ledger.tsv
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
bash scripts/tt-models-build.sh "$tmp"
cmp "$tmp/registry.tsv" research-models/registry.tsv
diff -r "$tmp/profiles" research-models/profiles
echo "Archived profile definitions and local frontier evidence verified"
(cd evidence/model-catalog && shasum -a 256 -qc results.sha256)
for d in evidence/model-catalog/tt24-wave-route-record evidence/model-catalog/tt25-suffix-gradient; do
    (cd "$d" && shasum -a 256 -qc results.sha256)
done
awk -F '\t' '$7!=1264||$8!=476||$9!=761||$10!=0||$11!=15{bad=1}END{exit bad||NR!=1}' evidence/model-catalog/tt24-wave-route-record/f2-w4-n2-b8-r0.tsv
awk -F '\t' 'NR==2&&($4!=1264||$5!=581||$6!=914||$7!=0||$8!=15){bad=1}END{exit bad||NR!=2}' evidence/model-catalog/tt25-suffix-gradient/result.tsv
echo "Standalone TT24 and TT25 recipe audits reproduced"
