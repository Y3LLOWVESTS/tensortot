#!/bin/bash
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."
shasum -a 256 -qc native/tt24/source.sha256
(cd evidence/tt24 && shasum -a 256 -qc results.sha256)
awk -F '\t' 'NF!=21 || repeated[$1]++ || $8>$9 || $9>$7 || $10>$11 || $11!=15 || $12<=0 || $13<=0 || $14<=0 {bad=1}
{n++;if($15>=600)hi++;if($20<0)bad=1;if($10==$11 && $15>=53)winner++}
END {if(bad || n!=32 || hi!=22 || winner!=0)exit 1;printf "TT24 | %d archived high-range candidates | %d at 600x raw | %d qualifying\n",n,hi,winner}' evidence/tt24/fast/results/*.tsv
awk -F '\t' 'NF!=21 || seen[$1]++ || $8>$9 || $9>$7 || $10>$11 || $11!=15 {bad=1}
{n++;if($6==0)raw++;if($15>=53)mid++;if($15>=600)hi++;if($10==$11 && $15>=53)winner++}
END {if(bad || n!=585 || raw!=576 || mid!=576 || hi!=486 || winner!=0)exit 1;printf "TT24 | %d expanded trials | %d raw configs | %d at 600x raw | %d qualifying\n",n,raw,hi,winner}' evidence/tt24/{fast,expanded}/results/*.tsv
