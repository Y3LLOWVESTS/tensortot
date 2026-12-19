def firstdiff($x;$y):
  first(range(0;([($x|length),($y|length)]|max))|select($x[.]!=$y[.])) // null;
def demand($ok;$msg): if $ok then . else error($msg) end;
. as $r
| [$server[]|select(.case==$r.case and .model==$r.model and .rep>=0)] as $runs
| demand((($runs|length)==2 and ($runs|map(.rep)|sort)==[0,1] and ($runs|map([.ids,.stop,.prefix])|unique|length)==1);"missing or unstable server runs")
| $runs[0] as $s
| [$prior[]|select(.case==$r.case and .model==$r.model and (.mode=="BoundDense" or .mode=="TeamBase" or .mode=="LongSymByte"))] as $base
| demand((($base|length)==1 and $r.prompt==$base[0].prompt and $r.cap==$base[0].cap and $s.prefix==($r.prompt|length));"incompatible prompt or limit")
| $base[0] as $p
| demand((($r.stop=="eos" or ($r.stop=="limit" and ($r.ids|length)==$r.cap)) and (.mode!="GuardFlash" or ($r.ids==$p.ids and $r.stop==$p.stop)));"wrong stop or GuardFlash no longer matches frozen Rust")
| firstdiff($s.ids;$r.ids) as $i
| {model,case,mode,suite:(if (.case|startswith("long")) then "long" else "standard" end),
   server_match:(.ids==$s.ids and .stop==$s.stop),tt09_match:(.ids==$p.ids and .stop==$p.stop),
   first_1based:(if $i==null then null else $i+1 end),server_id:(if $i==null then null else $s.ids[$i] end),rust_id:(if $i==null then null else .ids[$i] end),stop,server_stop:$s.stop}

