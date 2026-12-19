def checkcase($model):
  . as $rows |
  if (length!=2 or (map(.rep)|sort)!=[0,1] or (map([.ids,.stop,.prefix])|unique|length)!=1)
    then error("Unstable native replies") else . end |
  .[0] as $r |
  [$tt[]|select(.model==$model and .case==$r.case)] as $arms |
  if ($arms|length)==0 or any($arms[];(.prompt|length)!=$r.prefix) then error("Invalid case or prefix") else . end |
  [$arms[] | . as $a |
    (first(range(0;([($a.ids|length),($r.ids|length)]|max)) | select($a.ids[.]!=$r.ids[.]))//null) as $j |
    {case:$a.case,mode:$a.mode,matched:($j==null and $r.stop==$a.stop),
     first:(if $j!=null then {position:($j+1),native:$r.ids[$j],rust:$a.ids[$j]} elif $r.stop!=$a.stop then {native_stop:$r.stop,rust_stop:$a.stop} else null end)}];
map(select(.rep>=0))|group_by([.model,(.case|startswith("long"))])|
if length==0 then error("No engine observations") else . end |
map(. as $rows|.[0].model as $m|
   (group_by(.case)|map(checkcase($m))|add) as $checks |
   {model:$m,run:(if (.[0].case|startswith("long")) then "long" else "standard" end),cases:($rows|length/2),server_rate:(((map(.ids|length)|add)*10000/(map(.ms)|add)|round)/10),
    agreement:($checks|group_by(.mode)|map("\(.[0].mode) \(map(select(.matched))|length)/\(length)")|join(", ")),
    first_failure:($checks|map(select(.matched==false))|first),checks:$checks})
