{
 let base=all.len();
 for line in include_str!("reserve.tsv").lines(){
    let mut c=line.split('\t');
    let label=format!("hold-{}",c.next().unwrap());
    let limit:usize=c.next().unwrap().parse().unwrap();
    let mut p=vec![1];
    for word in c.next().unwrap().split_whitespace(){
        p.push(if let Some(s)=word.strip_prefix('#'){s.parse().unwrap()}else{words(v,word)[1]})
    }
    assert!(p.len()+limit<=129&&p.iter().all(|&i|i<v.len())&&c.next().is_none());
    assert!(!all.iter().any(|a|a.p==p||a.label==label),"overlap {label}");
    all.push(Case{label,p,limit,set:"reserved"});
 }
 assert_eq!(all.len()-base,8);
 for s in CAL{let p=words(v,s);assert!(!all.iter().any(|c|c.p==p))}
 let mut n=0;
 all.retain(|p|{
     let stress=STRESS.contains(&p.label.as_str());
     if (stress||p.set=="dev") && n<3 {n+=1;return true}
     stress||matches!(p.set,"tt32-fresh"|"tt33"|"tt34"|"reserved")
 });
 assert_eq!(all.len(),24);
}
