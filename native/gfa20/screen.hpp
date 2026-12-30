static int screen(const char *path,const char *dir){
    std::ofstream detail(std::string(dir)+"/kernels.tsv"),selection(std::string(dir)+"/choice");
    check(detail&&selection,"kernel output");
    detail<<"q\tpair\tbase_us\tnew_us\n";
    int flags=0;
    for(int q:{4,6}){
        std::array<double,4> speed{};
        int wins=0;bool valid=true;
        for(int i=0;i<4;i++){
            int a=screen21(path,q,i%2),b=screen21(path,q,1-i%2);
            if(i%2)std::swap(a,b);
            detail<<q<<'\t'<<i<<'\t'<<a<<'\t'<<b<<'\n';
            if(a<=0||b<=0){valid=false;break;}
            speed[i]=double(a)/b;wins+=a>b;
        }
        if(!valid){std::cout<<"Q"<<q<<" rejected (sample or output mismatch) ";continue;}
        std::sort(speed.begin(),speed.end());
        double median=(speed[1]+speed[2])/2;
        if(wins>=3 && median>=1.02)flags|=(q==4?1:2);
        std::cout<<"Q"<<q<<" exact "<<std::fixed<<std::setprecision(3)<<median<<"x wins="<<wins<<"/4 ";
    }
    selection<<flags<<'\n';detail.close();selection.close();
    check(detail&&selection,"kernel write");
    std::cout<<"selected="<<flags<<" (1=Q4 2=Q6 3=both)\n";
    return 0;
}
