#pragma once
#include "engine.hpp"
#include <iomanip>
#include <sstream>
#include <iostream>
#include <memory>

// Only control arms spool raw vectors. Read one vector per comparison.
// After a token divergence the two histories no longer match. Count IDs
// across the overlap, but stop reporting numerical error at that decision.
struct Reference {
    std::string name,stop;
    int count=0,seen=0,same=0,first_diff=0,compared=0,exact=0;
    long long elapsed=0,prefill=0;
    double worst=0,squared=0;
    std::vector<float> values;
    Tokens ids;
    std::ifstream in;
    Reference(const std::string &dir,const Tokens &prompt):values(Qwen::nv) {
        name=dir.substr(dir.find_last_of('/')+1);
        std::ifstream result(dir+"/result.tsv"),p(dir+"/prompt.ids"),s(dir+"/scores.tsv");
        check(bool(result>>stop>>count>>elapsed>>prefill)&&count>0&&count<=512&&
              elapsed>0&&prefill>0&&(stop=="limit"||stop=="eog"||stop=="partial"),"reference result");
        for(auto expected:prompt){
            int id;
            check(bool(p>>id)&&expected==id,"reference prompt");
        }
        std::string extra;
        check(!(p>>extra),"reference prompt length");
        for(int i=1;i<=count;++i){
            int pos,id;
            check(bool(s>>pos>>id)&&pos==i&&id>=0&&id<Qwen::nv,"reference token");
            ids.push_back(id);
        }
        check(!(s>>extra),"reference token count");
        in.open(dir+"/ref.f32",std::ios::binary|std::ios::ate);
        check(in&&in.tellg()==std::streampos(int64_t(count)*Qwen::nv*sizeof(float)),"reference size");
        in.seekg(0);
    }
    void add(int index,int id,const float *row) {
        if(index>=count)return;
        ++seen;
        same+=ids[index]==id;
        if(first_diff)return;
        if(ids[index]!=id)first_diff=index+1;
        const size_t bytes=values.size()*sizeof(float);
        check(bool(in.read(reinterpret_cast<char*>(values.data()),bytes)),"read control");
        ++compared;
        if(!memcmp(row,values.data(),bytes)){++exact;return;}
        for(size_t i=0;i<values.size();++i){
            double d=double(row[i])-double(values[i]);
            check(std::isfinite(d),"invalid control score");
            worst=std::max(worst,std::abs(d));
            squared+=d*d;
        }
    }
    bool report(std::ostream &o,std::ofstream &detail,const char *end,int n,
                long long decode,long long pre,bool primary)const {
        check(seen==std::min(n,count)&&compared>0,"comparison coverage");
        const bool complete=n==count&&stop==end&&stop!="partial";
        const bool match=complete&&!first_diff&&exact==count;
        const char *state=first_diff?"DIFF":!complete?"INCOMPLETE":match?"EXACT":"IDS";
        double rms=std::sqrt(squared/(double(compared)*Qwen::nv));
        detail<<name<<'\t'<<state<<'\t'<<seen<<'\t'<<same<<'\t'<<first_diff<<'\t'
              <<compared<<'\t'<<exact<<'\t'<<std::setprecision(10)<<worst<<'\t'<<rms<<'\n';
        o<<" "<<name<<"="<<state;
        if(!match){
            o<<"("<<same<<"/"<<seen<<"id,"<<exact<<"/"<<compared<<"vec";
            if(first_diff)o<<",first="<<first_diff;
            if(exact!=compared)o<<",max="<<std::scientific<<std::setprecision(2)<<worst<<",rms="<<rms;
            o<<")";
        }else if(primary){
            o<<" "<<std::fixed<<std::setprecision(3)<<double(elapsed)/decode<<"x/"
             <<double(elapsed+prefill)/(decode+pre)<<"x";
        }
        return match;
    }
};
