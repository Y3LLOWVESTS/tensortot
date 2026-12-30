#pragma once
#include "../gfa_next/options.h"

enum { TT_FIELD=8, TT_CACHE=16, TT_FLOW=32 };
struct tt_stats {
    uint64_t dots, saved, qkv, streamed, served, jobs, first_wait_us;
    unsigned slots;
};
#ifdef __cplusplus
extern "C" {
#endif
void tt_open(unsigned slots);
void tt_decode(unsigned slots);
struct tt_stats tt_counters(void);
void tt_close(void);
#ifdef __cplusplus
}
#endif
#ifdef __cplusplus
extern "C" {
#endif
void configure20(int choice,const char *path);
int finish20(void);
int screen21(const char *path,int kind,int candidate);
#ifdef __cplusplus
}
#endif
