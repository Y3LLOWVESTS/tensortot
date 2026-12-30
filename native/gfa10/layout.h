#ifndef TT_GFA10_LAYOUT_H
#define TT_GFA10_LAYOUT_H
#include <stdint.h>
struct gfa10_input {
    int8_t q[8][256];
    int16_t group[8][8];
    int32_t total[8];
    float d[8];
};
enum { GFA10_STOCK=0, GFA10_FOLD=1, GFA10_GENERAL=2, GFA10_PACKED=3, GFA10_FOLD_PACKED=4 };
struct gfa10_stats {
    uint64_t calls, blocks, uniform, rows;
};
#ifdef __cplusplus
extern "C" {
#endif
void gfa10_set(int mode,int chunk);
struct gfa10_stats gfa10_get(void);
#ifdef __cplusplus
}
#endif
#endif
