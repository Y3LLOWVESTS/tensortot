#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum { NEXT_PANEL=1, NEXT_REUSE=2, NEXT_PACK=4 };
void next_config(unsigned flags);
uint64_t next_reuses(void);
uint64_t next_packs(void);
#ifdef __cplusplus
}
#endif
