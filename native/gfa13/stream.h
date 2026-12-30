#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void t13_init(int fd,int resident);
void t13_add(const char *name,uint64_t off,int k,int rows,int type);
uint64_t t13_calls(void);
uint64_t t13_bytes(void);
uint64_t t13_folds(void);
#ifdef __cplusplus
}
#endif
