#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void t12_init(int fd);
void t12_add(const char *name,uint64_t off,int k,int rows);
uint64_t t12_calls(void);
uint64_t t12_bytes(void);
#ifdef __cplusplus
}
#endif
