#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef VIRT
#define MODEL ((const uint8_t *)0x50000000UL)
#define KV_BASE 0x80000000UL
#else
#define MODEL ((const uint8_t *)0x10000000UL)
#define KV_BASE 0x40000000UL
#endif

enum { CORES = 4, CTX = 8192, DIM = 1024, FF = 3072, HEAD = 128,
       Q = 2048, KV = 1024, LAYERS = 28, VOCAB = 151936,
       EOT = 151643, START = 151644, END = 151645 };
typedef void (*Task)(unsigned core, void *data);
void parallel(Task task, void *data);
uint64_t ticks(void);
uint64_t timer_hz(void);
void uart_init(void);
int poll_byte(void);
void write_byte(unsigned char c);
void print(const char *s);
int verify_model(void);
int forward(unsigned token, unsigned pos, int predict);
size_t model_bytes(void);
size_t kv_bytes_per_token(void);
void chat(void);
