#include "qwen.h"

extern int cpu_on(unsigned id);
static Task job;
static void *argument;
static unsigned epoch;
static struct { _Alignas(64) unsigned value; } done[CORES];

static inline unsigned acquire(unsigned *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline void publish(unsigned *p, unsigned n) {
    __atomic_store_n(p, n, __ATOMIC_RELEASE);
    __asm__ volatile("dsb ishst; sev" ::: "memory");
}

static void worker(unsigned id) {
    unsigned seen = 1;
    publish(&done[id].value, seen);
    for (;;) {
        unsigned n = acquire(&epoch);
        if (n == seen) {
            __asm__ volatile("wfe" ::: "memory");
            continue;
        }
        job(id, argument);
        seen = n;
        publish(&done[id].value, n);
    }
}

// Single producer. Every completion releases the worker's output to core 0.
void parallel(Task task, void *data) {
    job = task;
    argument = data;
    unsigned n = acquire(&epoch) + 1;
    publish(&epoch, n);
    task(0, data);
    for (unsigned i = 1; i < CORES; i++)
        while (acquire(&done[i].value) != n)
            __asm__ volatile("wfe" ::: "memory");
}

uint64_t ticks(void) {
    uint64_t n;
    __asm__ volatile("isb; mrs %0, cntpct_el0" : "=r"(n) :: "memory");
    return n;
}

uint64_t timer_hz(void) {
    uint64_t n;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(n));
    return n;
}

void kernel_main(unsigned id) {
    if (id) worker(id);
    uart_init();
    print("\nPi 5 | Qwen3-0.6B Q4_K\n");
    uint64_t freq = timer_hz();
    publish(&epoch, 1);
    for (unsigned i = 1; i < CORES; i++) {
        if (cpu_on(i)) {
            print("PSCI CPU_ON failed\n");
            return;
        }
        uint64_t start = ticks();
        while (!acquire(&done[i].value)) {
            if (ticks() - start > 2 * freq) {
                print("Secondary CPU timeout\n");
                return;
            }
        }
    }
    print("4 cores online. Checking qwen.bin...\n");
    if (!verify_model()) {
        print("Model CRC mismatch. Check qwen.bin and kernel pairing.\n");
        return;
    }
    chat();
}

void *memcpy(void *dst, const void *src, size_t size) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    while (size--) *d++ = *s++;
    return dst;
}

void *memset(void *dst, int c, size_t size) {
    unsigned char *d = dst;
    while (size--) *d++ = c;
    return dst;
}
