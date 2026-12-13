// Exercise the Pi build under QEMU user mode. The linker places ordinary
// memory at each MMIO address. This checks register selection, not timing.
#include "uart.c"

uint32_t controller[0x5000/4] __attribute__((section(".pcie")));
uint32_t debug[4096/4] __attribute__((section(".debugport")));
uint32_t first[0x100000/4] __attribute__((section(".rp1a")));
uint32_t second[0x100000/4] __attribute__((section(".rp1b")));

static void finish(int result) {
    // Linux AArch64 exit syscall, without a target libc.
    register long x0 __asm__("x0") = result;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" :: "r"(x0), "r"(x8));
    __builtin_unreachable();
}

#define CHECK(expr) do { if (!(expr)) finish(__LINE__); } while (0)

void _start(void) {
    const uintptr_t pcie = 0x1000120000UL;
    uart_init();
    CHECK(uart_base == 0x107d001000UL);
    CHECK(UART(CR) == 0x301);
    REG32(pcie + 0x4068) = 0xb0;
    for (int i = 0; i < 2; i++) {
        uintptr_t base = i ? 0x1f00000000UL : 0x1c00000000UL;
        REG32(pcie + 0x4080 + 8*i) = base >> 32;
        REG32(pcie + 0x4070 + 4*i) = 0xfff00000;
        REG32(base + 0xf003c) = 0x94;
        REG32(base + 0xf0040) = 0x14;
        if (i) {
            REG32(base + 0x30024) = 26;
            REG32(base + 0x30028) = 3;
        }
        uart_init();
        CHECK(uart_base == base + 0x30000);
        CHECK(REG32(base + 0xd0074) == 4 && REG32(base + 0xd007c) == 4);
        CHECK(REG32(base + 0xf003c) == 0x10);
        CHECK(REG32(base + 0xf0040) == 0xd8);
        CHECK(UART(CR) == 0x301 && UART(LCRH) == 0x70);
        CHECK(UART(IBRD) == (i ? 26 : 27) && UART(FBRD) == (i ? 3 : 8));
        write_byte('Q');
        CHECK(REG32(base + 0x30000) == 'Q');
        REG32(base + 0x30000) = 'A';
        CHECK(poll_byte() == 'A');
        UART(FR) = RX_EMPTY;
        CHECK(poll_byte() == -1);
        REG32(pcie + 0x4080 + 8*i) = 0;
    }
    finish(0);
}
