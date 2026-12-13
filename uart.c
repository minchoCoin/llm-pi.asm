#include "qwen.h"

#define DEBUG_PL011 0x107d001000UL
#define REG32(address) (*(volatile uint32_t *)(address))
#define UART(offset) REG32(uart_base + (offset))
static uintptr_t uart_base;

enum { DR = 0, ECR = 4, FR = 0x18, IBRD = 0x24, FBRD = 0x28,
       LCRH = 0x2c, CR = 0x30, IMSC = 0x38, ICR = 0x44, DMACR = 0x48 };
enum { BUSY = 1 << 3, RX_EMPTY = 1 << 4, TX_FULL = 1 << 5 };

#if !defined(VIRT) && !defined(DEBUG_UART)
// Firmware leaves the PCIe x4 link and RP1 BAR mapping live. Check the
// root complex before accessing RP1. Probing an unmapped window can abort.
static uintptr_t rp1_window(uintptr_t pcie) {
    const unsigned link_up = 0x30;  // PHY link up and data link active
    if ((REG32(pcie + 0x4068) & link_up) != link_up) return 0;
    for (unsigned i = 0; i < 4; i++) {
        uint64_t hi = REG32(pcie + 0x4080 + i*8) & 0xff;
        uint64_t lo = REG32(pcie + 0x4070 + i*4) & 0xfff0;
        uintptr_t base = (hi << 32) | (lo << 16);
        if (base == 0x1c00000000UL || base == 0x1f00000000UL)
            return base;
    }
    return 0;
}

static void rp1_pins(uintptr_t base) {
    // ALT4 routes UART0 TX/RX onto GPIO14/15. Use the peripheral's
    // direction and signal levels, with overrides and filters disabled.
    enum { ALT4 = 4, PULL_DOWN = 4, PULL_UP = 8, INPUT = 64, DISABLE_OUT = 128 };
    for (unsigned gpio = 14; gpio <= 15; gpio++) {
        uintptr_t ctrl = base + 0xd0000 + 8*gpio + 4;
        uintptr_t pad = base + 0xf0000 + 4*gpio + 4;
        REG32(ctrl) = ALT4;
        uint32_t flags = REG32(pad) & ~(DISABLE_OUT | PULL_UP | PULL_DOWN);
        // Keep RX idle high when the adapter is disconnected.
        if (gpio == 15) flags |= INPUT | PULL_UP | DISABLE_OUT;
        REG32(pad) = flags;
        (void)REG32(pad);  // Complete posted PCIe writes.
    }
}
#endif

static void pl011_init(unsigned clock_hz) {
    // Let the last firmware banner drain before changing the line format.
    while (UART(FR) & BUSY) {}
    UART(CR) = 0;
    UART(IMSC) = 0;
    UART(DMACR) = 0;
    UART(ICR) = 0x7ff;
    UART(ECR) = 0;
    // Keep the firmware divisor for the actual UART clock when available.
    if (!UART(IBRD)) {
        unsigned div64 = (4 * clock_hz + 57600) / 115200;
        UART(IBRD) = div64 >> 6;
        UART(FBRD) = div64 & 63;
    }
    UART(LCRH) = 0x70;  // 8N1, FIFO enabled
    UART(CR) = 0x301;   // UART, TX and RX, no flow control
    (void)UART(CR);
}

void uart_init(void) {
#ifdef VIRT
    uart_base = 0x09000000UL;
    pl011_init(24000000);
#elif defined(DEBUG_UART)
    uart_base = DEBUG_PL011;
    pl011_init(9216000);
    print("\nConsole: UART10 (debug)");
#else
    uintptr_t base = rp1_window(0x1000120000UL);
    if (!base) {
        uart_base = DEBUG_PL011;
        pl011_init(9216000);
        print("\nRP1 window unavailable. Using UART10. Check config.txt and EEPROM.");
        return;
    }
    rp1_pins(base);
    uart_base = base + 0x30000;
    pl011_init(50000000);
    print("\nConsole: UART0 (GPIO14 TX, GPIO15 RX)");
#endif
}

int read_byte(void) {
    for (;;) {
        while (UART(FR) & RX_EMPTY) {}
        unsigned d = UART(DR);
        if (!(d & 0xf00)) return d & 255;
        UART(ECR) = 0;
    }
}

void write_byte(unsigned char c) {
    if (c == '\n') write_byte('\r');
    while (UART(FR) & TX_FULL) {}
    UART(DR) = c;
}

void print(const char *s) {
    while (*s) write_byte(*s++);
}
