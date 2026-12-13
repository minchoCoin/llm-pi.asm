OUTPUT_ARCH(aarch64)
ENTRY(_start)
SECTIONS {
    . = DEFINED(virt) ? 0x40080000 : 0x80000;
    . += DEFINED(relocation_test) ? 0x180000 : 0;
    .text : { KEEP(*(.text.boot)) *(.text .text.*) }
    .rodata : { *(.rodata .rodata.*) }
    . = ALIGN(65536);
    .data : { *(.data .data.*) }
    .bss (NOLOAD) : ALIGN(64) {
        __bss_start = .;
        *(.bss .bss.* COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    .stacks (NOLOAD) : ALIGN(64) {
        __stacks = .;
        . += 4 * 64K;
        __kernel_end = .;
    }
    ASSERT(. <= (DEFINED(virt) ? 0x50000000 : 0x10000000), "Kernel overlaps model")
    /DISCARD/ : { *(.comment .note* .eh_frame*) }
}
