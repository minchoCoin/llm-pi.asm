// Pi firmware may move the entire image from 0x200000 to 0x80000.
// Form image addresses from the runtime PC on every core, including
// before the MMU is enabled. The load base must be 4 KiB aligned.
.macro image_addr reg, symbol
    adrp \reg, \symbol
    add \reg, \reg, :lo12:\symbol
.endm

// Firmware starts the primary CPU. PSCI jumps here on each secondary.
.section .text.boot,"ax"
.global _start
_start:
#ifdef VIRT
    b entry
    .long 0
    .quad 0x80000
    .quad 0x1000000
    .quad 0,0,0,0
    .ascii "ARM\x64"
    .long 0
entry:
#endif
    msr daifset, #15
    mrs x0, mpidr_el1
#ifdef VIRT
    and x0, x0, #255
#else
    ubfx x0, x0, #8, #8
#endif
    cmp x0, #4
    b.hs park
    mrs x1, CurrentEL
    cmp x1, #4
    b.eq el1
    cmp x1, #8
    b.ne park
    mov x1, #(1 << 31)
    msr hcr_el2, x1
    mov x1, #0x33ff
    msr cptr_el2, x1
    mov x1, #3
    msr cnthctl_el2, x1
    msr cntvoff_el2, xzr
    ldr x1, =0x30d00800
    msr sctlr_el1, x1
    adr x1, el1
    msr elr_el2, x1
    mov x1, #0x3c5
    msr spsr_el2, x1
    eret
el1:
    msr spsel, #1
    image_addr x1, __stacks
    add x2, x0, #1
    add x1, x1, x2, lsl #16
    mov sp, x1
    mov x1, #(3 << 20)
    msr cpacr_el1, x1
    // Normal WBWA memory and device nGnRnE, 40-bit PA, 39-bit VA.
    mov x1, #0xff
    msr mair_el1, x1
    ldr x1, =0x200803519
    msr tcr_el1, x1
    image_addr x1, l1
    msr ttbr0_el1, x1
    isb
    tlbi vmalle1
    ic iallu
    dsb sy
    isb
    ldr x1, =0x30d01805
    msr sctlr_el1, x1
    isb
    msr fpcr, xzr
    cbnz x0, 2f
    image_addr x1, __bss_start
    image_addr x2, __bss_end
1:  cmp x1, x2
    b.hs 2f
    stp xzr, xzr, [x1], #16
    b 1b
2:  bl kernel_main
park:
    wfe
    b park

.global cpu_on
cpu_on:
#ifdef VIRT
    mov x1, x0
#else
    lsl x1, x0, #8     // BCM2712 CPU numbers are in Aff1
#endif
    ldr x0, =0xc4000003
    adr x2, _start
    mov x3, xzr
#ifdef VIRT
    hvc #0
#else
    smc #0
#endif
    ret

.section .rodata.mmu,"a"
.balign 4096
l1:
#ifdef VIRT
    .quad 0x0060000000000605, 0x40000701, 0x80000701
    .zero 509 * 8
#else
    // Two GiB of shareable RAM. The upper GiB holds the FP16 KV cache.
    .quad 0x701, 0x40000701
    .zero (64 - 2) * 8
    .quad 0x0060001000000605   // BCM2712 PCIe2 controller
    .quad 0x0060001040000605   // 0x1040000000..0x107fffffff, XN device
    // Possible firmware RP1 windows, device nGnRnE and execute-never.
    .zero (112 - 66) * 8
    .quad 0x0060001c00000605
    .zero (124 - 113) * 8
    .quad 0x0060001f00000605
    .zero (512 - 125) * 8
#endif

.section .rodata.assets,"a"
.balign 64
.global tokenizer, rope
tokenizer:
    .incbin "build/tokenizer.bin"
rope:
    .incbin "build/rope.bin"
