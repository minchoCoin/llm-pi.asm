CROSS ?= aarch64-linux-gnu-
MODEL ?= Qwen3-0.6B-Q4_K_M.gguf
UART ?= gpio
ifeq ($(UART),debug)
PI_FLAGS = -DDEBUG_UART
else ifneq ($(UART),gpio)
$(error UART must be gpio or debug)
endif
CC = $(CROSS)gcc
FLAGS = -O3 -mcpu=cortex-a76 -ffreestanding -fno-strict-aliasing -fno-stack-protector \
        -fno-pie -no-pie -ffast-math -nostdlib -static -Wall -Wextra -Ibuild \
        -Wl,--build-id=none -T kernel.ld
SOURCES = boot.S platform.c uart.c qwen.c chat.c

.PHONY: all prepare virt run test stage test-relocation
all: build/kernel_2712.img
prepare:
	python3 -B prepare.py "$(MODEL)"

build/kernel_2712.img: prepare $(SOURCES) qwen.h unicode.h kernel.ld
	$(CC) $(PI_FLAGS) $(FLAGS) $(SOURCES) -o build/pi5.elf
	$(CROSS)objcopy -O binary build/pi5.elf $@

virt: prepare $(SOURCES) qwen.h unicode.h kernel.ld
	$(CC) -DVIRT -Wl,--defsym=virt=1 $(FLAGS) $(SOURCES) -o build/virt.elf
	$(CROSS)objcopy -O binary build/virt.elf build/virt.img

QEMU = qemu-system-aarch64 -M virt -cpu max -m 2048 -smp 4 -nodefaults -display none \
       -serial stdio -kernel build/virt.img
LOADER = -device loader,file="$(MODEL)",addr=0x50000000,force-raw=on

run: virt
	$(QEMU) $(LOADER)

test-relocation: all
	$(CC) $(PI_FLAGS) -Wl,--defsym=relocation_test=1 $(FLAGS) $(SOURCES) -o build/relinked.elf
	$(CROSS)objcopy -O binary build/relinked.elf build/relinked.img
	cmp build/kernel_2712.img build/relinked.img

test: virt test-relocation
	python3 test_chat.py $(QEMU) $(LOADER)

stage: all
	mkdir -p build/boot
ifeq ($(UART),debug)
	sed '/^enable_rp1_uart=/d; /^pciex4_reset=/d' config.txt > build/boot/config.txt
else
	cp config.txt build/boot/
endif
	cp build/kernel_2712.img build/boot/
	cp "$(MODEL)" build/boot/qwen.bin

QEMU_USER ?= qemu-aarch64
.PHONY: test-uart
test-uart:
	mkdir -p build
	$(CC) -O3 -Wall -Wextra -ffreestanding -fno-pie -no-pie -nostdlib -static \
	    -Wl,--section-start=.pcie=0x1000120000,--section-start=.debugport=0x107d001000 \
	    -Wl,--section-start=.rp1a=0x1c00000000,--section-start=.rp1b=0x1f00000000 \
	    test_uart.c -o build/test-uart
	timeout 10 $(QEMU_USER) build/test-uart
