# llm-pi.asm

![demo](./assets/demo.gif)

Raspberry pi 5 (AArch64) implementation of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm): Chat with **Qwen3-0.6B** through the Raspberry Pi 5 without OS. The default console uses UART0 on physical pins 8 and 10 at 115200 baud. The Pi boots directly into a bare-metal AArch64 kernel and runs inference locally on all four Cortex-A76 cores. Once the card is prepared, the Pi needs no operating system or network connection.

The kernel reads the [Unsloth Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) directly. It supports the model's Q4_K and Q6_K tensors without converting the weights.

```text
You> hello
Qwen> Hello! How can I assist you today? (p 25.06t/s, d 17.30t/s t 21.18t/s)

You> what is artifical intelligence?
Qwen> Artificial intelligence (AI) refers to the simulation of human intelligence tasks that are typically associated with human intelligence. These tasks include problem-solving, learning, reasoning, and decision-making. AI systems are designed to perform these tasks by using algorithms and data to make decisions and predictions. AI is a key component of modern technology and is used in various fields such as healthcare, finance, and education. (p 24.72t/s, d 16.78t/s t 17.91t/s)

```
The memory layout targets a Raspberry Pi 5 with 2 GB of RAM or more.

## Quick start

Run the commands below from the root of your `llm-pi.asm` checkout. On Ubuntu 24.04, install the build tools and download the model once (about 379 MiB).

```sh
sudo apt install make gcc-aarch64-linux-gnu binutils-aarch64-linux-gnu python3 curl
curl -fL --retry 3 -o Qwen3-0.6B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
make stage
```

If you already have the model, skip the download and run `make stage MODEL=/absolute/path/to/model.gguf`. The Python build tools use only the standard library.

The build produces three files in `build/boot/`.

| File | Purpose |
| --- | --- |
| `config.txt` | Selects the Pi 5 kernel and tells the firmware where to load the model |
| `kernel_2712.img` | Contains the kernel, tokenizer and tensor index for this model |
| `qwen.bin` | Contains the original GGUF bytes under a short boot filename |

**Rebuild and copy all three files together when you change models.** The tokenizer and tensor offsets in the kernel depend on the exact GGUF used at build time.

## Boot on a Raspberry Pi 5

### 1. Prepare a microSD card

Use a spare card that already boots Raspberry Pi OS Lite(64-bit) on a Pi 5. Its FAT32 boot partition needs at least 410 MiB free. Keep the firmware files and `bcm2712-rpi-5-b.dtb` in place. Back up the existing `config.txt` and `kernel_2712.img` before replacing them.

Copy the three files from `build/boot/` to the **root of the boot partition**. Adjust the mount path below for your host.

```sh
boot="/media/$USER/bootfs"
test -f "$boot/bcm2712-rpi-5-b.dtb" &&
  cp build/boot/config.txt build/boot/kernel_2712.img build/boot/qwen.bin "$boot/" &&
  sync
```

Eject the card and insert it into the powered-off Pi.

### 2. Connect the serial console

The default build (`make stage` or `make stage UART=gpio`) uses **RP1 UART0**. Use Pi 5 firmware that supports [enable_rp1_uart](https://www.raspberrypi.com/documentation/computers/config_txt.html#enable_rp1_uart). The supplied `config.txt` sets `enable_rp1_uart=1` and `pciex4_reset=0` so the kernel can use the firmware's PCIe configuration.

With the Pi powered off, connect a **3.3 V USB-to-TTL** adapter to the 40-pin header. Cross TX and RX, connect ground and leave the adapter's power pin disconnected. Power the Pi separately. Do not connect a 5 V serial signal or an RS-232 port directly to the Pi.

| Physical pin | Pi 5 signal | USB-to-TTL adapter |
| --- | --- | --- |
| 6 | Ground | GND |
| 8 | GPIO 14 / TXD0 | RX |
| 10 | GPIO 15 / RXD0 | TX |

Open a UTF-8 terminal at **115200 baud, 8N1**, with flow control and local echo off. On Linux, replace `/dev/ttyUSB0` with your adapter's device path.

```sh
sudo apt install picocom
picocom -b 115200 --flow n /dev/ttyUSB0
```

See the [Raspberry Pi UART documentation](https://www.raspberrypi.com/documentation/computers/configuration.html#configuring-uarts) for connector details.

### 3. Start chatting

Power on the Pi and allow time for the firmware to load the model. Look for `Console: UART0 (GPIO14 TX, GPIO15 RX)`, then `4 cores online` and `You>`. Type a message and press Enter. Wait for the next prompt before typing again because the console reads input only between replies.

- Type `/reset` to clear conversation history.
- Each input line can contain up to 4,096 UTF-8 bytes. Replies stop at 1,024 tokens.
- The 8,192-token context includes the chat template and prior turns. Before each turn, the kernel reserves room for the full reply and two closing tokens. If the new prompt and this reservation no longer fit, the kernel prints a notice and clears history.

### Read the speed report

Each reply ends with three measurements in tokens per second. The kernel reads the Arm generic timer on core 0.

| Label | Measurement |
| --- | --- |
| `p` | New prompt tokens, including the chat template, divided by the time spent processing them. Cached history is excluded. |
| `d` | Reply tokens divided by the decoding time, including serial output. |
| `t` | Prompt and reply tokens combined, divided by the sum of both durations. |

The report excludes typing, input tokenization and the two closing tokens used to prepare the next turn.

### Optional debug connector

To use the dedicated three-pin UART connector between the micro-HDMI ports, run `make stage UART=debug`. Copy the staged `config.txt` and `kernel_2712.img` together and reboot with a Raspberry Pi Debug Probe attached. The model can stay on the card if it is unchanged. Run `make stage` and copy both files again to return to the 40-pin header.

If the GPIO build cannot find a supported RP1 PCIe window, it sends a diagnostic and the chat console to UART10 on the debug connector. Check the staged boot configuration and Pi 5 EEPROM firmware. If the GPIO banner appears but typing has no effect, check the adapter's TX connection to physical pin 10 and confirm flow control is off.

## Run in QEMU

You can try the same model and chat loop on a Linux host without preparing an SD card. Download the GGUF first, then run either target.

```sh
sudo apt install qemu-system-arm
make test
make run
```

`make test` checks kernel relocation, four-core startup, missing-model handling, the two-turn conversation above, the speed reports and `/reset`. The missing-model error during the first boot is intentional. `make run` starts an interactive session. Press Ctrl+C to exit. Both targets accept `MODEL=/absolute/path/to/model.gguf`.

QEMU uses the AArch64 `virt` machine with a different memory map and CPU startup interface. It exercises the inference engine and serial console but cannot validate Pi firmware behavior, physical wiring or board performance.

To test the Pi-specific console code separately, install `qemu-user` and run `make test-uart`. This test uses memory in place of hardware registers to check both RP1 addresses, pin setup, transmit and receive access, and the UART10 fallback. It requires no model file.

## How it works

- [prepare.py](prepare.py) and [gguf_reader.py](gguf_reader.py) read the GGUF metadata and generate the tensor index, byte-level BPE tables and rotary position coefficients. The supported input is a single GGUF v3 file up to 512 MiB with stock Qwen3-0.6B dimensions, FP32 norms and Q4_K/Q6_K matrices.
- [boot.S](boot.S) and [platform.c](platform.c) initialize the MMU, caches and per-core stacks. Core 0 starts the other three cores through PSCI and participates in inference.
- [uart.c](uart.c) reads the PCIe controller's outbound windows, selects the RP1 mapping at `0x1c00000000` or `0x1f00000000`, configures GPIO 14 and 15 for ALT4 and enables PL011 transmit and receive. The [RP1 peripheral reference](https://datasheets.raspberrypi.com/rp1/rp1-peripherals.pdf) describes the pin functions and registers.
- [qwen.c](qwen.c) divides projection rows and attention heads among the four cores. It uses Arm NEON dot products and stores the 896 MiB FP16 KV cache in the second GiB of RAM, starting at `0x40000000` on the Pi. Attention accumulates in FP32.
- [chat.c](chat.c) handles UTF-8 input, tokenization, the Qwen chat template and multi-turn history. Generation uses greedy decoding with an empty thinking block.

The [boot configuration](config.txt) requests an initial load at `0x00200000`. Pi 5 firmware can move the kernel to `0x00080000` before entry. The startup code locates the stacks, page table and BSS relative to the running image. `make test-relocation` links the Pi kernel at both addresses and compares the resulting images. The firmware's [initramfs directive](https://www.raspberrypi.com/documentation/computers/config_txt.html#initramfs) preloads the uncompressed GGUF at the fixed address `0x10000000`.

See [third-party notices](THIRD_PARTY.md) for attribution and license terms. Model weights are downloaded separately.

# References
[1] Alexey Fateev, "llm.asm," GitHub repository. Accessed: Dec. 13, 2026. [Online]. Available: https://github.com/alesha-pro/llm.asm
[2] Unsloth, “Qwen3-0.6B-GGUF,” Hugging Face. Accessed: Dec. 13, 2026. [Online]. Available: https://huggingface.co/unsloth/Qwen3-0.6B-GGUF
[3] A. Yang et al., “Qwen3 technical report,” arXiv preprint arXiv:2505.09388, May 2025.
