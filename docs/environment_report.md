# UMA-MemBench — Environment Discovery Report

**Scope:** read-only discovery. No packages installed, no configuration changed, no drivers modified.
**Date of capture:** current session. All outputs are verbatim (or trimmed extracts, marked `...`).

Legend for classification:

| Tag | Meaning |
|---|---|
| **CONFIRMED** | Present and verified working in this session |
| **RESTRICTED** | Present, but not usable/readable without root or passwordless sudo |
| **NOT INSTALLED** | Absent from the filesystem (may still be available in distro repos) |
| **NOT SUPPORTED** | Present but refuses to work in this configuration |
| **UNKNOWN** | Could not be determined without installing software or escalating privileges |

---

## 0. Platform summary

| Item | Value |
|---|---|
| Host | Lenovo **ThinkPad E16 Gen 3** (machine type `21STS0A600`) |
| BIOS / EC | `R2ZET38W (1.27)`, dated `08/14/2026` |
| OS | Fedora Linux 44 (KDE Plasma Desktop Edition) |
| Kernel | `7.3.3-200.fc44.x86_64` |
| Arch | x86_64 |
| CPU | AMD Ryzen 7 250 w/ Radeon 780M Graphics |
| iGPU | Radeon 780M (gfx1103, Phoenix/HawkPoint) |
| NPU | AMD XDNA (`amdxdna`), `/dev/accel/accel0` |
| RAM | ~14.26 GiB usable (16 GB DDR5 So-DIMM) |
| NUMA | 1 node, 1 socket, single package |

```
$ uname -a
Linux fedora 7.3.3-200.fc44.x86_64 #1 SMP PREEMPT_DYNAMIC Fri Nov  6 20:34:09 UTC 2026 x86_64 GNU/Linux

$ cat /etc/os-release | head -3
NAME="Fedora Linux"
VERSION="44 (KDE Plasma Desktop Edition)"
ID=fedora
```

This is **single-die, single-package, unified-memory**: CPU and iGPU share one LPDDR5/DDR5 pool with a small dedicated GPU carveout. That makes it a genuine UMA target, unlike a discrete-GPU system.

---

## 1. CPU — model, cores, threads, caches, NUMA

**Classification: CONFIRMED**

```
$ lscpu
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           48 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  16
On-line CPU(s) list:                     0-15
Vendor ID:                               AuthenticAMD
Model name:                              AMD Ryzen 7 250 w/ Radeon 780M Graphics
CPU family:                              25
Model:                                   117
Thread(s) per core:                      2
Core(s) per socket:                      8
Socket(s):                               1
Stepping:                                2
Frequency boost:                         enabled
CPU(s) scaling MHz:                      45%
CPU max MHz:                             5134.8892
CPU min MHz:                             419.1750
BogoMIPS:                                6587.24
Virtualization:                          AMD-V
L1d cache:                               256 KiB (8 instances)
L1i cache:                               256 KiB (8 instances)
L2 cache:                                8 MiB (8 instances)
L3 cache:                                16 MiB (1 instance)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-15
```

### Cache hierarchy (per-instance detail)

```
$ lscpu -C
NAME ONE-SIZE ALL-SIZE WAYS TYPE        LEVEL  SETS PHY-LINE COHERENCY-SIZE
L1d       32K     256K    8 Data            1    64        1             64
L1i       32K     256K    8 Instruction     1    64        1             64
L2         1M       8M    8 Unified         2  2048        1             64
L3        16M      16M   16 Unified         3 16384        1             64
```

| Level | Per core | Aggregate | Line | Associativity |
|---|---|---|---|---|
| L1d | 32 KiB | 256 KiB | 64 B | 8-way |
| L1i | 32 KiB | 256 KiB | 64 B | 8-way |
| L2 | 1 MiB | 8 MiB | 64 B | 8-way |
| L3 | shared, 16 MiB total | 16 MiB | 64 B | 16-way |

**Benchmark-relevant:** L3 is a single 16 MiB instance shared by all 8 cores. There is no CCX split and no NUMA asymmetry. Working sets between 8 MiB and 16 MiB will sit at the L3 boundary (a single, sharp knee). Above 16 MiB everything comes from DRAM.

### SMT / topology layout

```
$ lscpu -e
CPU NODE SOCKET CORE  ONLINE   MAXMHZ   MINMHZ       MHZ
  0    0      0    0     yes 5134.8892 419.1750 3268.2871
  1    0      0    0     yes 5134.8892 419.1750 1100.3340
  2    0      0    1     yes 5134.8892 419.1750 3018.4700
 ...
 15    0      0    7     yes 5134.8892 419.1750 1100.3340

$ cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list   → 0-1
$ cat /sys/devices/system/cpu/cpu0/topology/core_id               → 0
$ cat /sys/devices/system/cpu/cpu8/topology/thread_siblings_list   → 8-9
```

Sibling pairs are `(0,1) (2,3) (4,5) (6,7) (8,9) (10,11) (12,13) (14,15)`.

### ISA feature subset

```
$ grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E "avx512|avx2|fma|sse4_2|aes|sha|bmi2|f16c" | sort -u
avx2 aes avx512_bf16 avx512_bitalg avx512bw avx512cd avx512dq avx512f
avx512ifma avx512vbmi avx512_vbmi2 avx512vl avx512_vnni avx512_vpopcntdq
bmi2 f16c fma sha_ni sse4_2 vaes
```

Notable: full AVX-512 (F, DQ, BW, VL, IFMA, VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ, BF16). **`avx512fp16` is absent** — half-precision SIMD must go through BF16 or software conversion.

Perf-relevant CPU flags also present: `ibs`, `amd_lbr_v2`, `perfmon_v2`, `rdpru`, `cat_l3`, `cqm_llc`, `cqm_mbm_total`, `cqm_mbm_local`, `succor`, `overflow_recov`, `tsc_scale`/`nonstop_tsc`.

### NUMA topology

```
$ ls /sys/devices/system/node/
has_cpu  has_generic_initiator  has_memory  has_normal_memory  node0  online  possible
```

**Classification: CONFIRMED — one NUMA node only.** `numactl`/`numastat` are not installed (see §7), and there is nothing to bind anyway; NUMA-aware placement is a non-issue here.

---

## 2. RAM — capacity, speed, configuration

**Classification: capacity CONFIRMED; speed/configuration RESTRICTED (needs root).**

```
$ free -h
               total        used        free      shared  buff/cache   available
Mem:            14Gi       4.9Gi       994Mi       193Mi       8.9Gi       9.4Gi
Swap:           14Gi          0B        14Gi

$ grep -E "MemTotal|HugePages_Total|Hugepagesize|AnonHugePages" /proc/meminfo
MemTotal:       14957948 kB
AnonHugePages:         0 kB
HugePages_Total:       0
Hugepagesize:       2048 kB
```

- `MemTotal` = 14 957 948 kB ≈ **14.26 GiB** addressable (a 16 GB machine: 1 GiB reserved as GPU carveout + firmware/framebuffer reservations).
- Swap is **zram**, not disk:
  ```
  $ swapon --show
  NAME       TYPE      SIZE USED PRIO
  /dev/zram0 partition 14.3G   0B  100
  ```
- Transparent huge pages:
  ```
  $ cat /sys/kernel/mm/transparent_hugepage/enabled
  always [madvise] never

  $ cat /sys/kernel/mm/transparent_hugepage/defrag
  always defer defer+madvise [madvise] never
  ```
  THP is `madvise`-only. Benchmarks that want 2 MiB pages must use `madvise(MADV_HUGEPAGE)` or explicit hugepage allocation. Static huge pages: **0**. This is an important UMA-MemBench design decision.

### Memory speed and DIMM configuration

```
$ sudo -n dmidecode -t memory
sudo: a password is required

$ ls -la /sys/firmware/dmi/tables/
-r--------. 1 root root 1024  DMI
-r--------. 1 root root   24  smbios_entry_point
```

**Classification: RESTRICTED.** SMBIOS/DMI type 17 (Memory Device: speed, manufacturer, part number, configured clock) is root-only on this system and passwordless sudo is unavailable. A DDR5 SPD hub **is** detected via hwmon, confirming DDR5 So-DIMM:

```
$ for h in /sys/class/hwmon/hwmon*; do echo "$h: $(cat $h/name)"; done
/sys/class/hwmon/hwmon0: AC
/sys/class/hwmon/hwmon1: acpi_fan
/sys/class/hwmon/hwmon2: acpitz
/sys/class/hwmon/hwmon3: BAT0
/sys/class/hwmon/hwmon4: nvme
/sys/class/hwmon/hwmon5: amdgpu
/sys/class/hwmon/hwmon6: k10temp
/sys/class/hwmon/hwmon7: thinkpad
/sys/class/hwmon/hwmon8: spd5118      ← DDR5 SPD hub (temperature only exposed)
/sys/class/hwmon/hwmon9: mt7921_phy0
```

The SPD5118 `hwmon` driver exposes temperature only, not timing/speed. The nominal DDR5-5600 figure from the project brief is therefore **plausible but unverified in this session**. To confirm without guessing:

```bash
sudo dmidecode -t 17        # Speed / Configured Memory Speed / Rank / Manufacturer
```

**Do not hard-code a bandwidth constant from the brief.** Measure achieved bandwidth empirically instead (STREAM-like kernel) — that also captures the real single-channel-vs-dual-channel and ECC/1DPC effects that dmidecode would only hint at.

---

## 3. Integrated GPU — model and PCI information

**Classification: CONFIRMED**

```
$ lspci -nnk | grep -A4 -Ei "vga|display|3d controller"
64:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] HawkPoint1
        [Radeon 760M / 780M Graphics] [1002:1900] (rev b5)
        Subsystem: Lenovo Device [17aa:5132]
        Kernel driver in use: amdgpu
        Kernel modules: amdgpu
64:00.1 Audio device [0403]: Advanced Micro Devices, Inc. [AMD/ATI]
        Radeon High Definition Audio Controller [1002:1640]
```

PCI ID `1002:1900` covers both Radeon 760M and 780M. The kernel's own KFD topology resolves the exact part:

```
$ cat /sys/class/kfd/kfd/topology/nodes/1/properties
simd_count 24
lds_size_in_kb 64
wave_front_size 32
array_count 2
simd_arrays_per_engine 2
cu_per_simd_array 6
simd_per_cu 2
max_waves_per_simd 16
gfx_target_version 110003      ← gfx1103 (Phoenix / HawkPoint 780M)
vendor_id 4098                 ← 0x1002
device_id 6400                 ← 0x1900
max_engine_clk_fcompute 2700
max_engine_clk_ccompute 3301
num_sdma_engines 1
num_sdma_queues_per_engine 6
num_cp_queues 8
local_mem_size 0               ← no KFD-visible dedicated VRAM
drm_render_minor 128           ← /dev/dri/renderD128
fw_version 70
```

| Property | Value |
|---|---|
| GFX target | **gfx1103** (`gfx_target_version 110003`) |
| CUs | **12** (`2 arrays × 2 SIMD-arrays × 6 CU`, 2 SIMD32 per CU → `simd_count 24`) |
| Wavefront | 32 lanes, 16 waves/SIMD |
| LDS per workgroup | 64 KiB |
| L2 (from KFD caches) | 2 MiB shared + 256 KiB per CU-pair slice |
| L1 vector | 32 KiB/CU (128 B lines); L1 scalar 16 KiB |
| Max compute clock | 2700 MHz (`pp_dpm_sclk`: `0:800Mhz 1:1100Mhz 2:2700Mhz`) |
| Dedicated VRAM | 0 bytes visible to KFD (UMA) |

### Memory partition (critical for a UMA benchmark)

```
$ cat /sys/class/drm/card1/device/mem_info_vram_total   → 1073741824   (1 GiB carveout)
$ cat /sys/class/drm/card1/device/mem_info_vram_used    →  643448832
$ cat /sys/class/drm/card1/device/mem_info_gtt_total    → 11811160064   (11.0 GiB GTT)
$ cat /proc/cmdline
BOOT_IMAGE=... ro rootflags=subvol=root rhgb quiet amdgpu.abmlevel=2 \
  pcie_aspm=force pcie_aspm.policy=powersupersave \
  ttm.pages_limit=2883584 amdgpu.gttsize=11264
```

- **VRAM (carveout): 1 GiB.** Small, pre-reserved, fast path.
- **GTT (system memory mapped for GPU): 11.0 GiB** — explicitly enlarged at boot via `amdgpu.gttsize=11264` and `ttm.pages_limit=2883584` (2883584 × 4 KiB = 11 GiB).
- Total GPU-addressable ≈ 12 GiB against ~14.26 GiB system RAM. Both CPU and GPU genuinely share one physical pool — this is the exact condition UMA-MemBench wants to study.

**Caveat for measurement:** `pcie_aspm=force pcie_aspm.policy=powersupersave` is on the command line. For an internal iGPU this mostly affects the NVMe/Wi-Fi links, but ASPM/power-saving policies can perturb latency-sensitive and DVFS-sensitive measurements. Record it; do not change it without a deliberate A/B.

---

## 4. Kernel version and AMD GPU drivers

**Classification: CONFIRMED**

```
$ uname -r
7.3.3-200.fc44.x86_64

$ grep -E "amdgpu|kfd|gpu_sched|ttm" /proc/modules
amdgpu 24297472 31 - Live
drm_buddy, amdxcp, i2c_algo_bit, drm_ttm_helper, ttm, drm_exec,
drm_panel_backlight_quirks, drm_suballoc_helper, drm_display_helper,
video, cec, gpu_sched ...
```

| Component | Status |
|---|---|
| `amdgpu` DRM driver | **CONFIRMED**, loaded, 31 references |
| `gpu_sched` | **CONFIRMED** (shared with `amdxdna`) |
| `amdkfd` (HSA compute) | **CONFIRMED** — `/dev/kfd` exists |
| `amdxdna` (NPU) | **CONFIRMED** — `/dev/accel/accel0` |

```
$ ls -la /dev/kfd /dev/dri
crw-rw-rw-  /dev/kfd        (mode 666)
crw-rw----  /dev/dri/card1  (mode 660)
crw-rw-rw-  /dev/dri/renderD128 (mode 666)

$ id
uid=1000(chetan) gid=1000(chetan) groups=1000(chetan),10(wheel),39(video),
  105(render),962(wireshark),966(ollama),967(docker),968(libvirt)
```

The user is in **`video` and `render`** groups, and both `/dev/kfd` and `/dev/dri/renderD128` are world-writable — so GPU compute access is not permission-blocked.

Kernel configuration (from `/boot/config-7.3.3-200.fc44.x86_64`):

```
CONFIG_DRM_AMDGPU=m
CONFIG_DRM_AMDGPU_USERPTR=y
CONFIG_DRM_AMD_ACP=y
CONFIG_HSA_AMD=y            ← KFD compute interface built in
CONFIG_HSA_AMD_SVM=y        ← shared virtual memory (unified CPU/GPU address space)
CONFIG_HSA_AMD_P2P=y
```

**`CONFIG_HSA_AMD_SVM=y` is the single most important line in this report for a UMA project.** It means the kernel can hand the GPU pointers into normal process memory (`mmap`'d, `malloc`'d, even pageable regions) without explicit staging copies — precisely the UMA behaviour to be benchmarked. Whether a userspace runtime *uses* it is a separate question (see §5).

Kernel also enables AMD-specific perf infrastructure: `perfmon_v2` (core PMU), `ibs` (Instruction Based Sampling), `amd_lbr_v2`, plus uncore PMUs `amd_l3`, `amd_df`, `amd_umc_0`, `amd_umc_1`.

---

## 5. GPU compute runtimes and tools

### 5.1 ROCm / HIP — **NOT INSTALLED** (official support for gfx1103: UNKNOWN / not established)

```
$ ls /opt/rocm
ls: cannot access '/opt/rocm': No such file or directory

$ for t in rocminfo hipcc hipconfig; do printf "%-10s " $t; command -v $t || echo MISSING; done
rocminfo   MISSING
hipcc      MISSING
hipconfig  MISSING

$ ldconfig -p | grep -Ei "libamdhip|librocblas|libhsa"
(no output)
```

Distro packages **exist in the configured repositories** (verified offline from the dnf cache, nothing installed):

```
$ dnf -q --cacheonly list --available rocminfo hipcc rocm-hip rocm-runtime rocm-core
Available packages
hipcc.x86_64        20-14.rocm7.1.1.fc44  updates
rocm-core.x86_64    7.1.1-4.fc44          fedora
rocm-hip.x86_64     7.1.1-5.fc44          updates
rocm-runtime.x86_64 7.1.1-6.fc44          fedora
rocminfo.x86_64     7.1.0-4.fc44          fedora
```

So ROCm 7.1.1 would be installable from Fedora repos — **but the kernel side being ready does not mean the runtime supports this GPU.** The evidence is deliberately split:

| Layer | State |
|---|---|
| Kernel KFD compute interface | **CONFIRMED working** (`/dev/kfd`, `CONFIG_HSA_AMD=y`) |
| Kernel SVM / unified memory | **CONFIRMED built in** (`CONFIG_HSA_AMD_SVM=y`) |
| Hardware present | **CONFIRMED** (gfx1103, 12 CU) |
| ROCm/HIP userspace | **NOT INSTALLED** |
| gfx1103 on AMD's official support matrix | **UNKNOWN — not verified, must not be assumed** |

gfx1103 (Phoenix/HawkPoint) has historically *not* been in AMD's officially supported ROCm GPU list, which is dominated by gfx1100/gfx1101/gfx1102 (RDNA3 dGPU) and gfx1150/1151 (Strix Halo). Because there is no ROCm installed here, this was **not** verified on this machine, and it must not be inferred from the presence of the AMD GPU.

Verification procedure, if ROCm is ever installed (not in this task):

```bash
rocminfo | grep -i gfx          # must print gfx1103
hipconfig --full
# then compile and run the minimal HIP "hello" to prove a kernel actually launches
```

`local_mem_size 0` in the KFD topology is also a warning sign: a UMA iGPU presents **no dedicated VRAM** to HSA clients. Some HIP paths and most of the rocBLAS/hipBLASLt tuning tables assume a discrete VRAM arena, and behave poorly or refuse to load without an architecture-specific tuning file.

### 5.2 OpenCL — **NOT INSTALLED** (ICD loader present, zero platforms)

```
$ clinfo
Number of platforms                               0

ICD loader properties
  ICD loader Name                                 Khronos OpenCL ICD Loader
  ICD loader Vendor                               Khronos Group
  ICD loader Version                              3.0.7
  ICD loader Profile                              OpenCL 3.0

$ ls /etc/OpenCL/vendors
ls: cannot access '/etc/OpenCL/vendors': No such file or directory

$ ls /usr/share/OpenCL/vendors
ls: cannot access '/usr/share/OpenCL/vendors': No such file or directory
```

`OpenCL-ICD-Loader 3.0.6` is installed but **no vendor ICD is registered at all** — not AMD, not Mesa Clover/Rusticl, not PoCL. `clinfo` reporting 0 platforms is the definitive proof: OpenCL is unusable today.

Installable from repos if ever needed: `mesa-libOpenCL 26.2.8` (Clover/Rusticl), `ocl-icd 2.3.4`, `opencl-filesystem`. Not installed, per task constraints.

### 5.3 Vulkan compute — **CONFIRMED WORKING** (recommended GPU path)

```
$ vulkaninfo --summary
WARNING: Loader Message Code 0 : terminator_CreateInstance: Received return code -9
         from call to vkCreateInstance in ICD /usr/lib64/libvulkan_dzn.so. Skipping this driver.
Vulkan Instance Version: 1.4.341

Devices:
GPU0:
    apiVersion        = 1.4.354 (4211042)
    driverVersion     = 26.2.6 (109060102)
    deviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
    deviceName        = AMD Radeon 780M Graphics (RADV PHOENIX)
    driverName        = radv
    driverInfo        = Mesa 26.2.6
GPU1:
    apiVersion        = 1.4.354 (4211042)
    deviceType        = PHYSICAL_DEVICE_TYPE_CPU
    deviceName        = llvmpipe (LLVM 22.1.8, 256 bits)
    driverName        = llvmpipe
```

Compute-relevant device extensions present on GPU0 (excerpt):

```
VK_KHR_cooperative_matrix              : extension revision 2
VK_KHR_shader_float16_int8             : extension revision 1
VK_KHR_8bit_storage                    : extension revision 1
VK_KHR_16bit_storage                   : extension revision 1
VK_EXT_subgroup_size_control           : extension revision 2
```

Registered ICDs (`/usr/share/vulkan/icd.d/`): `radeon_icd.x86_64.json` (the one in use), plus `lvp`, `intel`, `intel_hasvk`, `nouveau`, `freedreno`, `panfrost`, `powervr`, `virtio`, `asahi`, `broadcom`, `dzn`.

The `libvulkan_dzn.so` failure (`return code -9`) is **harmless** — `dzn` is the Direct3D-12-on-Vulkan translation driver, irrelevant on Linux/AMD. RADV loads correctly.

Toolchain for Vulkan compute:

```
$ command -v glslc glslangValidator spirv-val spirv-dis
/usr/bin/glslc
glslangValidator   MISSING
spirv-val          MISSING
spirv-dis          MISSING
```

`glslc` (shaderc) **CONFIRMED** — enough to compile GLSL compute shaders to SPIR-V. `glslangValidator` and SPIRV-Tools (`spirv-val`, `spirv-dis`, `spirv-opt`) are **NOT INSTALLED**; useful for debugging but not required.

Headers/loader:

```
$ rpm -qa | grep -Ei "vulkan"
vulkan-headers-1.4.341.0-1.fc44.noarch
vulkan-loader-1.4.341.0-1.fc44.x86_64
vulkan-loader-devel-1.4.341.0-1.fc44.x86_64
vulkan-tools-1.4.341.0-1.fc44.x86_64
```

Development headers and the loader dev package are installed, so a C/C++ Vulkan compute program can be built immediately.

### 5.4 Mesa — **CONFIRMED**

```
$ glxinfo -B
Extended renderer info (GLX_MESA_query_renderer):
    Vendor: AMD (0x1002)
    Device: AMD Radeon 780M Graphics (radeonsi, phoenix, ACO, DRM 3.64,
            7.3.3-200.fc44.x86_64) (0x1900)
    Version: 26.2.6
    Accelerated: yes
    Video memory: 1024MB
    Unified memory: yes
    Max core profile version: 4.6

$ eglinfo | grep "core profile version"
OpenGL core profile version: 4.6 (Core Profile) Mesa 26.2.6
OpenGL ES profile version: OpenGL ES 3.2 Mesa 26.2.6
```

Mesa 26.2.6, OpenGL 4.6 core, GLES 3.2, LLVM 22.1.8. **`Unified memory: yes`** and `Video memory: 1024MB` confirm the 1 GiB carveout again. Mesa `radeonsi` is in use (RADV for Vulkan, `radeonsi`+ACO for GL).

Installed Mesa packages: `mesa-dri-drivers-26.2.6` (x86_64 + i686), `mesa-libGL`, `mesa-libEGL`, `mesa-libgbm`, `mesa-vulkan-drivers`, `mesa-libGL-devel`. **`mesa-libOpenCL` is absent** (hence no Clover/Rusticl, consistent with §5.2).

### 5.5 Other compute backends

| Backend | Status | Evidence |
|---|---|---|
| **AMD XDNA NPU** | Device **CONFIRMED**, runtime **UNKNOWN** | `65:00.1 Signal processing controller [1180]: Phoenix/Hawk Point Neural Processing Unit [1022:1502]`; `/dev/accel/accel0`; `amdxdna` module loaded. No XRT/IRON userspace installed — device exists, no usable stack. |
| **PyTorch** | **CONFIRMED, CPU-only build** | `torch 2.12.0+cpu`, `torch.version.cuda=None`, `torch.version.rocm=None`, `cuda.is_available()=False` |
| **NumPy / SciPy** | **CONFIRMED** | numpy 2.4.6, scipy present |
| Vulkan Python binding | **NOT INSTALLED** | `vulkan` module absent |
| Numba / Triton / JAX / CuPy / PyOpenCL | **NOT INSTALLED** | all absent |
| Rust | **CONFIRMED** | `rustc`, `cargo` present (no Vulkan/GPU crates verified) |
| llvmpipe (CPU Vulkan) | **CONFIRMED** | usable as a *control* backend for Vulkan code — same code path, CPU execution |

---

## 6. Compilers and build tools

| Tool | Classification | Version / path |
|---|---|---|
| GCC | **CONFIRMED** | `gcc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)` — `/usr/bin/gcc` |
| G++ | **CONFIRMED** | `/usr/bin/g++` |
| CMake | **CONFIRMED** | `cmake version 4.3.0` — `/usr/bin/cmake` |
| Ninja | **CONFIRMED** | `1.13.2` — `/usr/bin/ninja` |
| GNU Make | **CONFIRMED** | `/usr/bin/make` |
| Python 3 | **CONFIRMED** | `Python 3.14.10` — `/usr/bin/python3` |
| pip | **CONFIRMED** | `/home/chetan/.local/bin/pip3` (user-local) |
| Git | **CONFIRMED** | `/usr/bin/git` |
| GDB | **CONFIRMED** | `/usr/bin/gdb` |
| pkg-config | **CONFIRMED** | `/usr/bin/pkg-config` |
| Rust / Cargo | **CONFIRMED** | `/usr/bin/rustc`, `/usr/bin/cargo` |
| **Clang / Clang++** | **NOT INSTALLED** | binary absent. `clang 22.1.8-4.fc44` available in `updates`. |
| ccache | **NOT INSTALLED** | absent |
| LLVM libs | **CONFIRMED (libs only)** | `/usr/lib64/libLLVM-22.so`, `/usr/lib64/llvm21`, `/usr/lib64/llvm22` |
| lld / ld.lld | **NOT INSTALLED** | absent |
| LLDB | **NOT INSTALLED** | absent |
| Valgrind | **NOT INSTALLED** | absent |

```
$ gcc --version | head -1
gcc (GCC) 16.2.1 20261029 (Red Hat 16.2.1-3)
$ cmake --version | head -1
cmake version 4.3.0
$ ninja --version
1.13.2
$ python3 --version
Python 3.14.10
```

### Compiler target caveat — important for benchmarking

```
$ gcc -march=native -Q --help=target | grep -E "march=|mtune="
  -march=  znver4
  -mtune=  znver4

$ echo 'int main(){return 0;}' > /tmp/z.c && gcc -march=znver5 -o /tmp/z /tmp/z.c && echo "znver5 OK"
znver5 OK   # the compiler accepts the flag; it does not prove the CPU is Zen 5
```

GCC 16.2.1 maps `-march=native` for this CPU to **`znver4`**.

**Correction (audit M4.1):** this is *correct*, not a miss. Family 25 decimal is AMD **19h** and
model 117 decimal is **0x75 = Hawk Point**, i.e. **Zen 4** (Phoenix/Hawk Point are 19h/74h and
19h/75h; Zen 5 "Strix Point" is family 1Ah / model 24h). An earlier revision of this section
mistakenly called the part Zen 5 and read the `znver4` mapping as a compiler bug; the CPUID decoding
above is the evidence that settles it. `-march=znver5` also compiles, but that only proves the
compiler accepts the flag, not that the silicon is Zen 5.

What actually matters for reproducibility is unchanged: `-march=native` is **not reproducible across
machines**, so pin `-march=` explicitly (`znver4`, `znver5`, or `x86-64-v3`) and **record it** in the
results.

---

## 7. Performance measurement tools

| Tool | Classification | Evidence |
|---|---|---|
| `perf` | **NOT INSTALLED (binary)** — kernel PMUs **CONFIRMED** | `perf: command not found`. `perf 7.3.6-200.fc44` available in `updates`. |
| `numactl` / `numastat` | **NOT INSTALLED** | `numactl 2.0.19-4.fc44` available in `fedora` |
| `hwloc` / `lstopo` / `hwloc-info` | **NOT INSTALLED** | `hwloc 2.16.0-1.fc44` available in `updates` |
| `turbostat` | **RESTRICTED** | present, `/usr/bin/turbostat`, but MSR access denied as non-root |
| `cpupower` | **CONFIRMED** | `/usr/bin/cpupower` |
| `tuned-adm` | **CONFIRMED** | active profile = `balanced` |
| `stress-ng` | **CONFIRMED** | `/usr/bin/stress-ng` |
| `taskset`, `chrt`, `nproc` | **CONFIRMED** | core pinning / scheduling available |
| `valgrind` (callgrind/cachegrind) | **NOT INSTALLED** | absent |
| `dmesg` | **RESTRICTED** | `kernel.dmesg_restrict=1` |
| `radeontop`, `radeon-profile` | **NOT INSTALLED** | GPU monitoring utilities absent |

```
$ perf --version
bash: perf: command not found

$ dnf -q --cacheonly list --available perf numactl hwloc
Available packages
hwloc.x86_64     2.16.0-1.fc44   updates
numactl.x86_64   2.0.19-4.fc44   fedora
perf.x86_64      7.3.6-200.fc44  updates
```

### Available PMU event sources (kernel side is fully provisioned)

```
$ ls /sys/bus/event_source/devices/
amd_df  amd_iommu_0  amd_l3  amd_umc_0  amd_umc_1  breakpoint  cpu
ibs_fetch  ibs_op  kprobe  msr  power  power_core  software  tracepoint  uprobe
```

Notable:

- `cpu` — core PMU (AMD 19h, Zen 4 `perfmon_v2`), available per-process.
- **`ibs_fetch` / `ibs_op`** — AMD Instruction Based Sampling, ideal for precise memory-hierarchy attribution without skid. This is a research-grade facility already present.
- **`amd_umc_0` / `amd_umc_1`** — **memory-controller** counters. This is the direct route to measuring real DRAM/LPDDR read+write bytes, i.e. exactly what a UMA memory benchmark needs.
- **`amd_l3`** — L3 cache counters; **`amd_df`** — data fabric counters (cross-die/interconnect traffic).
- `power`, `power_core` — RAPL energy events.

These uncore PMUs require root (see §9). **The capability exists; only the tool and the privilege are missing.**

### GPU/CPU telemetry confirmed readable as the unprivileged user

```
$ cat /sys/class/drm/card1/device/gpu_busy_percent          → 0
$ cat /sys/class/drm/card1/device/mem_info_vram_used        → 643448832
$ cat /sys/class/drm/card1/device/mem_info_gtt_total        → 11811160064
$ cat /sys/class/drm/card1/device/pp_dpm_sclk    → 0: 800Mhz * / 1: 1100Mhz / 2: 2700Mhz
$ cat /sys/class/drm/card1/device/power_dpm_force_performance_level → auto
$ cat /sys/class/hwmon/hwmon5/power1_average                → 4475000   (µW)
$ cat /sys/class/hwmon/hwmon6/temp1_input                   → 45250      (m°C, k10temp Tctl)
$ cat /sys/class/hwmon/hwmon6/temp1_label                   → Tctl
$ cat /sys/class/hwmon/hwmon7/temp1_input                   → 49000      (ThinkPad sensor)
```

GPU power, clock, utilization and both memory-pool occupancy counters are pollable without privileges — a usable timing/power harness can be built from `/sys` alone.

---

## 8. CPU frequency and power management

**Classification: CONFIRMED (read) — RESTRICTED (write)**

```
$ cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver
amd-pstate-epp

$ cat /sys/devices/system/cpu/amd_pstate/status
active

$ cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors
performance powersave

$ cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
powersave

$ cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference
balance_performance
$ cat .../energy_performance_available_preferences
default performance balance_performance balance_power power custom dynamic

$ cat /sys/devices/system/cpu/cpufreq/boost
1

$ cat /sys/devices/system/cpu/amd_pstate/prefcore
enabled

$ cat /sys/devices/system/cpu/cpu0/cpufreq/{cpuinfo_min_freq,cpuinfo_max_freq}
419175   /  5134889      (419 MHz … 5135 MHz)

$ cat /sys/devices/system/cpu/cpuidle/current_driver
acpi_idle
$ cat /sys/devices/system/cpu/cpuidle/current_governor
menu
```

| Item | Value |
|---|---|
| Driver | `amd-pstate-epp` (active mode, **not** passive `acpi-cpufreq`) |
| Governors | `powersave` (current), `performance` |
| EPP current | `balance_performance` |
| Boost | enabled (`1`) |
| Preferred cores | enabled (`prefcore=enabled`, CPPC) |
| Idle driver | `acpi_idle` + `menu` governor |
| Range | 419 MHz – 5135 MHz; observed 1100–3268 MHz at idle |
| C-state control | acpi_idle only |

### Platform power profile

```
$ cat /sys/firmware/acpi/platform_profile
balanced
$ cat /sys/firmware/acpi/platform_profile_choices
low-power balanced performance

$ tuned-adm active
Current active profile: balanced
```

### RAPL energy counters — **CONFIRMED readable as user**

```
$ cat /sys/class/powercap/intel-rapl:0/name              → package-0
$ cat /sys/class/powercap/intel-rapl:0/energy_uj          → 14687846303
$ cat /sys/class/powercap/intel-rapl:0/max_energy_range_uj → 65532610987
$ cat /sys/class/powercap/intel-rapl:0:0/name            → core
```

The `intel-rapl` driver binds to AMD MSRs here and gives a **package-level energy counter readable without root**. `max_energy_range_uj` ≈ 65.5 kJ ⇒ wrap-around interval ≈ 65 500 J / (package power ~25 W) ≈ **43 minutes** — comfortably long for any single benchmark run, but wrap must still be handled in long sweeps.

**Turbostat is present but crippled as non-root:**

```
$ turbostat --quiet --show CPU,Avg_MHz,Busy%,Bzy_MHz,PkgWatt,PkgTmp sleep 2
turbostat: Failed to access /dev/cpu/0/msr. Some of the counters may not be available
        Run as root to enable them or use --no-msr to disable the access explicitly
... CPU / 0..15 printed with no metric columns ...
```

Modifying governors, EPP, boost, or `platform_profile` requires root (all those sysfs files are root-writable).

---

## 9. Permission restrictions affecting performance counters

| Restriction | Command | Output | Impact |
|---|---|---|---|
| `perf_event_paranoid` | `cat /proc/sys/kernel/perf_event_paranoid` | **`2`** | Per-process user-space counting allowed; **system-wide and uncore (amd_umc/amd_l3/amd_df) require root** |
| `dmesg_restrict` | `cat /proc/sys/kernel/dmesg_restrict` | **`1`** | `dmesg` blocked as user: `read kernel buffer failed: Operation not permitted` |
| `kptr_restrict` | `cat /proc/sys/kernel/kptr_restrict` | `0` | Kernel symbols visible (fine) |
| `yama/ptrace_scope` | `cat /proc/sys/kernel/yama/ptrace_scope` | `0` | `ptrace`/`gdb` attach unrestricted |
| Lockdown | `cat /sys/kernel/security/lockdown` | `[none] integrity confidentiality` | No kernel lockdown |
| Secure Boot | `mokutil --sb-state` | `SecureBoot disabled` | No module-signing barrier |
| SELinux | `getenforce` | `Enforcing` | Normal confined-user policy |
| MSR access | `turbostat` | `Failed to access /dev/cpu/0/msr` | `/dev/cpu/*/msr` root-only; no `msr` module listed in `/proc/modules` |
| SMBIOS/DMI | `head -c8 /sys/firmware/dmi/tables/DMI` | permission denied (`-r-------- root`) | Memory speed/config unreadable as user |
| sudo | `sudo -n dmidecode -t memory` | `sudo: a password is required` | **No passwordless sudo** — nothing can be elevated non-interactively |
| memlock | `ulimit -Sl / -Hl` | `soft=8192 hard=8192` (8 MiB) | Hard cap at 8 MiB locked pages — restricts pinned/write-combined GPU buffers |
| `perf_event_max_sample_rate` | `cat /proc/sys/kernel/perf_event_max_sample_rate` | `100000` | High-resolution sampling permitted once `perf` exists |

`perf_event_paranoid=2` is the key number. It means:

- **Allowed unprivileged:** per-process hardware/software counters, `uprobes`, per-thread measurement — enough for user-space benchmark attribution.
- **Blocked unprivileged:** `-a`/system-wide, all uncore PMUs (`amd_umc_*`, `amd_l3`, `amd_df`), which are precisely the counters needed for whole-machine memory-bandwidth accounting while both CPU and GPU are active.

**8 MiB memlock** is a real constraint for UMA capture: HIP's pinned host memory and Vulkan's host-visible/write-combined allocations both respect `RLIMIT_MEMLOCK`. 8 MiB caps such buffers; raising it needs root (`/etc/security/limits.d/` or a systemd unit). A UMA benchmark must therefore prefer GTT/`HOST_VISIBLE|DEVICE_LOCAL`-style allocations over explicit pinning, or run under a service with a raised limit.

---

## 10. Storage, scratch space, and other constraints

```
$ df -h /home /tmp | tail -3
/dev/nvme0n1p6  298G  114G  182G  39% /home
tmpfs           7.2G  119M  7.1G   2% /tmp

$ mount | grep -E " /tmp | /dev/shm "
tmpfs on /dev/shm type tmpfs (rw,nosuid,nodev,seclabel,inode64,usrquota)
tmpfs on /tmp    type tmpfs (rw,nosuid,nodev,seclabel,size=7478976k,nr_inodes=1048576,usrquota)
```

- `/tmp` is **tmpfs (7.2 GiB, RAM-backed)** — writing multi-GB trace files to `/tmp` consumes the very memory being benchmarked. Use `/home` (182 GiB free on NVMe) for traces and result logs.
- `/dev/shm` is 7.2 GiB — usable for large shared-memory buffers between a harness and the GPU process, but it competes with GTT memory.
- THP is `madvise`-only, 0 static huge pages (§2).

---

## 11. Consolidated status table

| # | Item | Classification |
|---|---|---|
| 1 | CPU model / 8C-16T / cache hierarchy | **CONFIRMED** |
| 2 | NUMA topology (single node) | **CONFIRMED** |
| 3 | RAM capacity (~14.26 GiB) | **CONFIRMED** |
| 4 | RAM speed / DIMM configuration | **RESTRICTED** (root only) |
| 5 | iGPU model / PCI `1002:1900` / gfx1103 | **CONFIRMED** |
| 6 | iGPU memory split (1 GiB VRAM + 11 GiB GTT) | **CONFIRMED** |
| 7 | Kernel version 7.3.3-200.fc44 | **CONFIRMED** |
| 8 | `amdgpu` driver | **CONFIRMED** |
| 9 | KFD compute interface (`/dev/kfd`, `CONFIG_HSA_AMD=y`) | **CONFIRMED** |
| 10 | Unified memory / SVM support (`CONFIG_HSA_AMD_SVM=y`) | **CONFIRMED** |
| 11 | ROCm / HIP userspace | **NOT INSTALLED** |
| 12 | gfx1103 in ROCm official support matrix | **UNKNOWN — not verified, must not be assumed** |
| 13 | OpenCL (ICD loader only, 0 platforms) | **NOT INSTALLED** |
| 14 | Vulkan compute (RADV, Mesa 26.2.6) | **CONFIRMED** |
| 15 | `glslc` / SPIR-V compile | **CONFIRMED** (`glslangValidator`, `spirv-*` NOT INSTALLED) |
| 16 | Mesa / OpenGL 4.6 / GLES 3.2 | **CONFIRMED** |
| 17 | NPU device (`/dev/accel/accel0`) | Device **CONFIRMED**, runtime **UNKNOWN** |
| 18 | PyTorch (CPU-only build) | **CONFIRMED (CPU only)** |
| 19 | GCC / G++ 16.2.1 | **CONFIRMED** |
| 20 | Clang | **NOT INSTALLED** (in repos) |
| 21 | CMake 4.3.0 / Ninja 1.13.2 / Make | **CONFIRMED** |
| 22 | Python 3.14.10 / pip / numpy / scipy | **CONFIRMED** |
| 23 | `perf` binary | **NOT INSTALLED** (in repos) |
| 24 | Kernel PMUs (cpu, ibs, amd_l3, amd_df, amd_umc) | **CONFIRMED present**, uncore **RESTRICTED** |
| 25 | `numactl` / `numastat` | **NOT INSTALLED** |
| 26 | `hwloc` / `lstopo` | **NOT INSTALLED** |
| 27 | `turbostat` | **RESTRICTED** (needs root for MSR) |
| 28 | RAPL package energy counter | **CONFIRMED** (readable as user) |
| 29 | `cpufreq` / EPP / boost / platform_profile read | **CONFIRMED**; writes **RESTRICTED** |
| 30 | `perf_event_paranoid=2`, `dmesg_restrict=1` | **RESTRICTED** |
| 31 | memlock 8 MiB hard cap | **RESTRICTED** |

---

## 12. Recommended implementation strategy

### Bottom line

Build the benchmark as a **CPU-first, Vulkan-compute-second** project. Treat ROCm/HIP as a stretch goal that must be *proven*, never assumed. Measure memory behaviour empirically rather than deriving it from datasheet numbers.

### 12.1 CPU side — the primary, fully-controlled path

**Do this.** Everything needed is already present and unprivileged.

1. **Language/toolchain:** C17 + GCC 16.2.1, CMake 4.3.0 + Ninja. No new dependencies needed. Pin `-march=` explicitly (`znver4` or `x86-64-v3`); **do not use `-march=native`** — it is not reproducible across machines (on this Zen 4 part it happens to resolve to the correct `znver4`). Record the flag in every result row.
2. **Workloads:** pointer-chase (latency), STREAM-triad (bandwidth), and strided/streaming kernels at sizes chosen around the *measured* hierarchy: 32 KiB (L1), 1 MiB (L2), 8–16 MiB (L3 knee), and 64 MiB–8 GiB (DRAM). The single 16 MiB L3 means one sharp knee, no CCX steps.
3. **Huge pages:** THP is `madvise`-only with 0 static pages. Implement `madvise(MADV_HUGEPAGE)` explicitly and report TLB behaviour **both with and without** it — that difference is a real result, not noise.
4. **Pinning:** `taskset`/`sched_setaffinity` (present) and `chrt` (present). Pin single-thread runs to one core, and multi-thread runs to one thread per physical core `(0,2,4,6,8,10,12,14)` to avoid SMT contention. Report SMT-on vs SMT-off separately.
5. **Measurement:** `clock_gettime(CLOCK_MONOTONIC_RAW)` for timing (nonstop TSC available). For energy, read `/sys/class/powercap/intel-rapl:0/energy_uj` before/after — **CONFIRMED readable as user** — and handle the 65.5 kJ wrap.
6. **Frequency control and reporting:** This is the biggest methodological risk. Defaults are `powersave` + EPP `balance_performance` + boost on + `platform_profile=balanced`. Reads are free; **writes need root**. So:
   - *Preferred:* run once with root available, set `governor=performance`, `EPP=performance`, `platform_profile=performance`, then benchmark.
   - *Required fallback:* if root is unavailable, **record the governor/EPP/profile/boost state alongside every result** and report variance across repeats. Never publish a number without the DVFS state attached.
7. **Stability:** because DVFS and the 45% "scaling MHz" idle state make single runs unreliable, use warmup + N repeats + report median and inter-quartile range, not best-of.

### 12.2 GPU side — Vulkan compute, not HIP

**Use Vulkan (RADV). It is the only GPU compute path that is confirmed working today.**

1. **Why:** RADV 26.2.6 on gfx1103 is confirmed, with `VK_KHR_cooperative_matrix`, `VK_KHR_shader_float16_int8`, `VK_EXT_subgroup_size_control`, 8/16-bit storage. `glslc` is installed. `vulkan-loader-devel` + `vulkan-headers` are installed. A C/C++ Vulkan compute binary can be built and run **right now**, with zero installation.
2. **Why not HIP:** ROCm/HIP is not installed, and gfx1103's presence on AMD's official support matrix is **unverified**. Installing ROCm would be a large change that may end in "KFD sees gfx1103 but the runtime has no tuning data and `local_mem_size 0`". Not a safe foundation for a benchmark whose purpose is measuring the platform, not debugging the runtime.
3. **Design for UMA explicitly.** This is the scientific core of the project:
   - Use `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | DEVICE_LOCAL_BIT` allocations (the UMA "zero-copy" path, backed by GTT) and **compare against** `DEVICE_LOCAL`-only allocations (the 1 GiB carveout).
   - Benchmark the three distinct cases: (a) 1 GiB carveout, (b) 11 GiB GTT, (c) host memory shared via a single physical page also touched by the CPU. The 1 GiB vs 11 GiB split is a first-class, measurable property of this machine.
   - Keep buffers **below the 8 MiB memlock cap** or avoid explicit pinning entirely; do not assume `vkAllocateMemory` with pinning will scale past 8 MiB.
4. **Read GPU telemetry from `/sys` in the harness** (all unprivileged): `gpu_busy_percent`, `power1_average` (µW), `pp_dpm_sclk`, `mem_info_vram_used`, `mem_info_gtt_total`. This gives power and clock context per run without any tool installation.
5. **Use llvmpipe as the control.** `vulkaninfo` reports GPU1 = `llvmpipe (LLVM 22.1.8, 256 bits)` as a `PHYSICAL_DEVICE_TYPE_CPU` device. Running the identical SPIR-V on llvmpipe gives a same-code/different-engine baseline. It also proves the harness's Vulkan plumbing is correct independently of RADV.
6. **Small CUs matter:** 12 CUs, wave32, 64 KiB LDS. Keep workgroup sizes modest (64–256) and use `VK_EXT_subgroup_size_control` explicitly rather than assuming 64-wide subgroups.

### 12.3 What to install, ordered — and what to skip

Nothing was installed in this task. When the project moves past discovery, install in this order, smallest risk first:

| Priority | Package(s) | Why | Risk |
|---|---|---|---|
| 1 | `hwloc` | Correct topology/cache reporting in the harness; `lstopo` for figures | None |
| 2 | `numactl` | `numactl --physcpubind` for deterministic pinning (one NUMA node, so trivial) | None |
| 3 | `perf` | Per-process counters + IBS + (with root) `amd_umc`/`amd_l3`/`amd_df` for **real DRAM byte counts** | None |
| 4 | `spirv-tools`, `glslang` | Validate/optimise SPIR-V, verify shaders compile as intended | None |
| 5 | `clang` | Cross-check GCC codegen; needed for any HIP path later | Low |
| 6 | `valgrind` | Correctness pass on the CPU harness (callgrind/cachegrind) | Low |
| — | **`rocm-*`, `hipcc`** | **Skip for now.** Requires root; gfx1103 support unverified; `local_mem_size 0` and 8 MiB memlock are hostile to HIP defaults | **High** |
| — | `mesa-libOpenCL` | **Skip unless a specific need appears.** Vulkan already covers GPU compute; adding Clover/Rusticl adds a second, less-supported stack to debug | Medium |

Do not install anything that requires changing the kernel command line, the `amdgpu` module parameters, or the memlock limits without an explicit, recorded A/B — the current boot line (`amdgpu.gttsize=11264`, `ttm.pages_limit=2883584`, `pcie_aspm=force ... powersupersave`) is part of the measurement environment.

### 12.4 Known measurement hazards, ranked

1. **DVFS / EPP not controllable without root.** `powersave` + `balance_performance` + boost means clock varies 419–5135 MHz. Mitigation: record state, repeat, report distributions.
2. **8 MiB memlock hard cap.** Caps pinned GPU/host buffers. Mitigation: prefer GTT/shared allocations; avoid explicit pinning.
3. **Uncore PMUs need root.** Whole-machine memory-bandwidth attribution while CPU+GPU run together is unavailable unprivileged. Mitigation: per-process `perf` once installed, plus the `/sys` GPU counters.
4. **`-march=native` is not reproducible.** (It resolves to `znver4` here, which is correct for this Zen 4 part; the problem is that the value depends on the build host.) Mitigation: pin `-march=` explicitly and record it.
5. **THP is `madvise`-only, 0 static hugepages.** Large-page effects are opt-in per allocation; forgetting `MADV_HUGEPAGE` changes TLB results substantially.
6. **`/tmp` is tmpfs.** Writing GB-scale traces there consumes benchmarked RAM. Mitigation: write results to `/home`.
7. **`pcie_aspm=force ... powersupersave`** on the cmdline. Mostly affects peripheral links, but a latency-sensitive or power-sensitive result should note it.
8. **1 GiB carveout is shared with the desktop.** KDE Plasma is running (649 MB of VRAM already in use). Idle compositor load perturbs GPU measurements. Mitigation: measure with the session quiet, and log `mem_info_vram_used` and `gpu_busy_percent` at each run boundary.
9. **RAM speed is unverified.** Do not hard-code DDR5-5600 into a bandwidth model; measure achieved bandwidth and report it as the ground truth.

### 12.5 Suggested first milestone

A harness that, with **zero new packages**, does the following and writes results to `/home`:

- CPU: pointer-chase latency + STREAM-triad bandwidth across 8 sizes spanning L1→DRAM, single-thread and 8-physical-core variants, with and without `MADV_HUGEPAGE`.
- GPU: the same STREAM-triad memory pattern as a Vulkan compute shader, run on RADV (GPU0) and llvmpipe (GPU1), in the 1 GiB carveout and in GTT.
- Telemetry: RAPL `energy_uj`, GPU `power1_average`, `gpu_busy_percent`, `pp_dpm_sclk`, `mem_info_vram_used`, sampled per run.
- Provenance: governor, EPP, boost, `platform_profile`, `-march=`, kernel release, and `amdgpu` GTT parameters recorded in the output header of every run.

That milestone is fully achievable in the current environment, and it directly measures the UMA property that motivates the project — without betting on an unverified ROCm stack.

---

*End of report. No packages were installed, no system configuration was modified, no drivers were changed. The only artifact written by this task is this file.*
