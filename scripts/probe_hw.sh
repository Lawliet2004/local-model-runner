#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_JSON="${PROJECT_ROOT}/configs/hardware_profile.json"
TMP_DIR="$(mktemp -d "${PROJECT_ROOT}/bench/.probe_XXXXXX" 2>/dev/null || mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir -p "${PROJECT_ROOT}/configs"

echo "[probe_hw] Probing bare-metal hardware..."

# --- 1. CPU & Topology (P-core vs E-core / Physical vs SMT) ---
CPU_MODEL="$(lscpu | awk -F: '/Model name/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
CPU_THREADS="$(nproc)"
CPU_FLAGS="$(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2 || true)"

HAS_AVX2=false;   [[ " ${CPU_FLAGS} " == *" avx2 "* ]] && HAS_AVX2=true
HAS_AVX512=false; [[ " ${CPU_FLAGS} " == *" avx512f "* ]] && HAS_AVX512=true
HAS_VNNI=false;   [[ " ${CPU_FLAGS} " == *" avx512_vnni "* || " ${CPU_FLAGS} " == *" avx_vnni "* ]] && HAS_VNNI=true
HAS_FMA=false;    [[ " ${CPU_FLAGS} " == *" fma "* ]] && HAS_FMA=true
HAS_F16C=false;   [[ " ${CPU_FLAGS} " == *" f16c "* ]] && HAS_F16C=true

# Detect hybrid Intel (P-core vs E-core via cpu_core/cpu_atom or max freq) or homogeneous physical cores
P_CORE_IDS=""
E_CORE_IDS=""
IS_HYBRID=false

if [[ -r /sys/devices/cpu_core/cpus && -r /sys/devices/cpu_atom/cpus ]]; then
    IS_HYBRID=true
    P_RAW="$(cat /sys/devices/cpu_core/cpus)"
    E_RAW="$(cat /sys/devices/cpu_atom/cpus)"
    # Pick first logical CPU per physical core inside P-core set
    P_CORE_IDS="$(python3 -c "
import subprocess
def expand(s):
    out = set()
    for part in s.strip().split(','):
        if not part: continue
        if '-' in part:
            a, b = map(int, part.split('-'))
            out.update(range(a, b+1))
        else:
            out.add(int(part))
    return out
p_set = expand('${P_RAW}')
e_set = expand('${E_RAW}')
lines = subprocess.check_output(['lscpu', '-p=CPU,CORE'], text=True).splitlines()
seen_cores = set()
p_phys = []
for l in lines:
    if l.startswith('#'): continue
    cpu, core = map(int, l.split(','))
    if cpu in p_set and core not in seen_cores:
        seen_cores.add(core)
        p_phys.append(str(cpu))
print(','.join(p_phys))
")"
    E_CORE_IDS="$(python3 -c "
def expand(s):
    out = []
    for part in s.strip().split(','):
        if not part: continue
        if '-' in part:
            a, b = map(int, part.split('-'))
            out.extend(range(a, b+1))
        else:
            out.append(int(part))
    return out
print(','.join(map(str, expand('${E_RAW}'))))
")"
else
    # Homogeneous architecture (e.g., AMD Ryzen): select 1 thread per physical core
    P_CORE_IDS="$(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!seen[$2]++ {ids = (ids ? ids "," : "") $1} END {print ids}')"
    E_CORE_IDS=""
fi

P_CORE_COUNT="$(echo "${P_CORE_IDS}" | awk -F, '{print NF}')"
echo "[probe_hw] CPU: ${CPU_MODEL} (${P_CORE_COUNT} physical/P-cores: ${P_CORE_IDS}, AVX2=${HAS_AVX2}, AVX512=${HAS_AVX512}, VNNI=${HAS_VNNI})"

# --- 2. RAM Size, HugePages & STREAM Triad Microbenchmark ---
MEM_TOTAL_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo)"
MEM_AVAIL_KB="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
MEM_TOTAL_MIB=$((MEM_TOTAL_KB / 1024))
MEM_AVAIL_MIB=$((MEM_AVAIL_KB / 1024))
HUGEPAGE_SIZE_KB="$(awk '/Hugepagesize:/ {print $2}' /proc/meminfo 2>/dev/null || echo 2048)"
HUGEPAGES_TOTAL="$(awk '/HugePages_Total:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
HUGEPAGES_FREE="$(awk '/HugePages_Free:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
THP_STATUS="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unknown)"

cat > "${TMP_DIR}/stream_triad.c" << 'EOF'
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    // 3 arrays * 16M doubles = 384 MB (far exceeds L3 cache)
    const size_t N = 16ULL * 1024ULL * 1024ULL;
    double *a = aligned_alloc(64, N * sizeof(double));
    double *b = aligned_alloc(64, N * sizeof(double));
    double *c = aligned_alloc(64, N * sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "alloc failed\n");
        return 1;
    }

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < N; i++) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 3.0;
    }

    const double scalar = 3.14159;
    const int iters = 10;
    double best_triad_gbps = 0.0;
    double best_read_gbps = 0.0;

    // STREAM Triad: a[i] = b[i] + scalar * c[i] (3 * 8 bytes/elem)
    for (int k = 0; k < iters; k++) {
        double t0 = now_sec();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i++) {
            a[i] = b[i] + scalar * c[i];
        }
        double dt = now_sec() - t0;
        double gbps = (3.0 * (double)N * sizeof(double)) / dt / 1e9;
        if (gbps > best_triad_gbps) best_triad_gbps = gbps;
    }

    // Pure Read (matches MoE weight streaming): sum += a[i] + b[i] + c[i]
    volatile double sink = 0.0;
    for (int k = 0; k < iters; k++) {
        double sum = 0.0;
        double t0 = now_sec();
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t i = 0; i < N; i++) {
            sum += a[i] + b[i] + c[i];
        }
        double dt = now_sec() - t0;
        sink = sum;
        double gbps = (3.0 * (double)N * sizeof(double)) / dt / 1e9;
        if (gbps > best_read_gbps) best_read_gbps = gbps;
    }
    (void)sink;

    printf("%.2f %.2f\n", best_triad_gbps, best_read_gbps);
    free(a); free(b); free(c);
    return 0;
}
EOF

gcc -O3 -march=native -fopenmp "${TMP_DIR}/stream_triad.c" -o "${TMP_DIR}/stream_triad"
STREAM_OUT="$(OMP_NUM_THREADS="${P_CORE_COUNT}" taskset -c "${P_CORE_IDS}" "${TMP_DIR}/stream_triad")"
STREAM_TRIAD_GBPS="$(echo "${STREAM_OUT}" | awk '{print $1}')"
STREAM_READ_GBPS="$(echo "${STREAM_OUT}" | awk '{print $2}')"

# Infer DDR5 channel config (dmidecode if non-root readable, else heuristic from bandwidth)
DDR_CHANNEL_CONFIG="unknown"
if command -v dmidecode >/dev/null 2>&1 && dmidecode -t memory >/dev/null 2>&1; then
    POPULATED_DIMMS="$(dmidecode -t memory | grep -cE 'Size: [0-9]+ (GB|MB)' || echo 0)"
    if [[ "${POPULATED_DIMMS}" -ge 2 ]]; then
        DDR_CHANNEL_CONFIG="dual-channel (${POPULATED_DIMMS} DIMMs via dmidecode)"
    elif [[ "${POPULATED_DIMMS}" -eq 1 ]]; then
        DDR_CHANNEL_CONFIG="single-channel (1 DIMM via dmidecode)"
    fi
fi
if [[ "${DDR_CHANNEL_CONFIG}" == "unknown" ]]; then
    DDR_CHANNEL_CONFIG="$(python3 -c "
r = float('${STREAM_READ_GBPS}')
t = float('${STREAM_TRIAD_GBPS}')
# DDR5-4800/5600 single-channel peaks ~28-36 GB/s read; dual-channel peaks ~48-75 GB/s
if r >= 44.0 or t >= 40.0:
    print('dual-channel (inferred from %.1f GB/s read, %.1f GB/s triad)' % (r, t))
else:
    print('single-channel (inferred from %.1f GB/s read, %.1f GB/s triad)' % (r, t))
")"
fi
echo "[probe_hw] RAM: ${MEM_TOTAL_MIB} MiB total (${MEM_AVAIL_MIB} MiB avail), Read=${STREAM_READ_GBPS} GB/s, Triad=${STREAM_TRIAD_GBPS} GB/s -> ${DDR_CHANNEL_CONFIG}"

# --- 3. GPU (RTX 2050), CUDA Toolkit & Compositor Check ---
GPU_NAME="none"
VRAM_TOTAL_MIB=0
VRAM_FREE_MIB=0
VRAM_USED_MIB=0
COMPUTE_CAP="unknown"
DRIVER_VER="unknown"
PCIE_GEN_CUR="unknown"
PCIE_WIDTH_CUR="unknown"
PCIE_GEN_MAX="unknown"
PCIE_WIDTH_MAX="unknown"
COMPOSITOR_ON_DGPU=false
COMPOSITOR_PROCS=""

if command -v nvidia-smi >/dev/null 2>&1; then
    IFS=',' read -r GPU_NAME VRAM_TOTAL_MIB VRAM_FREE_MIB VRAM_USED_MIB COMPUTE_CAP DRIVER_VER PCIE_GEN_CUR PCIE_WIDTH_CUR PCIE_GEN_MAX PCIE_WIDTH_MAX < <(
        nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits | head -n 1 | sed 's/, /,/g'
    )
    # Check if desktop compositor or display server is using dGPU VRAM
    COMP_LIST="$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
    GFX_LIST="$(nvidia-smi pmon -c 1 2>/dev/null | awk 'NR>2 && $2!="-" {print $8}' | grep -iE 'Xorg|Xwayland|gnome-shell|kwin|sway|hyprland|mutter|weston|picom|compton' || true)"
    if [[ -n "${GFX_LIST}" ]] || [[ "${VRAM_USED_MIB}" -gt 150 ]]; then
        COMPOSITOR_ON_DGPU=true
        COMPOSITOR_PROCS="$(echo "${GFX_LIST}" | tr '\n' ',' | sed 's/,$//')"
        echo "[probe_hw] WARNING: dGPU has ${VRAM_USED_MIB} MiB used (processes: ${COMPOSITOR_PROCS:-unknown})."
        echo "[probe_hw]   To reclaim VRAM on Optimus/hybrid laptops, move desktop compositor to iGPU:"
        echo "[probe_hw]   - Wayland/GNOME: set WLR_DRM_DEVICES or switch to 'On-Demand' mode (prime-select on-demand)"
        echo "[probe_hw]   - Xorg: remove NVIDIA primary GPU xorg.conf or use PRIME render offload (__NV_PRIME_RENDER_OFFLOAD=1)"
    fi
fi

CUDA_VERSION="not_installed"
NVCC_BIN="$(command -v nvcc 2>/dev/null || true)"
if [[ -z "${NVCC_BIN}" ]]; then
    for cand in "${PROJECT_ROOT}/.cuda-toolkit/bin/nvcc" /usr/local/cuda/bin/nvcc /usr/local/cuda-*/bin/nvcc; do
        if [[ -x "${cand}" ]]; then
            NVCC_BIN="${cand}"
            break
        fi
    done
fi
if [[ -n "${NVCC_BIN}" ]]; then
    CUDA_VERSION="$("${NVCC_BIN}" --version | awk '/release/ {for(i=1;i<=NF;i++) if($i=="release") print $(i+1)}' | tr -d ',')"
fi
echo "[probe_hw] GPU: ${GPU_NAME} (${VRAM_FREE_MIB}/${VRAM_TOTAL_MIB} MiB free, sm_${COMPUTE_CAP//./}, PCIe Gen${PCIE_GEN_MAX}x${PCIE_WIDTH_MAX}, CUDA=${CUDA_VERSION})"

# --- 4. NVMe Random 4KB Read Latency, O_DIRECT & io_uring ---
NVME_MODEL="$(lsblk -d -n -o MODEL,TRAN 2>/dev/null | awk '$NF=="nvme" {NF--; print; exit}' | sed 's/[ \t]*$//' || echo unknown)"
[[ -z "${NVME_MODEL}" ]] && NVME_MODEL="unknown"

cat > "${TMP_DIR}/nvme_probe.c" << 'EOF'
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <time.h>
#include <sys/syscall.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *path = argv[1];
    const size_t FILE_MB = 64;
    const size_t FILE_SIZE = FILE_MB * 1024ULL * 1024ULL;
    const size_t BLK = 4096;
    const int ITERS = 512;

    void *buf = NULL;
    if (posix_memalign(&buf, 4096, 1024 * 1024) != 0) return 1;
    memset(buf, 0xA5, 1024 * 1024);

    // Create 64MB test file
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return 1;
    for (size_t i = 0; i < FILE_MB; i++) {
        if (write(fd, buf, 1024 * 1024) != 1024 * 1024) { close(fd); return 1; }
    }
    fsync(fd);
    close(fd);

    int odirect_ok = 1;
    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        odirect_ok = 0;
        fd = open(path, O_RDONLY);
        if (fd < 0) return 1;
    }

    uint64_t *lats = malloc(ITERS * sizeof(uint64_t));
    uint64_t state = 0x123456789ABCDEFULL;
    size_t max_blocks = FILE_SIZE / BLK;

    for (int i = 0; i < ITERS; i++) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        off_t off = (off_t)((state >> 16) % max_blocks) * (off_t)BLK;
        uint64_t t0 = now_ns();
        ssize_t r = pread(fd, buf, BLK, off);
        uint64_t t1 = now_ns();
        if (r != (ssize_t)BLK) { close(fd); unlink(path); return 1; }
        lats[i] = t1 - t0;
    }
    close(fd);
    unlink(path);

    qsort(lats, ITERS, sizeof(uint64_t), cmp_u64);
    double p50_us = (double)lats[ITERS / 2] / 1000.0;
    double p95_us = (double)lats[(ITERS * 95) / 100] / 1000.0;

    // Check io_uring syscall availability (SYS_io_uring_setup = 425 on x86_64)
    int io_uring_ok = 0;
#ifdef __NR_io_uring_setup
    long ret = syscall(__NR_io_uring_setup, 0, NULL);
    // Returns -1 with EFAULT or EINVAL if syscall exists; ENOSYS if unsupported
    if (ret == -1 && errno != ENOSYS && errno != EPERM) {
        io_uring_ok = 1;
    }
#endif

    printf("%.1f %.1f %d %d\n", p50_us, p95_us, odirect_ok, io_uring_ok);
    free(lats);
    free(buf);
    return 0;
}
EOF

gcc -O2 "${TMP_DIR}/nvme_probe.c" -o "${TMP_DIR}/nvme_probe"
NVME_OUT="$("${TMP_DIR}/nvme_probe" "${TMP_DIR}/nvme_test.bin")"
NVME_P50_US="$(echo "${NVME_OUT}" | awk '{print $1}')"
NVME_P95_US="$(echo "${NVME_OUT}" | awk '{print $2}')"
ODIRECT_OK="$(echo "${NVME_OUT}" | awk '{print $3}')"
IO_URING_OK="$(echo "${NVME_OUT}" | awk '{print $4}')"
echo "[probe_hw] NVMe (${NVME_MODEL}): rand4K p50=${NVME_P50_US}us p95=${NVME_P95_US}us, O_DIRECT=${ODIRECT_OK}, io_uring=${IO_URING_OK}"

# --- 5. Write configs/hardware_profile.json ---
python3 - << PYEOF
import json, datetime

profile = {
    "probed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "cpu": {
        "model": "${CPU_MODEL}",
        "logical_threads": int("${CPU_THREADS}"),
        "is_hybrid_pe": "${IS_HYBRID}" == "true",
        "p_core_count": int("${P_CORE_COUNT}"),
        "p_core_ids": "${P_CORE_IDS}",
        "e_core_ids": "${E_CORE_IDS}",
        "isa": {
            "avx2": "${HAS_AVX2}" == "true",
            "avx512": "${HAS_AVX512}" == "true",
            "vnni": "${HAS_VNNI}" == "true",
            "fma": "${HAS_FMA}" == "true",
            "f16c": "${HAS_F16C}" == "true"
        }
    },
    "memory": {
        "total_mib": int("${MEM_TOTAL_MIB}"),
        "available_mib": int("${MEM_AVAIL_MIB}"),
        "channel_config": "${DDR_CHANNEL_CONFIG}",
        "stream_triad_gbps": float("${STREAM_TRIAD_GBPS}"),
        "stream_read_gbps": float("${STREAM_READ_GBPS}"),
        "hugepage_size_kb": int("${HUGEPAGE_SIZE_KB}"),
        "hugepages_total": int("${HUGEPAGES_TOTAL}"),
        "hugepages_free": int("${HUGEPAGES_FREE}"),
        "transparent_hugepage": "${THP_STATUS}"
    },
    "gpu": {
        "name": "${GPU_NAME}",
        "vram_total_mib": int("${VRAM_TOTAL_MIB}"),
        "vram_free_mib": int("${VRAM_FREE_MIB}"),
        "vram_used_mib": int("${VRAM_USED_MIB}"),
        "recommended_vram_budget_mib": min(3600, max(0, int("${VRAM_FREE_MIB}") - 200)),
        "compute_capability": "${COMPUTE_CAP}",
        "cuda_arch": "${COMPUTE_CAP}".replace(".", ""),
        "driver_version": "${DRIVER_VER}",
        "cuda_toolkit_version": "${CUDA_VERSION}",
        "pcie_link_gen_current": "${PCIE_GEN_CUR}",
        "pcie_link_width_current": "${PCIE_WIDTH_CUR}",
        "pcie_link_gen_max": "${PCIE_GEN_MAX}",
        "pcie_link_width_max": "${PCIE_WIDTH_MAX}",
        "compositor_occupying_dgpu": "${COMPOSITOR_ON_DGPU}" == "true",
        "compositor_processes": "${COMPOSITOR_PROCS}"
    },
    "storage": {
        "nvme_model": "${NVME_MODEL}",
        "rand_4k_read_p50_us": float("${NVME_P50_US}"),
        "rand_4k_read_p95_us": float("${NVME_P95_US}"),
        "o_direct_supported": "${ODIRECT_OK}" == "1",
        "io_uring_supported": "${IO_URING_OK}" == "1"
    }
}

with open("${OUT_JSON}", "w") as f:
    json.dump(profile, f, indent=2)
print("[probe_hw] Saved hardware profile to ${OUT_JSON}")
PYEOF
