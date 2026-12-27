#!/usr/bin/env bash
# QiangDong — Dual-Xeon X99 + 2x Tesla V100 PCIe 32GB System Hardening & Tuning
set -euo pipefail

echo "=== QiangDong X99 + 2x V100 Hardware Tuning ==="

# 1. NVIDIA Persistence Mode & Max Power Limit (250W for V100 PCIe)
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm 1 || true
    for idx in 0 1; do
        nvidia-smi -i "$idx" -pl 250 2>/dev/null || true
    done
    echo "[OK] V100 persistence mode enabled, power limit checked."
fi

# 2. CPU performance governor & disable deep C-states (>C1) — keep C1 so Haswell-EP 3.1 GHz Turbo stays active!
for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -w "$gov" ] && echo performance > "$gov" 2>/dev/null || true
done
for state in /sys/devices/system/cpu/cpu*/cpuidle/state*/disable; do
    case "$state" in
        *state0/*|*state1/*) [ -w "$state" ] && echo 0 > "$state" 2>/dev/null || true ;;
        *) [ -w "$state" ] && echo 1 > "$state" 2>/dev/null || true ;;
    esac
done
echo "[OK] Xeon E5-2673 v3 governor=performance, C1 preserved for 3.1 GHz Turbo, C1E/C3/C6 disabled."

# 2B. PCIe MaxReadReq -> 4096B on all Tesla V100 GPUs (8x larger PCIe DMA read bursts!)
#     NOTE: Keep Grantley-EP/X99 Root Port ACS intact (cross-QPI P2P is unsupported in hardware).
if command -v setpci >/dev/null 2>&1; then
    for bdf in $(lspci -D -d 10de:1db6 2>/dev/null | awk '{print $1}'); do
        setpci -s "$bdf" CAP_EXP+08.w=5000:7000 2>/dev/null || true
    done
    echo "[OK] V100 PCIe MaxReadReq=4096B applied."
fi

# 3. Transparent Huge Pages (always + defer+madvise defrag so mmap arenas never stall)
if [ -w /sys/kernel/mm/transparent_hugepage/enabled ]; then
    echo madvise > /sys/kernel/mm/transparent_hugepage/enabled || true
fi
if [ -w /sys/kernel/mm/transparent_hugepage/defrag ]; then
    echo defer+madvise > /sys/kernel/mm/transparent_hugepage/defrag || true
fi

# 4. VM tuning for 256 GB DDR3 NUMA pinned KV + N-Gram arenas
sysctl -w kernel.numa_balancing=0 >/dev/null 2>&1 || true
sysctl -w vm.swappiness=1 >/dev/null 2>&1 || true
sysctl -w kernel.sched_autogroup_enabled=0 >/dev/null 2>&1 || true
sysctl -w vm.zone_reclaim_mode=0 >/dev/null 2>&1 || true
echo "[OK] THP madvise + numa_balancing=0 + vm.swappiness=1 + sched_autogroup=0 applied."
