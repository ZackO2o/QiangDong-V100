#!/usr/bin/env bash
# QiangDong — Strict Volta (sm_70) SASS 0-Spill Auditor
# Fails build if ANY kernel has LDL/STL local/stack register spills!
set -euo pipefail

OBJ="${1:-target/libqd_cuda.a}"
if [ ! -e "$OBJ" ]; then
    echo "Usage: $0 <path-to-cubin-or-archive-or-binary>"
    exit 1
fi

echo "=== QiangDong sm_70 SASS 0-Spill Audit: $OBJ ==="
SASS=$(cuobjdump --dump-sass -arch sm_70 "$OBJ" 2>/dev/null || cuobjdump --dump-sass "$OBJ")
if [ -z "$SASS" ]; then
    echo "[ERROR] No SASS found in $OBJ"
    exit 1
fi

python3 - "$OBJ" << 'PY'
import subprocess, sys, re

obj = sys.argv[1]
out = subprocess.check_output(["cuobjdump", "--dump-sass", obj], text=True, errors="replace")

kernels = {}
cur = None
for line in out.splitlines():
    m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
    if m:
        cur = m.group(1)
        kernels[cur] = {"ldl": 0, "stl": 0, "insns": 0}
        continue
    if cur is None:
        continue
    if re.search(r"/\*[0-9a-fA-F]+\*/", line):
        kernels[cur]["insns"] += 1
        if re.search(r"\bLDL(\.| |\t|$)", line):
            kernels[cur]["ldl"] += 1
        if re.search(r"\bSTL(\.| |\t|$)", line):
            kernels[cur]["stl"] += 1

total = len(kernels)
spilled = [(k, v) for k, v in kernels.items() if v["ldl"] > 0 or v["stl"] > 0]
print(f"Audited {total} sm_70 kernels: {total - len(spilled)}/{total} ZERO-SPILL")
for k, v in spilled:
    print(f"  [SPILL] {k}: LDL={v['ldl']} STL={v['stl']} (insns={v['insns']})")
if spilled:
    sys.exit(2)
print("[PASS] 100% 0 LOCAL / 0 STACK spill verified on Volta sm_70!")
PY
