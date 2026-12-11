#!/usr/bin/env bash
# sysinfo.sh - collects CPU/SIMD/cache/GPU info and runs a memory-contention test.
# Run from the repo root (the folder with Makefile and codes/), with nothing heavy running:
#     bash sysinfo.sh
# Output goes to the screen and to sysinfo_report.txt. Paste that file back.
# Overrides: PY=/path/to/python  PS="1 2 4 8 16"  MODES="stream assign_orig assign_fused"  INFO=0 (skip system info)
# Takes ~1-3 minutes. Installs nothing, changes nothing.

CODES="$(pwd)/codes"
PY="${PY:-$(pwd)/.venv-3.14t/bin/python}"; [ -x "$PY" ] || PY="$(command -v python3)"
MODES="${MODES:-stream assign_orig assign_fused}"; INFO="${INFO:-1}"
OUT="$(pwd)/sysinfo_report.txt"; [ "$INFO" = 1 ] || OUT="$(pwd)/sysinfo_report_contention.txt"
NPROC="$(nproc 2>/dev/null || echo 1)"
if [ -z "${PS:-}" ]; then PS=""; for p in 1 2 4 8 16 32; do [ "$p" -le "$NPROC" ] && PS="$PS $p"; done; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
HELPER="$(mktemp /tmp/contention_XXXXXX.py)"; RES="$(mktemp /tmp/contention_res_XXXXXX)"
trap 'rm -f "$HELPER" "$RES"' EXIT

sec() { printf '\n==== %s ====\n' "$1"; }
if [ "$INFO" = 1 ]; then {
sec "when / where"
date; uname -srm
grep -qi microsoft /proc/version 2>/dev/null && echo "WSL: yes" || echo "WSL: no"
echo "python used: $PY ($("$PY" -c 'import sys;print(sys.version.split()[0], "GIL enabled:", getattr(sys, "_is_gil_enabled", lambda: "n/a (python < 3.13)")())' 2>&1))"

sec "CPU"
if command -v lscpu >/dev/null; then
  lscpu | grep -E "Model name|Socket|Thread|Core|^CPU\(s\)|MHz|L1d|L1i|L2|L3|NUMA node\(s\)|Virtualization|Hypervisor"
  echo "physical cores: $(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)   logical: $NPROC"
else grep -m1 "model name" /proc/cpuinfo; echo "logical: $NPROC"; fi
echo "SIMD flags: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(sse4_2|avx|avx2|fma|avx512[a-z_0-9]*|amx[a-z_0-9]*|avx_vnni)$' | sort -u | tr '\n' ' ')"
[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ] && echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
[ -r /sys/devices/system/cpu/intel_pstate/no_turbo ] && echo "intel no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"

sec "memory"
free -g | head -2
command -v dmidecode >/dev/null && echo "(for RAM speed/channels you can run: sudo dmidecode -t memory | grep -E 'Speed|Locator|Size')"

sec "GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv 2>&1
  nvidia-smi 2>&1 | grep -m1 "CUDA Version"
else echo "nvidia-smi: not found"; fi
command -v rocm-smi >/dev/null && rocm-smi --showproductname 2>&1 | head -5
command -v lspci >/dev/null && lspci 2>/dev/null | grep -Ei "vga|3d|display" | head -5
command -v nvcc >/dev/null && nvcc --version | tail -2

sec "python packages (in the venv and in system python3)"
PYS_LIST="$PY"; [ "$(command -v python3)" != "$PY" ] && PYS_LIST="$PY $(command -v python3)"
for P in $PYS_LIST; do
  echo "-- $P"
  "$P" - <<'PYEOF' 2>&1
import importlib.util as u, importlib, sys
for n in ["numpy", "scipy", "sklearn", "numba", "torch", "cupy", "jax", "triton", "pyopencl"]:
    if u.find_spec(n):
        try:
            mod = importlib.import_module(n); v = getattr(mod, "__version__", "?")
        except Exception as e: v = "import failed: %s" % e; mod = None
        extra = ""
        if n == "torch" and mod is not None:
            try: extra = "  cuda=%s %s" % (mod.cuda.is_available(), mod.cuda.get_device_name(0) if mod.cuda.is_available() else "")
            except Exception as e: extra = "  (%s)" % e
        print("  %-9s %s%s" % (n, v, extra))
    else: print("  %-9s -" % n)
try:
    import numpy as np; cfg = np.show_config(mode="dicts"); b = cfg["Build Dependencies"]["blas"]
    print("  numpy BLAS: %s %s" % (b.get("name"), b.get("version")))
    print("  numpy SIMD baseline:", cfg["SIMD Extensions"]["baseline"], " found:", cfg["SIMD Extensions"]["found"])
except Exception as e: print("  numpy config: n/a", e)
PYEOF
done
command -v uv >/dev/null && echo "uv: $(uv --version)"
} 2>&1 | tee "$OUT"; fi

# ---------------- contention test ----------------
cat > "$HELPER" <<'PYEOF'
import sys, time, json, multiprocessing as mp
import numpy as np
codes, mode, P, reps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, codes)

def work(seed, bar, q):
  try:
    rng = np.random.default_rng(seed)
    if mode == 'stream':                       # memory bandwidth: c = a + b on 3 x 80 MB
        n = 10_000_000
        a = rng.standard_normal(n); b = rng.standard_normal(n); c = np.empty(n)
        f = lambda: np.add(a, b, out=c); nbytes = 3 * 8 * n
    else:                                      # the real assignment kernels, N=1e6, m=30, K=5
        from kg import assign_costs
        from assign_fast import assign_costs_fused
        N, m, K = 1_000_000, 30, 5
        X = rng.standard_normal((N, m)).astype(np.float32)
        Ls = []
        for _ in range(K):
            A = rng.standard_normal((m, m)).astype(np.float32); Ls.append(A @ A.T)
        trs = [float(np.trace(L)) for L in Ls]
        f = (lambda: assign_costs(X, Ls, trs)) if mode == 'assign_orig' else (lambda: assign_costs_fused(X, Ls, trs, chunk=1024))
        nbytes = 0
    f(); f()                                   # warm-up
    ts = []
    for _ in range(reps):
        bar.wait()                             # all processes start each repeat together
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    q.put(('ok', float(np.median(ts)), nbytes))
  except BaseException as e:                 # never leave the parent waiting
    try: bar.abort()
    except Exception: pass
    q.put(('err', repr(e)))

if __name__ == '__main__':
    ctx = mp.get_context('fork'); bar = ctx.Barrier(P); q = ctx.Queue()
    ps = [ctx.Process(target=work, args=(100 + i, bar, q)) for i in range(P)]
    [p.start() for p in ps]
    try: r = [q.get(timeout=900) for _ in ps]
    except Exception as e:
        [p.terminate() for p in ps]; print(json.dumps(dict(mode=mode, P=P, error='timeout/' + repr(e)))); sys.exit(0)
    [p.join() for p in ps]
    errs = [x[1] for x in r if x[0] == 'err']
    if errs: print(json.dumps(dict(mode=mode, P=P, error=errs[0]))); sys.exit(0)
    t = float(np.mean([x[1] for x in r]))
    print(json.dumps(dict(mode=mode, P=P, ms=t * 1e3, worst_ms=max(x[1] for x in r) * 1e3,
                          gbps=(P * r[0][2] / t / 1e9 if r[0][2] else None))))
PYEOF

{
sec "contention test: P independent processes, one thread each, same time window"
echo "process counts: $PS   (stream = memory bandwidth; assign_* = the real kernels, N=1e6)"
AVAIL_MB="$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 99999)"
echo "available RAM: ${AVAIL_MB} MB (close browsers etc. if this is small)"
CAN_ASSIGN=1; WHY=""
[ -f "$CODES/kg.py" ] || { CAN_ASSIGN=0; WHY="$CODES/kg.py not found - run this from the repo root (folder with Makefile and codes/)"; }
"$PY" -c 'import scipy, sklearn' >/dev/null 2>&1 || { CAN_ASSIGN=0; WHY="$PY has no scipy/scikit-learn - run 'make setup' first, or set PY=.venv-3.14t/bin/python"; }
for mode in $MODES; do
  if [ "$mode" != stream ] && [ "$CAN_ASSIGN" = 0 ]; then echo; echo "[$mode] SKIPPED: $WHY"; continue; fi
  NEED=700; [ "$mode" = stream ] && NEED=300
  : > "$RES"
  for P in $PS; do
    if [ $((P * NEED)) -gt $((AVAIL_MB * 8 / 10)) ]; then echo "  (skipping P=$P for $mode: needs ~$((P * NEED)) MB, only ${AVAIL_MB} MB available)"; continue; fi
    "$PY" "$HELPER" "$CODES" "$mode" "$P" 5 >> "$RES" 2>&1
  done
  "$PY" - "$RES" <<'PYEOF'
import sys, json
rows = []
for l in open(sys.argv[1]):
    l = l.strip()
    if l.startswith('{'):
        d = json.loads(l)
        if 'error' in d: print("  ! mode=%s P=%s failed: %s" % (d['mode'], d['P'], d['error']))
        else: rows.append(d)
    elif l: print("  !", l)
if rows:
    b = rows[0]['ms']; print("\n[%s]   P   ms/process   slowdown vs P=1" % rows[0]['mode'] + ("   aggregate GB/s" if rows[0]['gbps'] else ""))
    for r in rows: print("        %3d   %9.1f   %9.2fx" % (r['P'], r['ms'], r['ms'] / b) + ("   %10.1f" % r['gbps'] if r['gbps'] else ""))
PYEOF
done
echo
echo "Done. Report saved to: $OUT"
} 2>&1 | tee -a "$OUT"
