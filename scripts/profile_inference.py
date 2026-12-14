#!/usr/bin/env python3
"""LocalAI GP104 / Inkling 2 inference diagnostic profiler.

Zero third-party dependencies (Python 3.9+ stdlib only). Collects:
  1. System, CPU, RAM/pagefile, NVIDIA GPU clocks/pstate/VRAM, and Windows WDDM
     Dedicated + Shared GPU Memory (direct measure of PCIe VRAM spill).
  2. Binary sync & build state (llama-server, ggml-cuda.dll, ggml-cpu.dll vs kernels/patches).
  3. GGUF header metadata and exact per-region / per-dtype weight byte breakdown.
  4. Live running server probe (/health, /props, /slots, raw /completion & /v1/chat/completions)
     with streaming per-token inter-token latency (ITL) trace and concurrent GPU/WDDM sampling.
  5. Automated A/B isolation matrix isolating speculative decoding, Pascal CUDA graphs
     (with GGML_CUDA_GRAPH_DEBUG=1), fused Inkling 2 kernels, VRAM footprint / WDDM spill,
     CPU MoE kernel speed, Q4_0 vs F16 KV cache, and CPU thread count.

Outputs:
  - interface/data/profile_report.md  (human-readable, pasteable diagnosis report)
  - interface/data/profile_report.json (full structured telemetry)

Usage:
  python scripts/profile_inference.py
  python scripts/profile_inference.py --live-only
  python scripts/profile_inference.py --cases A0_ui_exact,A1_no_spec,A2_no_cuda_graphs,A4_core4_c4096
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "interface" / "data"
SETTINGS_PATH = DATA_DIR / "settings.json"
SERVER_LOG_PATH = DATA_DIR / "server.log"

DEFAULT_INKLING_MINI_OT = r"blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE4_INKLING_MINI_OT = r"blk\.([0-5]|1[0-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE5_INKLING_MINI_OT = r"blk\.([0-5]|1[1-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE6_INKLING_MINI_OT = r"blk\.([0-5]|1[2-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE7_INKLING_MINI_OT = r"blk\.([0-5]|1[3-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE8_INKLING_MINI_OT = r"blk\.([0-5]|1[4-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
CORE9_INKLING_MINI_OT = r"blk\.([0-5]|1[5-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"
ALL_CPU_MOE_OT = r"blk\.\d+\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU"

# GGML tensor type table (subset covering all common + Inkling 2 types): id -> (name, block_size, bytes_per_block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}


def run_cmd(cmd: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "errors": "replace",
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        p = subprocess.run(cmd, **kwargs)
        return p.returncode, p.stdout or "", p.stderr or ""
    except Exception as exc:
        return -1, "", str(exc)


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def file_info(path: Path | None) -> dict[str, Any]:
    if not path:
        return {"path": None, "exists": False}
    try:
        st = path.stat()
        return {
            "path": str(path),
            "exists": True,
            "size_bytes": st.st_size,
            "size_mib": round(st.st_size / (1024 * 1024), 2),
            "mtime": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).isoformat(),
            "sha256_16": sha256_file(path) if st.st_size < 128 * 1024 * 1024 else None,
        }
    except OSError:
        return {"path": str(path), "exists": False}


# ---------------------------------------------------------------------------
# GGUF header & tensor layout analyzer
# ---------------------------------------------------------------------------
_UNPACK_U64 = struct.Struct("<Q").unpack_from
_UNPACK_U32 = struct.Struct("<I").unpack_from
_UNPACK_U32_U64 = struct.Struct("<IQ").unpack_from
_GGUF_FIXED_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_RE_EXPS_LAYER = re.compile(r"blk\.(\d+)\.ffn_.*_exps\.")


class _GgufBuf:
    """Incrementally reads GGUF header bytes on demand instead of reading 96 MiB upfront."""

    __slots__ = ("_f", "_cap", "buf")

    def __init__(self, f, cap: int, initial: int = 256 * 1024) -> None:
        self._f = f
        self._cap = cap
        self.buf = bytearray(f.read(min(cap, initial)))

    def ensure(self, end: int) -> None:
        cur = len(self.buf)
        if end <= cur:
            return
        if end > self._cap:
            raise ValueError("truncated gguf header")
        target = cur or 256 * 1024
        while target < end:
            target = min(self._cap, target * 2)
        chunk = self._f.read(target - cur)
        if chunk:
            self.buf.extend(chunk)
        if len(self.buf) < end:
            raise ValueError("truncated gguf header")


def _gguf_read_str(buf: bytes | bytearray, off: int, reader: _GgufBuf | None = None) -> tuple[str, int]:
    if reader is not None:
        reader.ensure(off + 8)
        buf = reader.buf
    (length,) = _UNPACK_U64(buf, off)
    off += 8
    end = off + length
    if reader is not None:
        reader.ensure(end)
        buf = reader.buf
    elif end > len(buf):
        raise ValueError("truncated gguf string")
    return bytes(buf[off:end]).decode("utf-8", errors="replace"), end


def _gguf_read_val(buf: bytes | bytearray, off: int, vtype: int, reader: _GgufBuf | None = None) -> tuple[Any, int]:
    if reader is not None:
        fixed = _GGUF_FIXED_SIZES.get(vtype)
        if fixed is not None:
            reader.ensure(off + fixed)
            buf = reader.buf
    if vtype == 0:
        return buf[off], off + 1
    if vtype == 1:
        return struct.unpack_from("<b", buf, off)[0], off + 1
    if vtype == 2:
        return struct.unpack_from("<H", buf, off)[0], off + 2
    if vtype == 3:
        return struct.unpack_from("<h", buf, off)[0], off + 2
    if vtype == 4:
        return _UNPACK_U32(buf, off)[0], off + 4
    if vtype == 5:
        return struct.unpack_from("<i", buf, off)[0], off + 4
    if vtype == 6:
        return struct.unpack_from("<f", buf, off)[0], off + 4
    if vtype == 7:
        return bool(buf[off]), off + 1
    if vtype == 8:
        return _gguf_read_str(buf, off, reader)
    if vtype == 9:
        if reader is not None:
            reader.ensure(off + 12)
            buf = reader.buf
        atype, alen = _UNPACK_U32_U64(buf, off)
        off += 12
        # Skip huge vocab arrays quickly without materializing Python lists of 150k strings
        if alen > 256:
            fixed_sz = _GGUF_FIXED_SIZES.get(atype)
            if fixed_sz is not None:
                off += alen * fixed_sz
                if reader is not None:
                    reader.ensure(off)
                return f"<array len={alen} type={atype}>", off
            if atype == 8:
                unpack_u64 = _UNPACK_U64
                if reader is not None:
                    ensure = reader.ensure
                    buf_len = len(buf)
                    for _ in range(alen):
                        if off + 8 > buf_len:
                            ensure(off + 8)
                            buf = reader.buf
                            buf_len = len(buf)
                        (slen,) = unpack_u64(buf, off)
                        off += 8 + slen
                    if off > buf_len:
                        ensure(off)
                else:
                    for _ in range(alen):
                        (slen,) = unpack_u64(buf, off)
                        off += 8 + slen
                return f"<str_array len={alen}>", off
        arr = []
        for _ in range(alen):
            val, off = _gguf_read_val(reader.buf if reader is not None else buf, off, atype, reader)
            arr.append(val)
        return arr, off
    if vtype == 10:
        return _UNPACK_U64(buf, off)[0], off + 8
    if vtype == 11:
        return struct.unpack_from("<q", buf, off)[0], off + 8
    if vtype == 12:
        return struct.unpack_from("<d", buf, off)[0], off + 8
    raise ValueError(f"unsupported gguf value type {vtype}")


def inspect_gguf(model_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(model_path), "exists": model_path.is_file()}
    if not model_path.is_file():
        return out
    fsize = model_path.stat().st_size
    out["file_size_mib"] = round(fsize / (1024 * 1024), 2)
    read_cap = min(fsize, 96 * 1024 * 1024)
    try:
        with model_path.open("rb") as f:
            reader = _GgufBuf(f, read_cap)
            if len(reader.buf) < 24 or reader.buf[:4] != b"GGUF":
                out["error"] = "not a GGUF file"
                return out
            version, n_tensors, n_kv = struct.unpack_from("<IQQ", reader.buf, 4)
            off = 24
            kv: dict[str, Any] = {}
            for _ in range(n_kv):
                k, off = _gguf_read_str(reader.buf, off, reader)
                reader.ensure(off + 4)
                (vtype,) = _UNPACK_U32(reader.buf, off)
                off += 4
                v, off = _gguf_read_val(reader.buf, off, vtype, reader)
                if not k.startswith("tokenizer."):
                    kv[k] = v

            arch = str(kv.get("general.architecture", ""))
            p = f"{arch}." if arch else ""
            meta = {
                "version": version,
                "n_tensors": n_tensors,
                "architecture": arch,
                "name": kv.get("general.name"),
                "file_type": kv.get("general.file_type"),
                "quantization_version": kv.get("general.quantization_version"),
                "block_count": kv.get(p + "block_count"),
                "embedding_length": kv.get(p + "embedding_length"),
                "feed_forward_length": kv.get(p + "feed_forward_length"),
                "expert_count": kv.get(p + "expert_count"),
                "expert_used_count": kv.get(p + "expert_used_count"),
                "expert_feed_forward_length": kv.get(p + "expert_feed_forward_length"),
                "head_count": kv.get(p + "attention.head_count"),
                "head_count_kv": kv.get(p + "attention.head_count_kv"),
                "context_length": kv.get(p + "context_length"),
                "loop_start": kv.get(p + "loop.start", kv.get(p + "loop_start")),
                "loop_end": kv.get(p + "loop.end", kv.get(p + "loop_end")),
                "loop_count": kv.get(p + "loop.count", kv.get(p + "loop_count")),
                "loop_gate_rank": kv.get(p + "loop.gate_rank", kv.get(p + "loop_gate_rank")),
            }
            out["meta"] = meta

            # Parse tensor table to measure exact byte sizes by region and dtype
            loop_start = int(meta["loop_start"] if meta["loop_start"] is not None else 6)
            loop_end = int(meta["loop_end"] if meta["loop_end"] is not None else 18)
            prelude_key = f"moe_exps_prelude_0_{max(0, loop_start - 1)}"
            core_key = f"moe_exps_core_{loop_start}_{max(loop_start, loop_end - 1)}"
            epilogue_key = f"moe_exps_epilogue_{loop_end}_23"
            by_dtype: dict[str, int] = {}
            by_region: dict[str, int] = {
                "token_embd": 0,
                "output_head": 0,
                "loop_ctrl": 0,
                "dense_non_exps": 0,
                prelude_key: 0,
                core_key: 0,
                epilogue_key: 0,
                "moe_exps_other": 0,
            }
            loop_ctrl_types: set[str] = set()
            exps_types: set[str] = set()

            for _ in range(n_tensors):
                tname, off = _gguf_read_str(reader.buf, off, reader)
                reader.ensure(off + 4)
                (ndims,) = _UNPACK_U32(reader.buf, off)
                off += 4
                reader.ensure(off + ndims * 8 + 12)
                buf = reader.buf
                ne = 1
                for _d in range(ndims):
                    (dim,) = _UNPACK_U64(buf, off)
                    off += 8
                    ne *= dim
                ttype, _toff = _UNPACK_U32_U64(buf, off)
                off += 12

                tlabel, blk_sz, blk_bytes = GGML_TYPES.get(ttype, (f"TYPE_{ttype}", 1, 2))
                nbytes = ((ne + blk_sz - 1) // blk_sz) * blk_bytes
                by_dtype[tlabel] = by_dtype.get(tlabel, 0) + nbytes

                if tname.startswith("token_embd."):
                    by_region["token_embd"] += nbytes
                elif tname.startswith("output.") or tname.startswith("output_norm.") or tname.startswith("output_res"):
                    by_region["output_head"] += nbytes
                elif "_ctrl_" in tname or "loop_" in tname:
                    by_region["loop_ctrl"] += nbytes
                    loop_ctrl_types.add(tlabel)
                else:
                    m_exp = _RE_EXPS_LAYER.search(tname) if "_exps." in tname else None
                    if m_exp:
                        exps_types.add(tlabel)
                        layer = int(m_exp.group(1))
                        if layer < loop_start:
                            by_region[prelude_key] += nbytes
                        elif layer < loop_end:
                            by_region[core_key] += nbytes
                        elif layer < 24:
                            by_region[epilogue_key] += nbytes
                        else:
                            by_region["moe_exps_other"] += nbytes
                    else:
                        by_region["dense_non_exps"] += nbytes

        out["bytes_by_dtype_mib"] = {
            k: round(v / (1024 * 1024), 2)
            for k, v in sorted(by_dtype.items(), key=lambda kv_: -kv_[1])
        }
        out["bytes_by_region_mib"] = {
            k: round(v / (1024 * 1024), 2) for k, v in by_region.items() if v > 0
        }
        out["loop_ctrl_dtypes"] = sorted(loop_ctrl_types)
        out["moe_exps_dtypes"] = sorted(exps_types)
        out["est_gpu_weights_default_ot_mib"] = round(
            (
                by_region["output_head"]
                + by_region["loop_ctrl"]
                + by_region["dense_non_exps"]
                + by_region[core_key]
            )
            / (1024 * 1024),
            2,
        )
        out["est_cpu_weights_default_ot_mib"] = round(
            (
                by_region["token_embd"]
                + by_region[prelude_key]
                + by_region[epilogue_key]
                + by_region["moe_exps_other"]
            )
            / (1024 * 1024),
            2,
        )
    except Exception as exc:
        out["error"] = str(exc)
    return out


# ---------------------------------------------------------------------------
# Hardware, NVIDIA-SMI & Windows WDDM Shared GPU Memory telemetry
# ---------------------------------------------------------------------------
def query_nvidia_smi() -> dict[str, Any]:
    fields = [
        "name",
        "driver_version",
        "pstate",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "clocks.gr",
        "clocks.mem",
        "clocks.max.gr",
        "clocks.max.mem",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.free",
        "memory.total",
        "pcie.link.gen.current",
        "pcie.link.width.current",
        "clocks_throttle_reasons.active",
    ]
    exe = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
    rc, out, err = run_cmd(
        [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
        timeout=4.0,
    )
    if rc != 0 or not out.strip():
        return {"available": False, "error": err.strip() or f"rc={rc}"}
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        row: dict[str, Any] = {}
        for k, v in zip(fields, parts):
            try:
                row[k] = float(v) if "." in v else int(v)
            except ValueError:
                row[k] = v
        gpus.append(row)

    apps = []
    rc2, out2, _ = run_cmd(
        [exe, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
        timeout=4.0,
    )
    if rc2 == 0 and out2.strip():
        for line in out2.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                apps.append({"pid": parts[0], "name": parts[1], "used_mib": parts[2]})

    return {"available": True, "gpus": gpus, "compute_apps": apps}


def query_windows_wddm_gpu_memory(target_pid: int | None = None) -> dict[str, Any]:
    """Read Windows WDDM Dedicated & Shared GPU Memory counters (directly reveals PCIe VRAM spill)."""
    if os.name != "nt":
        return {"available": False, "reason": "non-windows"}
    ps = r"""
$res = @{ adapter = @(); process = @(); target_pid = $null; mem = $null }
try {
  $a = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop
  foreach ($s in $a.CounterSamples) {
    $res.adapter += @{ path = $s.Path; mib = [math]::Round($s.CookedValue / 1MB, 1) }
  }
} catch {}
try {
  $p = Get-Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop
  $byPid = @{}
  foreach ($s in $p.CounterSamples) {
    if ($s.Path -match 'pid_(\d+)_.*\\(dedicated|shared) usage') {
      $id = [int]$matches[1]
      $kind = $matches[2].ToLower()
      if (-not $byPid.ContainsKey($id)) { $byPid[$id] = @{ pid = $id; dedicated_mib = 0.0; shared_mib = 0.0 } }
      $byPid[$id]["${kind}_mib"] = [math]::Round($byPid[$id]["${kind}_mib"] + ($s.CookedValue / 1MB), 1)
    }
  }
  $res.process = @($byPid.Values | Where-Object { $_.dedicated_mib -ge 5 -or $_.shared_mib -ge 5 } | Sort-Object -Property dedicated_mib -Descending | Select-Object -First 12)
} catch {}
try {
  $os = Get-CimInstance Win32_OperatingSystem
  $pf = Get-CimInstance Win32_PageFileUsage | Select-Object -First 1
  $res.mem = @{
    total_ram_mib = [math]::Round($os.TotalVisibleMemorySize / 1024, 0)
    free_ram_mib  = [math]::Round($os.FreePhysicalMemory / 1024, 0)
    pagefile_used_mib = if ($pf) { [int]$pf.CurrentUsage } else { $null }
    pagefile_alloc_mib = if ($pf) { [int]$pf.AllocatedBaseSize } else { $null }
  }
} catch {}
$res | ConvertTo-Json -Depth 4 -Compress
"""
    rc, out, err = run_cmd(["powershell.exe", "-NoProfile", "-Command", ps], timeout=8.0)
    if rc != 0 or not out.strip():
        return {"available": False, "error": err.strip() or f"rc={rc}"}
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        return {"available": False, "error": str(exc)}
    data["available"] = True
    if target_pid is not None:
        procs = data.get("process") or []
        if isinstance(procs, dict):
            procs = [procs]
        for p in procs:
            if int(p.get("pid", -1)) == int(target_pid):
                data["target_process"] = p
                break
    return data


def query_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_logical": os.cpu_count(),
    }
    if os.name == "nt":
        ps = r"""
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed
$os  = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,TotalVisibleMemorySize,FreePhysicalMemory
@{ cpu = $cpu; os = $os } | ConvertTo-Json -Depth 3 -Compress
"""
        rc, out, _ = run_cmd(["powershell.exe", "-NoProfile", "-Command", ps], timeout=8.0)
        if rc == 0 and out.strip():
            try:
                info["windows"] = json.loads(out)
            except json.JSONDecodeError:
                pass
    rc, rev, _ = run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], timeout=4.0)
    if rc == 0:
        info["git_head"] = rev.strip()
    rc, st, _ = run_cmd(["git", "-C", str(REPO_ROOT), "status", "--short"], timeout=4.0)
    if rc == 0:
        info["git_dirty"] = bool(st.strip())
    return info


def find_running_llama_servers() -> list[dict[str, Any]]:
    if os.name == "nt":
        ps = r"""
Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'llama-server' } |
  Select-Object ProcessId,Name,ExecutablePath,CommandLine,WorkingSetSize,PageFileUsage |
  ConvertTo-Json -Compress
"""
        rc, out, _ = run_cmd(["powershell.exe", "-NoProfile", "-Command", ps], timeout=8.0)
        if rc != 0 or not out.strip():
            return []
        try:
            raw = json.loads(out)
            arr = raw if isinstance(raw, list) else [raw]
            return [x for x in arr if isinstance(x, dict)]
        except json.JSONDecodeError:
            return []
    rc, out, _ = run_cmd(["ps", "-eo", "pid,comm,args"], timeout=5.0)
    if rc != 0:
        return []
    found = []
    for line in out.splitlines():
        if "llama-server" in line and "profile_inference" not in line:
            parts = line.strip().split(None, 2)
            if len(parts) >= 3:
                found.append({"ProcessId": int(parts[0]), "Name": parts[1], "CommandLine": parts[2]})
    return found


def kill_pid(pid: int) -> None:
    if os.name == "nt":
        run_cmd(["taskkill", "/PID", str(pid), "/T", "/F"], timeout=10.0)
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Background GPU / WDDM sampler during benchmark execution
# ---------------------------------------------------------------------------
class TelemetrySampler:
    def __init__(self, target_pid: int | None = None, interval_s: float = 0.35) -> None:
        self.target_pid = target_pid
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self.wddm_samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=4.0)
        if os.name == "nt" and not self.wddm_samples:
            w = query_windows_wddm_gpu_memory(self.target_pid)
            if w.get("available"):
                self.wddm_samples.append(w)
        return self.summarize()

    def _loop(self) -> None:
        exe = "nvidia-smi.exe" if os.name == "nt" else "nvidia-smi"
        q = "pstate,temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,utilization.memory,memory.used,memory.free,clocks_throttle_reasons.active"
        tick = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            rc, out, _ = run_cmd([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout=2.0)
            if rc == 0 and out.strip():
                parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
                if len(parts) >= 10:
                    def _num(x: str) -> Any:
                        try:
                            return float(x)
                        except ValueError:
                            return x
                    self.samples.append({
                        "t": round(t0, 3),
                        "pstate": parts[0],
                        "temp_c": _num(parts[1]),
                        "power_w": _num(parts[2]),
                        "clk_gr_mhz": _num(parts[3]),
                        "clk_mem_mhz": _num(parts[4]),
                        "util_gpu_pct": _num(parts[5]),
                        "util_mem_pct": _num(parts[6]),
                        "vram_used_mib": _num(parts[7]),
                        "vram_free_mib": _num(parts[8]),
                        "throttle": parts[9],
                    })
            if os.name == "nt" and tick % 5 == 1:
                w = query_windows_wddm_gpu_memory(self.target_pid)
                if w.get("available"):
                    self.wddm_samples.append(w)
            tick += 1
            wait = max(0.05, self.interval_s - (time.monotonic() - t0))
            self._stop.wait(wait)

    def summarize(self) -> dict[str, Any]:
        summary: dict[str, Any] = {"n_samples": len(self.samples)}
        if self.samples:
            def _agg(key: str) -> dict[str, Any] | None:
                vals = [s[key] for s in self.samples if isinstance(s.get(key), (int, float))]
                if not vals:
                    return None
                return {
                    "min": round(min(vals), 1),
                    "med": round(statistics.median(vals), 1),
                    "max": round(max(vals), 1),
                }
            for k in ("clk_gr_mhz", "clk_mem_mhz", "util_gpu_pct", "util_mem_pct", "vram_used_mib", "vram_free_mib", "power_w", "temp_c"):
                a = _agg(k)
                if a:
                    summary[k] = a
            summary["pstates"] = sorted({str(s["pstate"]) for s in self.samples})
            summary["throttle_reasons"] = sorted({str(s["throttle"]) for s in self.samples})
        if self.wddm_samples:
            ded_vals = []
            shr_vals = []
            for w in self.wddm_samples:
                tp = w.get("target_process")
                if isinstance(tp, dict):
                    ded_vals.append(float(tp.get("dedicated_mib", 0.0)))
                    shr_vals.append(float(tp.get("shared_mib", 0.0)))
            if ded_vals or shr_vals:
                summary["wddm_llama_dedicated_mib"] = {"min": min(ded_vals), "max": max(ded_vals)}
                summary["wddm_llama_shared_mib"] = {"min": min(shr_vals), "max": max(shr_vals)}
            last = self.wddm_samples[-1]
            summary["wddm_adapter_latest"] = last.get("adapter")
            summary["wddm_ram_latest"] = last.get("mem")
        return summary


# ---------------------------------------------------------------------------
# llama-server log parsing
# ---------------------------------------------------------------------------
_RE_CUDA_INIT = re.compile(r"ggml_cuda_init:\s+found\s+(\d+)\s+CUDA\s+devices?", re.I)
_RE_DEVICE_LINE = re.compile(r"Device\s+\d+:|ggml_cuda_init:", re.I)
_RE_CPU_FEATURES = re.compile(r"system_info:|AVX2\s*=")
_RE_OFFLOADED = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.I)
_RE_BUF_CUDA_MODEL = re.compile(r"\bCUDA0\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", re.I)
_RE_BUF_CPU_MODEL = re.compile(r"\bCPU(?:_Mapped)?\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", re.I)
_RE_BUF_CUDA_KV = re.compile(r"\bCUDA0\s+(?:KV|RS|SWA|recurrent|memory)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", re.I)
_RE_BUF_CUDA_COMPUTE = re.compile(r"\bCUDA0\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", re.I)
_RE_BUF_CUDA_OTHER = re.compile(r"\bCUDA0\s+(?:output|layer input|h_nextn)\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB", re.I)
_RE_GRAPHS_DISABLED = re.compile(r"disabling\s+CUDA\s+graphs", re.I)
_RE_GRAPHS_CAPTURE = re.compile(r"captur(e|ing)\s+CUDA\s+graph|graph_launch_chunk", re.I)
_RE_GRAPHS_UPDATE_FAIL = re.compile(r"re-instantiat|cannot be updated|cudaGraphExecUpdate", re.I)
_RE_GRAPHS_PROPS_CHANGED = re.compile(r"properties_changed|graph.*mismatch|node.*changed", re.I)
_RE_WARN_ERR = re.compile(r"\b(?:WARN|ERROR|WARNING|FAIL|OOM|failed to load)\b")


def parse_llama_log_metrics(text: str) -> dict[str, Any]:
    """Extract GPU offload, buffer sizes, CPU ISA, and CUDA graph debug counts from llama-server logs."""
    out: dict[str, Any] = {
        "cuda_devices": None,
        "device_lines": [],
        "cpu_features_line": None,
        "offloaded_layers": None,
        "total_layers": None,
        "cuda_model_mib": 0.0,
        "cpu_model_mib": 0.0,
        "cuda_kv_mib": 0.0,
        "cuda_compute_mib": 0.0,
        "cuda_other_mib": 0.0,
        "cuda_total_mib": 0.0,
        "cuda_graphs_disabled_lines": [],
        "cuda_graph_warmup_complete": 0,
        "cuda_graph_captures": 0,
        "cuda_graph_update_failures": 0,
        "cuda_graph_properties_changed": 0,
        "warnings_and_errors": [],
        "buffer_lines": [],
    }
    device_lines = out["device_lines"]
    buffer_lines = out["buffer_lines"]
    warnings_and_errors = out["warnings_and_errors"]
    graphs_disabled = out["cuda_graphs_disabled_lines"]

    # Whole-text C fastsearch pre-checks skip rare branch scans on every line.
    has_cpu_info = ("system_info:" in text) or ("AVX2" in text)
    has_graph = (
        ("graph" in text) or ("Graph" in text) or ("re-instantiat" in text)
        or ("cannot be updated" in text) or ("properties_changed" in text) or ("changed" in text)
    )
    has_warn = (
        ("WARN" in text) or ("ERROR" in text) or ("FAIL" in text)
        or ("OOM" in text) or ("failed to load" in text)
    )
    has_offloaded = ("offloaded" in text) or ("OFFLOADED" in text)
    has_cuda_init = ("ggml_cuda_init:" in text) or ("Device " in text) or ("device " in text)
    has_buf = ("buffer size =" in text) or ("MoE cache size =" in text)

    cuda_model = 0.0
    cpu_model = 0.0
    cuda_kv = 0.0
    cuda_compute = 0.0
    cuda_other = 0.0

    for raw in text.splitlines():
        if not raw:
            continue
        if has_buf:
            bidx = raw.find("buffer size =")
            midx = raw.find("MoE cache size =") if bidx == -1 else -1
            if midx != -1:
                s = raw.strip()
                buffer_lines.append(s[:200])
                tail = raw[midx + 16:].split(None, 2)
                if len(tail) >= 2 and tail[1].lower() == "mib" and ("CUDA0" in raw[:midx] or "cuda0" in raw[:midx]):
                    try:
                        cuda_other += float(tail[0])
                    except ValueError:
                        pass
            elif bidx != -1:
                s = raw.strip()
                buffer_lines.append(s[:200])
                tail = raw[bidx + 13:].split(None, 2)
                val = None
                if len(tail) >= 2 and tail[1].lower() == "mib":
                    try:
                        val = float(tail[0])
                    except ValueError:
                        val = None
                if val is not None:
                    head = raw[:bidx]
                    if "CUDA0" in head or "cuda0" in head:
                        parts = head.rsplit(None, 2)
                        if len(parts) >= 2 and parts[-2].upper() == "CUDA0":
                            k = parts[-1].lower()
                            if k == "model":
                                cuda_model += val
                            elif k in ("kv", "rs", "swa", "recurrent", "memory"):
                                cuda_kv += val
                            elif k == "compute":
                                if val > cuda_compute:
                                    cuda_compute = val
                            elif k in ("output", "h_nextn"):
                                cuda_other += val
                        elif "layer input" in head.lower() and _RE_BUF_CUDA_OTHER.search(s):
                            cuda_other += val
                    elif "CPU" in head or "cpu" in head:
                        parts = head.rsplit(None, 2)
                        if len(parts) >= 2 and parts[-1].lower() == "model" and parts[-2].upper() in ("CPU", "CPU_MAPPED"):
                            cpu_model += val
                if not (has_cpu_info or has_graph or has_warn):
                    continue

        if has_cuda_init:
            if "ggml_cuda_init:" in raw:
                s = raw.strip()
                if " found " in s:
                    m = _RE_CUDA_INIT.search(s)
                    if m:
                        out["cuda_devices"] = int(m.group(1))
                if len(device_lines) < 8:
                    device_lines.append(s[:220])
            elif len(device_lines) < 8 and ("Device " in raw or "device " in raw):
                s = raw.strip()
                if _RE_DEVICE_LINE.search(s):
                    device_lines.append(s[:220])

        if has_offloaded and ("offloaded" in raw or "OFFLOADED" in raw):
            idx = raw.find("offloaded ")
            matched = False
            if idx != -1 and "layers to GPU" in raw:
                tok = raw[idx + 10:].split(None, 1)[0]
                if "/" in tok:
                    a, b = tok.split("/", 1)
                    if a.isdigit() and b.isdigit():
                        out["offloaded_layers"] = int(a)
                        out["total_layers"] = int(b)
                        matched = True
            if not matched:
                m = _RE_OFFLOADED.search(raw)
                if m:
                    out["offloaded_layers"] = int(m.group(1))
                    out["total_layers"] = int(m.group(2))

        if has_cpu_info and ("system_info:" in raw or "AVX2" in raw):
            s = raw.strip()
            if _RE_CPU_FEATURES.search(s):
                out["cpu_features_line"] = s[:260]

        if has_graph and (
            "graph" in raw or "Graph" in raw or "re-instantiat" in raw
            or "cannot be updated" in raw or "properties_changed" in raw or "changed" in raw
        ):
            s = raw.strip()
            if ("disabling" in s or "Disabling" in s) and _RE_GRAPHS_DISABLED.search(s):
                graphs_disabled.append(s[:200])
            if "CUDA graph warmup complete" in s:
                out["cuda_graph_warmup_complete"] += 1
            if _RE_GRAPHS_CAPTURE.search(s):
                out["cuda_graph_captures"] += 1
            if _RE_GRAPHS_UPDATE_FAIL.search(s):
                out["cuda_graph_update_failures"] += 1
            if _RE_GRAPHS_PROPS_CHANGED.search(s):
                out["cuda_graph_properties_changed"] += 1

        if has_warn and len(warnings_and_errors) < 25 and (
            "WARN" in raw or "ERROR" in raw or "FAIL" in raw or "OOM" in raw or "failed to load" in raw
        ):
            s = raw.strip()
            if _RE_WARN_ERR.search(s):
                warnings_and_errors.append(s[:220])

    out["cuda_total_mib"] = round(cuda_model + cuda_kv + cuda_compute + cuda_other, 2)
    out["cuda_model_mib"] = round(cuda_model, 2)
    out["cpu_model_mib"] = round(cpu_model, 2)
    out["cuda_kv_mib"] = round(cuda_kv, 2)
    out["cuda_compute_mib"] = round(cuda_compute, 2)
    out["cuda_other_mib"] = round(cuda_other, 2)
    return out


def extract_latest_server_log_block(log_path: Path) -> str:
    if not log_path.is_file():
        return ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as f:
            if size > 512 * 1024:
                f.seek(size - 512 * 1024)
            text = f.read().decode("utf-8", errors="replace")
        idx = text.rfind("==== start ")
        return text[idx:] if idx >= 0 else text[-24000:]
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# HTTP streaming benchmark & ITL statistics
# ---------------------------------------------------------------------------
def http_get_json(port: int, path: str, timeout: float = 3.0) -> tuple[int | None, Any]:
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw[:2000]
    except Exception as exc:
        return None, str(exc)


def compute_itl_stats(token_times: list[float], t_start: float) -> dict[str, Any]:
    if not token_times:
        return {"n_chunks": 0, "ttft_ms": None}
    ttft_ms = round((token_times[0] - t_start) * 1000.0, 1)
    itls = [round((token_times[i] - token_times[i - 1]) * 1000.0, 1) for i in range(1, len(token_times))]
    res: dict[str, Any] = {
        "n_chunks": len(token_times),
        "ttft_ms": ttft_ms,
        "first_16_itl_ms": itls[:16],
    }
    if itls:
        sorted_itls = sorted(itls)
        p95_idx = min(len(sorted_itls) - 1, int(round(0.95 * (len(sorted_itls) - 1))))
        res["itl_min_ms"] = sorted_itls[0]
        res["itl_p50_ms"] = round(statistics.median(sorted_itls), 1)
        res["itl_p95_ms"] = sorted_itls[p95_idx]
        res["itl_max_ms"] = sorted_itls[-1]
        res["wall_decode_tps"] = round(len(itls) / max(1e-6, (token_times[-1] - token_times[0])), 2)
    return res


def check_output_coherence(text: str) -> dict[str, Any]:
    """Lightweight sanity check flagging degenerate repetition or garbled token soup."""
    clean = " ".join((text or "").split())
    if not clean:
        return {"ok": False, "reason": "empty"}
    if "\ufffd" in clean:
        return {"ok": False, "reason": "replacement-chars"}
    words = re.findall(r"[A-Za-z0-9_']+", clean.lower())
    if len(words) < 6:
        return {"ok": False, "reason": "too-few-words"}
    alpha_ratio = sum(1 for ch in clean if ch.isalpha() or ch.isspace()) / max(1, len(clean))
    if alpha_ratio < 0.55:
        return {"ok": False, "reason": f"low-alpha({alpha_ratio:.2f})"}
    uniq_ratio = len(set(words)) / max(1, len(words))
    if len(words) >= 16 and uniq_ratio < 0.25:
        return {"ok": False, "reason": f"repetitive({uniq_ratio:.2f})"}
    return {"ok": True, "reason": "ok"}


def stream_benchmark(
    port: int,
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 120.0,
    decode_budget_s: float = 45.0,
    target_pid: int | None = None,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    sampler = TelemetrySampler(target_pid=target_pid)
    sampler.start()
    token_times: list[float] = []
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    error: str | None = None
    truncated_by_budget = False
    t_start = time.perf_counter()

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            endpoint,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            error = f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:400]}"
        else:
            first_tok_t: float | None = None
            sample_parts: list[str] = []
            sample_chars = 0
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("timings"), dict):
                    timings = obj["timings"]
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]

                tok_text = ""
                if "content" in obj and obj["content"]:
                    tok_text = str(obj["content"])
                elif obj.get("choices"):
                    delta = (obj["choices"][0] or {}).get("delta") or {}
                    tok_text = str(delta.get("content") or delta.get("reasoning_content") or "")
                if tok_text:
                    if sample_chars < 280:
                        sample_parts.append(tok_text)
                        sample_chars += len(tok_text)
                    now = time.perf_counter()
                    token_times.append(now)
                    if first_tok_t is None:
                        first_tok_t = now
                    elif (now - first_tok_t) >= decode_budget_s and len(token_times) >= 6:
                        truncated_by_budget = True
                        break
    except Exception as exc:
        error = str(exc)
    finally:
        try:
            conn.close()
        except Exception:
            pass
        telemetry = sampler.stop()

    wall_s = round(time.perf_counter() - t_start, 2)
    itl = compute_itl_stats(token_times, t_start)
    sample_text = "".join(sample_parts)[:280] if "sample_parts" in locals() else ""
    coherence = check_output_coherence(sample_text) if sample_text else None
    return {
        "endpoint": endpoint,
        "wall_s": wall_s,
        "truncated_by_budget": truncated_by_budget,
        "error": error,
        "timings": timings,
        "usage": usage,
        "itl": itl,
        "telemetry": telemetry,
        "sample_text": sample_text,
        "coherence": coherence,
    }


def make_prompt(approx_tokens: int) -> str:
    unit = "Explain how CPU caches, TLBs, and GPU memory controllers handle tiled matrix multiplication. "
    repeats = max(1, round(approx_tokens / 18))
    return (unit * repeats).strip() + "\n\nAnswer concisely in numbered points."


# ---------------------------------------------------------------------------
# Child environment & A/B isolation runner
# ---------------------------------------------------------------------------
def build_clean_env(bin_dir: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for k in list(env.keys()):
        if re.fullmatch(r"GGML_CUDA_DISABLE_(GRAPHS|FUSION)", k, re.I):
            del env[k]
    sep = ";" if os.name == "nt" else ":"
    path_key = "Path" if os.name == "nt" else "PATH"
    existing_parts: list[str] = []
    for k in list(env.keys()):
        if (os.name == "nt" and k.lower() == "path") or (os.name != "nt" and k == "PATH"):
            path_key = k
            if env[k]:
                existing_parts.append(env[k])
            del env[k]

    prepend = [str(bin_dir)]
    if os.name == "nt":
        for k, v in os.environ.items():
            if v and (k.upper() == "CUDA_PATH" or k.upper().startswith("CUDA_PATH_V")):
                cand = Path(v) / "bin"
                if cand.is_dir():
                    prepend.append(str(cand))
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_root.is_dir():
            for d in sorted(cuda_root.iterdir(), reverse=True):
                b = d / "bin"
                if b.is_dir():
                    prepend.append(str(b))

    merged: list[str] = []
    seen: set[str] = set()
    for chunk in [*prepend, *existing_parts]:
        for entry in chunk.split(sep):
            e = entry.strip()
            if not e:
                continue
            key = e.lower() if os.name == "nt" else e
            if key not in seen:
                seen.add(key)
                merged.append(e)
    env[path_key] = sep.join(merged)
    if extra_env:
        env.update(extra_env)
    return env


def wait_server_ready(proc: subprocess.Popen[bytes], port: int, timeout_s: float = 240.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, f"exited early code={proc.returncode}"
        status, _ = http_get_json(port, "/health", timeout=2.0)
        if status == 200:
            return True, "ok"
        time.sleep(0.4)
    return False, "health timeout"


def find_dspark_draft(model_path: Path | None) -> Path | None:
    if not model_path or not model_path.parent.is_dir():
        return None
    cands = sorted(
        (p for p in model_path.parent.iterdir() if p.is_file() and re.match(r"^dspark[-_]?inkling.*\.gguf$", p.name, re.I)),
        key=lambda p: ("mainline" not in p.name.lower(), p.name.lower()),
    )
    return cands[0] if cands else None


def build_ab_cases(ctx: int, threads: int, model_path: Path | None = None) -> list[dict[str, Any]]:
    base_common = [
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "--no-ui",
        "--jinja",
        "-fit", "off",
        "--no-op-offload",
        "--load-mode", "none",
        "-ub", "512",
    ]
    op_offload_common = [
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "--no-ui",
        "--jinja",
        "-fit", "off",
        "--op-offload",
        "--load-mode", "none",
        "-b", "2048",
    ]
    cases = [
        {
            "id": "A0_ui_exact",
            "desc": "Exact UI Inkling 2 Mini flags (ngram-4 spec, CUDA graphs ON, 9 core GPU layers, Q4_0 KV) + GRAPH_DEBUG",
            "args": [*base_common, "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", DEFAULT_INKLING_MINI_OT,
                     "--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "4"],
            "env": {"GGML_CUDA_GRAPH_DEBUG": "1"},
        },
        {
            "id": "A1_no_spec",
            "desc": "Disable speculative decoding (isolates ngram-4 / T=5 spec verify)",
            "args": [*base_common, "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", DEFAULT_INKLING_MINI_OT],
            "env": {"GGML_CUDA_GRAPH_DEBUG": "1"},
        },
        {
            "id": "A2_no_cuda_graphs",
            "desc": "Disable CUDA graphs (isolates Pascal sm_61 CUDA graph overhead/re-capture)",
            "args": [*base_common, "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", DEFAULT_INKLING_MINI_OT],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A3_no_fusion",
            "desc": "Disable CUDA fusion (isolates inkling2.cu / fusion.cu kernels)",
            "args": [*base_common, "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", DEFAULT_INKLING_MINI_OT],
            "env": {"GGML_CUDA_DISABLE_FUSION": "1"},
        },
        {
            "id": "A4_core4_c4096",
            "desc": "Only 4 core MoE layers on GPU + ctx 4096 (~2+ GB less VRAM; isolates WDDM PCIe spill)",
            "args": [*base_common, "-c", "4096", "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", CORE4_INKLING_MINI_OT],
            "env": {},
        },
        {
            "id": "A5_all_cpu_moe_c4096",
            "desc": "ALL MoE experts on CPU + ctx 4096 (isolates CPU MoE kernel vs GPU MoE / VRAM)",
            "args": [*base_common, "-c", "4096", "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", ALL_CPU_MOE_OT],
            "env": {},
        },
        {
            "id": "A6_core4_f16kv",
            "desc": "4 core GPU layers + F16 KV cache (isolates Q4_0 KV / fattn-vec)",
            "args": [*base_common, "-c", "4096", "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                     "-ot", CORE4_INKLING_MINI_OT],
            "env": {},
        },
        {
            "id": "A7_core4_t4",
            "desc": "4 core GPU layers + -t 4 -tb 8 (isolates CPU thread oversubscription)",
            "args": [*base_common, "-c", "4096", "-t", "4", "-tb", "8", "-ctk", "q4_0", "-ctv", "q4_0",
                     "-ot", CORE4_INKLING_MINI_OT],
            "env": {},
        },
        {
            "id": "A8_new_ui_default",
            "desc": "Static 4 core GPU layers, F16 KV, Pascal CUDA graphs OFF, --no-op-offload",
            "args": [*base_common, "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                     "-ot", CORE4_INKLING_MINI_OT],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A9_op_offload_f16kv",
            "desc": "Static 4 core GPU layers, F16 KV, graphs OFF, WITH --op-offload (GPU prefill)",
            "args": [
                "-ngl", "99", "-fa", "on", "-np", "1", "--no-ui", "--jinja", "-fit", "off",
                "--load-mode", "none", "-ub", "512",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", CORE4_INKLING_MINI_OT,
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_OP_OFFLOAD_MIN_BATCH": "32"},
        },
        {
            "id": "A10_moe_cache_2048_c80",
            "desc": "Dynamic 2048 MiB GPU MoE cache (cpu_share=0.80) + F16 KV + --no-op-offload + graphs OFF",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0.80",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 24,
        },
        {
            "id": "A11_moe_cache_2048_c50",
            "desc": "Dynamic 2048 MiB GPU MoE cache (cpu_share=0.50) + F16 KV + --no-op-offload + graphs OFF",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0.50",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 24,
        },
        {
            "id": "A12_moe_cache_2048_c80_ngram",
            "desc": "Dynamic 2048 MiB MoE cache (cpu_share=0.80) + ngram-mod + F16 KV + --no-op-offload + graphs OFF",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0.80",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 24,
        },
        {
            "id": "A13_hybrid_core4_cache1024",
            "desc": "Hybrid: static 4 core GPU layers + 1024 MiB MoE cache (cpu_share=0.80) + F16 KV + --no-op-offload",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.80",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 24,
        },
        {
            "id": "A14_core4_ngram_mod",
            "desc": "Static 4 core GPU layers + ngram-mod spec decode + F16 KV + --no-op-offload + graphs OFF",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", CORE4_INKLING_MINI_OT,
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A15_moe_cache_2560_c0",
            "desc": "Dynamic 2560 MiB GPU MoE cache (cpu_share=0.0, pure GPU hits/uploads) + F16 KV + --no-op-offload",
            "args": [
                *base_common,
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "f16", "-ctv", "f16",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "2560", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 24,
        },
        {
            "id": "A16_op_offload_ub1024_cache1792_c0",
            "desc": "#33256 --op-offload + -ub 1024 + Q4_0 KV (#31234) + 1792 MiB in-graph MoE cache (#33963/#33130/#33473) cpu_share=0",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "1792", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A17_op_offload_ub2048_cache1408_c0",
            "desc": "#33256 --op-offload + -ub 2048 (max prefill) + Q4_0 KV + 1408 MiB cache + #33473 borrowed scratch cpu_share=0",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "1408", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A18_op_offload_ub1024_cache2560_c0",
            "desc": "#33256 --op-offload + -ub 1024 + Q4_0 KV + 2560 MiB in-graph MoE cache (for >=7 GiB free VRAM) cpu_share=0",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "2560", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A19_op_offload_ub1024_cache1792_c50",
            "desc": "#33256 --op-offload + -ub 1024 + Q4_0 KV + 1792 MiB staged dedup MoE cache cpu_share=0.50",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "1792", "--moe-cache-cpu-share", "0.50",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A20_op_offload_ub1024_cache1792_c80",
            "desc": "#33256 --op-offload + -ub 1024 + Q4_0 KV + 1792 MiB staged dedup MoE cache cpu_share=0.80",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "1792", "--moe-cache-cpu-share", "0.80",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A21_op_offload_ub2048_core4_q4kv",
            "desc": "#33256 --op-offload + -ub 2048 + Q4_0 KV + static 4 core GPU layers + ngram-mod (no MoE cache)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A23_op_offload_ub2048_core4_borrow384_c80",
            "desc": "A21 + #33473 borrow idle -ub 2048 prefill scratch (~750+ MiB) + 384 MiB cache c80 + idle H2D DMA/SMs",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "384", "--moe-cache-cpu-share", "0.80",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A24_op_offload_ub2048_core4_q8kv",
            "desc": "A21 + Q8_0 KV (uses ~140 MiB free VRAM + idle GDDR5 BW to cut Q4_0 KV dequant decode overhead)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A25_op_offload_ub2048_core4_q8kv_borrow256_c80",
            "desc": "A21 + Q8_0 KV + #33473 borrowed -ub 2048 scratch + 256 MiB cache c80 (fits inside ~540 MiB free VRAM)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.80",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A26_op_offload_ub2048_core5_q4kv",
            "desc": "A21 + 5th static core GPU layer blk.10 (cuts 3 CPU virtual layers/tok + 1.64 GiB prefill PCIe; needs >=5.6 GiB free)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
        },
        {
            "id": "A27_op_offload_ub2048_core4_borrow_only_c80",
            "desc": "Part 2: A21 + --moe-cache-mib -1 (0 MiB extra VRAM, loop-priority borrow of ~950 MiB prefill scratch) + c80 + Copy Engine prefetch",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.80",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A28_op_offload_ub2048_core4_q4kv_no_host_prefetch",
            "desc": "A21 control with GGML_SCHED_HOST_PREFETCH=0 (isolates Part 2 Copy Engine async H2D prefill speedup vs A21)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_SCHED_HOST_PREFETCH": "0"},
        },
        {
            "id": "A29_op_offload_ub2048_core4_borrow_only_c72",
            "desc": "Full GP104: multi-group tiered borrow (-1, all 48 virtual layers) + c72 DDR4/PCIe equilibrium + H2D/D2H dual Copy Engines",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.72",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A30_op_offload_ub2048_core4_q8kv_borrow_only_c72",
            "desc": "Full GP104 + Q8_0 KV: multi-group tiered borrow (-1) + c72 + D2H Copy Engine (default GGML_SCHED_HOST_PREFETCH=0)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.72",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A31_best_a28_a30_core4_q8kv_cache512_c72",
            "desc": "Best of A28+A30: GGML_SCHED_HOST_PREFETCH=0 (195+ t/s PP) + Q8_0 KV + 512 MiB persistent cache + borrowed scratch + c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE4_INKLING_MINI_OT,
                "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.72",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A32_best_a28_a30_core5_q8kv_borrow_c72",
            "desc": "Best of A28+A30+A26: GGML_SCHED_HOST_PREFETCH=0 + core5 + Q8_0 KV + borrow-only (-1) + c72 (~5.6 GiB ded)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.72",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A33_best_a28_a30_core5_q8kv_cache256_c72",
            "desc": "Max GP104 (>=6.2 GiB free): GGML_SCHED_HOST_PREFETCH=0 + core5 + Q8_0 KV + 256 MiB persistent cache + borrowed scratch + c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.72",
                "--spec-type", "ngram-mod",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A34_nospec_lossless_core5_q8kv_cache256_c72",
            "desc": "No-spec 100% lossless: core5 + Q8_0 KV + 256 MiB cache + borrow c72 + AVX2 SiTU + flat CPU mul_mat_id",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A35_nospec_lossless_core6_q8kv_borrow_c72",
            "desc": "No-spec 100% lossless max-GPU: core6 (18/48 virt layers on GPU) + Q8_0 KV + borrow-only c72 + AVX2 SiTU",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE6_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A36_nospec_dynk_p80_k3_core5_q8kv_cache256_c72",
            "desc": "No-spec Cache-Aware Dynamic-k (top_p=0.80, min_k=3, free hits kept) + core5 + Q8_0 KV + 256 MiB cache c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.80", "LLAMA_MOE_DYN_MIN_K": "3"},
            "warmup_tokens": 128,
        },
        {
            "id": "A37_nospec_dynk_p72_k3_core5_q8kv_cache256_c72",
            "desc": "No-spec Cache-Aware Dynamic-k (top_p=0.72, min_k=3, free hits kept) + core5 + Q8_0 KV + 256 MiB cache c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE5_INKLING_MINI_OT,
                "--moe-cache-mib", "256", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.72", "LLAMA_MOE_DYN_MIN_K": "3"},
            "warmup_tokens": 128,
        },
        {
            "id": "A38_nospec_dynk_p65_k2_core6_q8kv_borrow_c72",
            "desc": "No-spec 2x-target: Cache-Aware Dynamic-k (top_p=0.65, min_k=2, free hits kept) + core6 + Q8_0 KV + borrow c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE6_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.65", "LLAMA_MOE_DYN_MIN_K": "2"},
            "warmup_tokens": 128,
        },
        {
            "id": "A39_vram2x_dyn12_3584_q8kv_p65_k2_c72",
            "desc": "2x VRAM efficiency: Dynamic Core-12 (core0 + 3584 MiB persistent + ~850 MiB T<=2 borrow + n_zero=0) + Q8_0 KV + dynk p65 k2 c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.65", "LLAMA_MOE_DYN_MIN_K": "2"},
            "warmup_tokens": 128,
        },
        {
            "id": "A40_vram2x_dyn12_3840_q4kv_p65_k2_c72",
            "desc": "2x VRAM efficiency max-slots: Dynamic Core-12 (3840 MiB persistent + ~850 MiB T<=2 borrow + n_zero=0) + Q4_0 KV + dynk p65 k2 c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3840", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.65", "LLAMA_MOE_DYN_MIN_K": "2"},
            "warmup_tokens": 128,
        },
        {
            "id": "A41_vram2x_dyn12_3584_q8kv_p72_k3_c72",
            "desc": "2x VRAM efficiency high-fidelity: Dynamic Core-12 (3584 MiB + ~850 MiB borrow + n_zero=0) + Q8_0 KV + dynk p72 k3 c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1", "LLAMA_MOE_DYN_TOP_P": "0.72", "LLAMA_MOE_DYN_MIN_K": "3"},
            "warmup_tokens": 128,
        },
        {
            "id": "A42_vram2x_dyn12_3584_q8kv_lossless_c72",
            "desc": "2x VRAM efficiency 100% lossless (exact k=8): Dynamic Core-12 (3584 MiB + ~850 MiB borrow + n_zero=0) + Q8_0 KV + c72",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3584", "--moe-cache-cpu-share", "0.72",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        },
        {
            "id": "A43_30tps_core7_ingraph_k4_outer3",
            "desc": "30tps: core7 (21/48 exact k=8) + zero-sync #33963 in-graph borrowed blk.13..17 (k=4) + pure CPU outer (k=3)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "4",
                "LLAMA_MOE_DECODE_K_OUTER": "3",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A44_30tps_core6_cache512_ingraph_k3_outer2",
            "desc": "30tps: core6 (18/48 exact k=8) + 512M+borrow #33963 zero-sync in-graph blk.12..17 (k=3) + pure CPU outer (k=2)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE6_INKLING_MINI_OT,
                "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "3",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A45_30tps_core7_ingraph_p0k2_p1k3_p2k4_outer2",
            "desc": "30tps progressive-loop: core7 (k=8) + #33963 zero-sync blk.13..17 (pass0=k2, pass1=k3, pass2=k4) + CPU outer (k=2)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "4",
                "LLAMA_MOE_DECODE_K_PASS0": "2",
                "LLAMA_MOE_DECODE_K_PASS1": "3",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A46_30tps_core6_cache512_ingraph_k4_outer4",
            "desc": "30tps high-fidelity: core6 (k=8) + 512M+borrow #33963 zero-sync blk.12..17 (k=4) + CPU outer (k=4)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE6_INKLING_MINI_OT,
                "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "4",
                "LLAMA_MOE_DECODE_K_OUTER": "4",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A47_30tps_core6_cache512_ingraph_lossless",
            "desc": "100% lossless zero-sync #33963 control: core6 + 512M+borrow #33963 in-graph blk.12..17 (k=8) + CPU outer (k=8)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE6_INKLING_MINI_OT,
                "--moe-cache-mib", "512", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A48_30tps_core7_ingraph_k2_outer2",
            "desc": "30tps max-velocity: core7 (21/48 exact k=8) + #33963 zero-sync blk.13..17 (k=2) + CPU outer (k=2)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A49_a48_plus_fused_situ",
            "desc": "A48 + 100% lossless fused AVX2 CPU SiTU (108 barriers -> 12 on outer CPU layers)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A50_a48_plus_pascal_graphs",
            "desc": "A48 + Pascal sm_61 CUDA Graphs on the contiguous 36-layer GPU core (~1080 WDDM launches -> 1 launch)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A51_a48_plus_cache_affinity_06",
            "desc": "A48 + in-graph GPU Cache-Affinity Routing (bonus=0.06 on g.dev.map, unbiased weights, slashes PCIe misses)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_DISABLE_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A52_30tps_a48_graphs_affinity_06",
            "desc": "30tps STACK: A48 + Fused CPU SiTU + Pascal CUDA Graphs + GPU Cache-Affinity Routing (bonus=0.06)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A53_30tps_a48_graphs_affinity_06_gpu_p0k4",
            "desc": "30tps STACK+: A52 + static core7 Pass 0 k=4 (Pass 1 & 2 exact k=8; trims ~1.5 ms GDDR5)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
                "LLAMA_MOE_DECODE_K_GPU_PASS0": "4",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A54_30tps_pure_gpu_48L_single_graph",
            "desc": "NUCLEAR 1-GRAPH: ALL 48 virtual layers on GPU (core7 + #33963 Tier-1/2 borrow-all + affinity=0.08 + 1 Pascal CUDA Graph, 0 CPU splits)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "LLAMA_MOE_CACHE_BORROW_ALL": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.08",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
            },
            "warmup_tokens": 128,
        },
        # --- 50 tok/s BREAKTHROUGH (no spec decode, no lower quant) ---
        # A55: pure silicon isolation on full 48L (A53 + Pascal NVFP4 MMVQ weight-scale epilogue folding, 100% lossless)
        {
            "id": "A55_50tps_a53_pascal_fusion",
            "desc": "50tps ISOLATE FUSION: A53 (48L) + GGML_CUDA_ALLOW_PASCAL_FUSION=1 (folds ~350+ NVFP4 weight-scale kernels/tok, 100% lossless)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
                "LLAMA_MOE_DECODE_K_GPU_PASS0": "4",
            },
            "warmup_tokens": 128,
        },
        # A56: Test-time loop depth = 2 (36 virtual layers, preserves 1 full loop refinement pass, -25% KV & compute)
        {
            "id": "A56_50tps_loop2_core7_k2_fusion_graphs",
            "desc": "50tps LOOP2 (36L): n_passes=2 + core7 + Q8 KV + Pascal fusion + graphs + #33963 affinity=0.06 + k=2/p0g=4",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
                "LLAMA_MOE_DECODE_K_GPU_PASS0": "4",
            },
            "warmup_tokens": 128,
        },
        # A57: Loop depth = 2 + core8 (blk.6..13 static!) via -ub 1024 + k_outer=1, k_core=2, k_gpu=4
        {
            "id": "A57_50tps_loop2_core8_ub1024_k1o_k2c_k4g",
            "desc": "50tps LOOP2 MAX (36L): n_passes=2 + core8 (blk.6..13) + -ub 1024 + Pascal fusion/graphs + k_outer=1/core=2/gpu=4",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE8_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.08",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "1",
                "LLAMA_MOE_DECODE_K_GPU": "4",
            },
            "warmup_tokens": 128,
        },
        # A58: Loop depth = 1 (full 24 physical MoE layers, TENSOR_SKIP frees +108 MiB loop_ctrl + 172 MiB KV -> core8 at -ub 2048!)
        # Static core8 keeps FULL lossless k=8; blk.0..5 & blk.14..17 run in #33963 GPU graph; only blk.18..23 on CPU (1 split!).
        {
            "id": "A58_50tps_loop1_core8_k2_gpu8_fusion_graphs",
            "desc": "50tps+ LOOP1 (24L): n_passes=1 (TENSOR_SKIP loop_ctrl) + core8 FULL k=8 GPU + k_host=2 + 1 CPU split + Pascal fusion/graphs",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE8_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.08",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        # A59: Loop depth = 1 + core8 + k_gpu=4, k_host=2 (targeting 60+ tok/s decode & ~500 t/s prefill!)
        {
            "id": "A59_50tps_loop1_core8_k2_gpu4_fusion_graphs",
            "desc": "60tps+ LOOP1 FAST (24L): A58 + k_gpu=4 on static core8 (targets 60+ t/s decode, ~500 t/s prefill)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE8_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.08",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_MOE_DECODE_K_GPU": "4",
            },
            "warmup_tokens": 128,
        },
        # A60: ULTIMATE 1-GRAPH (24L): n_passes=1 + core9 (blk.6..14 static!) + -ub 1024 + BORROW_ALL -> ALL 24 layers in 1 Pascal CUDA Graph!
        {
            "id": "A60_50tps_loop1_core9_ub1024_pure_gpu_1graph",
            "desc": "65tps+ PURE-GPU 1-GRAPH (24L): n_passes=1 + core9 (blk.6..14) + -ub 1024 + BORROW_ALL + fusion + 1 Pascal CUDA Graph (0 CPU splits)",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE9_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_BORROW_ALL": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.08",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_MOE_DECODE_K_GPU": "4",
            },
            "warmup_tokens": 128,
        },
        # --- TRUE NVFP4 #33963 + WARM-LOCK HIT-ONLY (ZERO WDDM SPILL, 50-85+ tok/s) ---
        # A61: FULL 48L (n_passes=3!) + zero-spill core0 + 3072 MiB persistent #33963 NVFP4 cache (~35 hot experts/layer)
        # + Warm-Lock Hit-Only (min_warm=16) -> 0 PCIe misses, 0 CPU splits, 1 single Pascal CUDA Graph!
        {
            "id": "A61_50tps_48L_core0_cache3072_warmlock16_k2",
            "desc": "50tps 48L 1-GRAPH: FULL 48L + core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + k=2 + Pascal fusion/graphs (0 PCIe, 0 CPU splits)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "16",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        # A62: 36L (n_passes=2, 1 full loop pass preserved!) + zero-spill core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16)
        {
            "id": "A62_50tps_loop2_core0_cache3072_warmlock16_k2",
            "desc": "60tps+ 36L 1-GRAPH: n_passes=2 + core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + k=2 + Pascal fusion/graphs (0 PCIe, 0 CPU splits)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "16",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        # A63: 24L (n_passes=1) + zero-spill core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + HIGH-QUALITY k=4 everywhere!
        {
            "id": "A63_50tps_loop1_core0_cache3072_warmlock16_k4",
            "desc": "70tps+ 24L 1-GRAPH HQ: n_passes=1 + core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + k=4 everywhere (0 PCIe, 0 CPU splits)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "16",
                "LLAMA_MOE_DECODE_K": "4",
            },
            "warmup_tokens": 128,
        },
        # A64: 24L (n_passes=1) + zero-spill core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + k=2 (80+ tok/s speed king!)
        {
            "id": "A64_50tps_loop1_core0_cache3072_warmlock16_k2",
            "desc": "80tps+ 24L 1-GRAPH MAX: n_passes=1 + core0 + 3072 MiB NVFP4 #33963 + Warm-Lock(16) + k=2 + Pascal fusion/graphs",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "16",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        # A65: Zero-spill 24L pure-DDR4 control (core7 + --moe-cache-mib 0: 30 GB/s DDR4 beats 12 GB/s PCIe on 1x layers, unconstrained top-k!)
        {
            "id": "A65_50tps_loop1_core7_nocache_k1h_k4g",
            "desc": "55tps+ 24L UNCONSTRAINED DDR4: n_passes=1 + core7 (zero WDDM spill) + no cache (30 GB/s AVX2 DDR4) + k_host=1/k_gpu=4",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "1",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_MOE_DECODE_K_GPU": "4",
            },
            "warmup_tokens": 128,
        },
        # A66: True NVFP4 #33963 re-test of A55 (48L, core7, borrow-only, affinity=0.06, NO warm-lock) now that NVFP4 scale fill works!
        {
            "id": "A66_50tps_48L_a55_true_nvfp4_ingraph",
            "desc": "48L TRUE NVFP4 #33963: A55 re-test with newly unlocked NVFP4 in-graph lookup/fill + real Pascal CUDA graphs + real affinity=0.06",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", CORE7_INKLING_MINI_OT,
                "--moe-cache-mib", "-1", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "LLAMA_MOE_CACHE_LOOPED_ONLY": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.06",
                "LLAMA_MOE_DECODE_K_CORE": "2",
                "LLAMA_MOE_DECODE_K_OUTER": "2",
                "LLAMA_MOE_DECODE_K_GPU_PASS0": "4",
            },
            "warmup_tokens": 128,
        },
        # --- COHERENT FULL-48L (n_passes=3) + SAME-STREAM #33963 + FUSED 1-KERNEL cache_bias ---
        # Eliminates ~672 WDDM cross-stream cudaStreamWaitEvent flushes/tok & ~384 warm-lock ops/tok.
        {
            "id": "A67_coh_48L_core0_cache3072_warmlock24_k2_samestream",
            "desc": "COHERENT 48L 1-GRAPH: FULL 48L (3x) + core0 + 3072 MiB NVFP4 #33963 + SAME_STREAM + fused cache_bias(warm=24) + k=2",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A68_coh_48L_core0_cache3072_warmlock24_k4_samestream",
            "desc": "COHERENT 48L HQ (k=4): A67 with k=4 routed experts + full GPU shared expert on all 48 virtual layers",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "4",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A69_coh_48L_core0_cache3072_affinity10_k2_samestream",
            "desc": "COHERENT 48L UNCONSTRAINED: FULL 48L + soft fused affinity=0.10 (no hard warm-lock, all 128 experts reachable) + SAME_STREAM + single-pass",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_SINGLE_PASS": "1",
                "LLAMA_MOE_CACHE_AFFINITY_BONUS": "0.10",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A70_coh_48L_core0_cache3072_warmlock24_k1_samestream",
            "desc": "COHERENT 48L SPEED MAX: FULL 48L + k=1 routed + full GPU shared expert + Warm-Lock(24) + SAME_STREAM 1-Graph",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "1",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A71_coh_48L_core0_cache3328_q4kv_warmlock28_k2_samestream",
            "desc": "COHERENT 48L BIGGER CACHE: FULL 48L + Q4_0 KV (+184 MiB -> 3328 MiB cache, ~38 experts/L) + Warm-Lock(28) + k=2 + SAME_STREAM",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "28",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A72_coh_36L_loop2_core0_cache3072_warmlock24_k2_samestream",
            "desc": "COHERENCE PROBE 36L (2x): n_passes=2 + core0 + 3072 MiB NVFP4 #33963 + SAME_STREAM + Warm-Lock(24) + k=2 (verify sample_text!)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "2",
            },
            "warmup_tokens": 128,
        },
        # --- SPEED-OF-LIGHT COHERENT PUSH: 2-STAGE EXACT Q8_0 LM-HEAD SHORTLIST + PASS-0 MoE SKIP ---
        {
            "id": "A73_max_48L_shortlist4k_k2_warmlock24",
            "desc": "SOL 48L SHORTLIST: A67 + LLAMA_OUTPUT_SHORTLIST_K=4096 (exact 2-stage Q8_0 LM-head, -410 MiB / -2.1 ms/tok, 100% vocab)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A74_max_48L_shortlist4k_k1_warmlock24",
            "desc": "SOL 48L k=1 + SHORTLIST: A70 + LLAMA_OUTPUT_SHORTLIST_K=4096 (all 48L attention + MoE intact)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A75_max_48L_shortlist4k_skip_p0_k2_warmlock24",
            "desc": "SOL 48L SKIP-P0-MoE: A73 + LLAMA_INKLING_SKIP_MOE_PASS0=1 (48L attn+loop_ctrl intact, Pass 1/2+outer k=2 MoE)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "24",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
                "LLAMA_INKLING_SKIP_MOE_PASS0": "1",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A76_max_48L_shortlist4k_skip_p0_k1_q4kv",
            "desc": "SOL 48L MAX: FULL 48L + Q4_0 KV + 3328 MiB cache (~38 exp/L) + Warm-Lock(28) + k=1 + Shortlist(4096) + Skip-P0-MoE",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "28",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
                "LLAMA_INKLING_SKIP_MOE_PASS0": "1",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A77_max_36L_loop2_shortlist4k_k1_q4kv",
            "desc": "SOL 36L (2x) MAX PROBE: n_passes=2 + Q4_0 KV + 3328 MiB + Warm-Lock(28) + k=1 + Shortlist(4096) (verify coherence!)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_HIT_ONLY_MIN_WARM": "28",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
        # --- CALIBRATED 75 TOK/S PUSH: HALF-PRMT NVFP4 + 2-MICRO-KERNEL FAST_WARM_ROUTE (-576 KERNELS/TOK) ---
        {
            "id": "A78_75tps_48L_fastwarm_shortlist4k_k2",
            "desc": "CALIBRATED 48L k=2: FULL 48L + FAST_WARM_ROUTE (14->2 kernels/L) + Shortlist(4096) + half-PRMT NVFP4 (~46-52 t/s cal.)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q8_0", "-ctv", "q8_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_FAST_WARM_ROUTE": "1",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A79_75tps_48L_fastwarm_shortlist4k_skip_p0_k1_q4kv",
            "desc": "CALIBRATED 48L MAX: FULL 48L + Q4_0 KV + 3328 MiB + FAST_WARM_ROUTE + Shortlist(4096) + Skip-P0-MoE + k=1 (~54-62 t/s cal.)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_FAST_WARM_ROUTE": "1",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
                "LLAMA_INKLING_SKIP_MOE_PASS0": "1",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A80_75tps_36L_loop2_fastwarm_shortlist4k_k2_q4kv",
            "desc": "CALIBRATED 36L (2x) k=2: n_passes=2 + Q4_0 KV + 3328 MiB (~48 exp/L) + FAST_WARM_ROUTE + Shortlist(4096) (~64-72 t/s cal.)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_FAST_WARM_ROUTE": "1",
                "LLAMA_MOE_DECODE_K": "2",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
        {
            "id": "A81_75tps_36L_loop2_fastwarm_shortlist4k_k1_q4kv",
            "desc": "CALIBRATED 75tps TARGET (36L 2x): n_passes=2 + Q4_0 KV + 3328 MiB + FAST_WARM_ROUTE + Shortlist(4096) + k=1 (~70-78 t/s cal.)",
            "args": [
                *op_offload_common,
                "-ub", "2048",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "3328", "--moe-cache-cpu-share", "0.0",
            ],
            "env": {
                "LLAMA_INKLING_LOOP_PASSES": "2",
                "GGML_CUDA_ALLOW_PASCAL_GRAPHS": "1",
                "GGML_CUDA_ALLOW_PASCAL_FUSION": "1",
                "GGML_CUDA_CACHE_SAME_STREAM": "1",
                "LLAMA_MOE_CACHE_FAST_WARM_ROUTE": "1",
                "LLAMA_MOE_DECODE_K": "1",
                "LLAMA_OUTPUT_SHORTLIST_K": "4096",
            },
            "warmup_tokens": 128,
        },
    ]
    dspark = find_dspark_draft(model_path)
    if dspark is not None:
        cases.append({
            "id": "A22_op_offload_ub1024_cache1536_dspark",
            "desc": "#33256 --op-offload + -ub 1024 + Q4_0 KV + 1536 MiB in-graph MoE cache + DSpark n_max=1",
            "args": [
                *op_offload_common,
                "-ub", "1024",
                "-c", str(ctx), "-t", str(threads), "-tb", "16", "-ctk", "q4_0", "-ctv", "q4_0",
                "-ot", ALL_CPU_MOE_OT,
                "--moe-cache-mib", "1536", "--moe-cache-cpu-share", "0.0",
                "-md", str(dspark), "--spec-type", "draft-dspark", "--spec-draft-n-max", "1", "-ngld", "all",
            ],
            "env": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
            "warmup_tokens": 128,
        })
    return cases


def run_ab_case(
    case: dict[str, Any],
    *,
    server_path: Path,
    model_path: Path,
    port: int,
    prompt: str,
    n_predict: int,
    decode_budget_s: float,
) -> dict[str, Any]:
    cmd = [
        str(server_path),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        *case["args"],
    ]
    env = build_clean_env(server_path.parent, case.get("env"))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_file = DATA_DIR / f"profile_{case['id']}.log"

    t0 = time.perf_counter()
    with log_file.open("wb") as lf:
        kwargs: dict[str, Any] = {
            "cwd": str(server_path.parent),
            "stdout": lf,
            "stderr": subprocess.STDOUT,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, **kwargs)
        try:
            ok, reason = wait_server_ready(proc, port)
            load_s = round(time.perf_counter() - t0, 2)
            if not ok:
                bench = {"error": f"server start failed: {reason}"}
            else:
                warmup_n = int(case.get("warmup_tokens") or 4)
                stream_benchmark(
                    port,
                    "/completion",
                    {"prompt": "Explain CPU and GPU memory hierarchies briefly.", "n_predict": warmup_n, "temperature": 0, "cache_prompt": False, "stream": True},
                    timeout_s=90.0,
                    decode_budget_s=25.0,
                    target_pid=proc.pid,
                )
                bench = stream_benchmark(
                    port,
                    "/completion",
                    {
                        "prompt": prompt,
                        "n_predict": n_predict,
                        "temperature": 0,
                        "cache_prompt": False,
                        "stream": True,
                        "timings_per_token": True,
                    },
                    timeout_s=180.0,
                    decode_budget_s=decode_budget_s,
                    target_pid=proc.pid,
                )
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                kill_pid(proc.pid)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            time.sleep(1.0)

    log_text = log_file.read_text(encoding="utf-8", errors="replace")
    log_metrics = parse_llama_log_metrics(log_text)
    return {
        "id": case["id"],
        "desc": case["desc"],
        "cmd": " ".join(cmd),
        "env_overrides": case.get("env") or {},
        "load_s": load_s,
        "bench": bench,
        "log_metrics": log_metrics,
        "log_file": str(log_file),
    }


# ---------------------------------------------------------------------------
# Automated diagnostic summary & Markdown report
# ---------------------------------------------------------------------------
def diagnose(report: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    ab = {c["id"]: c for c in report.get("ab_results") or []}

    def _tg(case_id: str) -> float | None:
        c = ab.get(case_id)
        if not c:
            return None
        tm = (c.get("bench") or {}).get("timings") or {}
        v = tm.get("predicted_per_second")
        if v is not None:
            return float(v)
        return (c.get("bench") or {}).get("itl", {}).get("wall_decode_tps")

    def _shared_max(case_id: str) -> float | None:
        c = ab.get(case_id)
        if not c:
            return None
        s = ((c.get("bench") or {}).get("telemetry") or {}).get("wddm_llama_shared_mib")
        return float(s["max"]) if isinstance(s, dict) and "max" in s else None

    live = report.get("live_probe") or {}
    live_shared = (
        ((live.get("completion_bench") or {}).get("telemetry") or {}).get("wddm_llama_shared_mib")
    )
    if isinstance(live_shared, dict) and live_shared.get("max", 0) >= 256:
        findings.append(
            f"**WDDM VRAM SPILL DETECTED ON LIVE SERVER**: `llama-server` used **{live_shared['max']:.0f} MiB of Windows Shared GPU Memory** (system RAM over PCIe) during decode."
        )

    a0, a1, a2, a3, a4, a5, a6, a7 = (
        _tg("A0_ui_exact"), _tg("A1_no_spec"), _tg("A2_no_cuda_graphs"),
        _tg("A3_no_fusion"), _tg("A4_core4_c4096"), _tg("A5_all_cpu_moe_c4096"),
        _tg("A6_core4_f16kv"), _tg("A7_core4_t4"),
    )

    if a0 is not None and a1 is not None and a1 > max(a0 * 1.8, a0 + 1.5):
        findings.append(
            f"**SPECULATIVE DECODING REGRESSION**: Disabling `--spec-type ngram-simple` jumped decode from **{a0:.2f} -> {a1:.2f} t/s**."
        )
    if a1 is not None and a2 is not None and a2 > max(a1 * 1.8, a1 + 1.5):
        findings.append(
            f"**PASCAL CUDA GRAPHS REGRESSION**: Disabling CUDA graphs jumped decode from **{a1:.2f} -> {a2:.2f} t/s**."
        )
    if a1 is not None and a3 is not None and a3 > max(a1 * 1.8, a1 + 1.5):
        findings.append(
            f"**FUSED KERNEL REGRESSION**: `GGML_CUDA_DISABLE_FUSION=1` jumped decode from **{a1:.2f} -> {a3:.2f} t/s**."
        )
    if a1 is not None and a4 is not None and a4 > max(a1 * 2.0, a1 + 2.0):
        sh1 = _shared_max("A1_no_spec")
        sh4 = _shared_max("A4_core4_c4096")
        extra = f" (WDDM shared GPU memory dropped {sh1:.0f} -> {sh4:.0f} MiB)" if (sh1 is not None and sh4 is not None) else ""
        findings.append(
            f"**VRAM OVERSUBSCRIPTION / WDDM THRASHING CONFIRMED**: Reducing GPU core MoE layers (9 -> 4) & ctx (8192 -> 4096) jumped decode from **{a1:.2f} -> {a4:.2f} t/s**{extra}."
        )
    if a4 is not None and a5 is not None and a4 < 2.0 and a5 < 2.0:
        findings.append(
            f"**EVEN LOW-VRAM & ALL-CPU-MOE ARE <2 t/s** (`A4={a4:.2f}`, `A5={a5:.2f}` t/s) — check CPU features (`AVX2`), RAM/pagefile pressure, GPU clock pstate, or `CUDA0` offload count in the table below."
        )
    if a4 is not None and a6 is not None and a6 > max(a4 * 1.5, a4 + 1.5):
        findings.append(
            f"**Q4_0 KV CACHE / FATTN-VEC SLOWDOWN**: F16 KV (`A6={a6:.2f} t/s`) significantly beat Q4_0 KV (`A4={a4:.2f} t/s`)."
        )
    if a4 is not None and a7 is not None and a7 > max(a4 * 1.3, a4 + 1.0):
        findings.append(
            f"**CPU THREAD CONTENTION**: `-t 4` (`A7={a7:.2f} t/s`) beat `-t 8` (`A4={a4:.2f} t/s`)."
        )

    for cid, c in ab.items():
        lm = c.get("log_metrics") or {}
        if lm.get("offloaded_layers") == 0:
            findings.append(f"**SILENT CPU FALLBACK IN {cid}**: `offloaded 0/{lm.get('total_layers')}` layers to GPU!")
        if lm.get("cuda_graph_update_failures", 0) > 2:
            findings.append(
                f"**CUDA GRAPH RE-INSTANTIATION THRASH IN {cid}**: {lm['cuda_graph_update_failures']} update failures logged."
            )

    if not findings:
        findings.append("Review the A/B table, WDDM Shared GPU Memory, GPU clocks, and `server.log` metrics below.")
    return findings


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# LocalAI Inference Diagnostic Profile ({report['timestamp']})")
    lines.append("")
    lines.append("## Automated Findings")
    for f in report.get("findings") or []:
        lines.append(f"- {f}")
    lines.append("")

    sysi = report.get("system") or {}
    smi = report.get("nvidia_smi_initial") or {}
    lines.append("## 1. System & GPU Snapshot")
    lines.append(f"- OS: `{sysi.get('os')}` | Logical CPUs: `{sysi.get('cpu_logical')}` | Git HEAD: `{sysi.get('git_head')}` (dirty={sysi.get('git_dirty')})")
    if isinstance(sysi.get("windows"), dict):
        wcpu = sysi["windows"].get("cpu") or {}
        wos = sysi["windows"].get("os") or {}
        lines.append(
            f"- CPU: `{wcpu.get('Name')}` ({wcpu.get('NumberOfCores')}C/{wcpu.get('NumberOfLogicalProcessors')}T) | "
            f"RAM: free {round((wos.get('FreePhysicalMemory') or 0)/1024)} / {round((wos.get('TotalVisibleMemorySize') or 0)/1024)} MiB"
        )
    if smi.get("available") and smi.get("gpus"):
        g = smi["gpus"][0]
        lines.append(
            f"- GPU 0: `{g.get('name')}` | Driver `{g.get('driver_version')}` | P-state `{g.get('pstate')}` | "
            f"VRAM `{g.get('memory.used')}/{g.get('memory.total')}` MiB (`{g.get('memory.free')}` free) | "
            f"Clocks `{g.get('clocks.gr')}/{g.get('clocks.mem')}` MHz (max `{g.get('clocks.max.gr')}/{g.get('clocks.max.mem')}`) | "
            f"PCIe Gen`{g.get('pcie.link.gen.current')}`x`{g.get('pcie.link.width.current')}` | "
            f"Power `{g.get('power.draw')}/{g.get('power.limit')}` W | Temp `{g.get('temperature.gpu')}` C | Throttle `{g.get('clocks_throttle_reasons.active')}`"
        )
    wddm = report.get("wddm_initial") or {}
    if wddm.get("available"):
        mem = wddm.get("mem") or {}
        lines.append(
            f"- Windows RAM/Pagefile: free `{mem.get('free_ram_mib')}/{mem.get('total_ram_mib')}` MiB | "
            f"pagefile used `{mem.get('pagefile_used_mib')}/{mem.get('pagefile_alloc_mib')}` MiB"
        )
        procs = wddm.get("process") or []
        if isinstance(procs, dict):
            procs = [procs]
        if procs:
            top = ", ".join(f"pid={p['pid']}(ded={p['dedicated_mib']}M,shr={p['shared_mib']}M)" for p in procs[:6])
            lines.append(f"- Top GPU processes (WDDM): {top}")
    lines.append("")

    lines.append("## 2. Binaries & GGUF Layout")
    bins = report.get("binaries") or {}
    for label in ("llama_server", "llama_dll", "ggml_cuda", "ggml_cpu", "repo_inkling2_cu", "llama_inkling2_cu"):
        bi = bins.get(label) or {}
        if bi.get("exists"):
            lines.append(f"- `{label}`: `{bi['path']}` ({bi['size_mib']} MiB, mtime `{bi['mtime']}`, sha `{bi.get('sha256_16')}`)")
        else:
            lines.append(f"- `{label}`: MISSING (`{bi.get('path')}`)")
    if bins.get("inkling2_cu_in_sync") is not None:
        lines.append(f"- `kernels/inkling2.cu` == `llama.cpp/.../inkling2.cu`: **{bins['inkling2_cu_in_sync']}**")

    gguf = report.get("gguf") or {}
    if gguf.get("exists"):
        m = gguf.get("meta") or {}
        lines.append(
            f"- Model: `{gguf['path']}` ({gguf.get('file_size_mib')} MiB) | arch=`{m.get('architecture')}` | "
            f"layers=`{m.get('block_count')}` emb=`{m.get('embedding_length')}` experts=`{m.get('expert_used_count')}/{m.get('expert_count')}` "
            f"loop=`[{m.get('loop_start')},{m.get('loop_end')}) x{m.get('loop_count')}`"
        )
        lines.append(f"- Tensor dtypes (MiB): `{json.dumps(gguf.get('bytes_by_dtype_mib'))}`")
        lines.append(f"- Weight regions (MiB): `{json.dumps(gguf.get('bytes_by_region_mib'))}`")
        lines.append(
            f"- Default `-ot` split estimate: **GPU weights `{gguf.get('est_gpu_weights_default_ot_mib')}` MiB**, "
            f"CPU weights `{gguf.get('est_cpu_weights_default_ot_mib')}` MiB | "
            f"loop_ctrl dtypes=`{gguf.get('loop_ctrl_dtypes')}`, moe_exps dtypes=`{gguf.get('moe_exps_dtypes')}`"
        )
    lines.append("")

    live = report.get("live_probe") or {}
    lines.append("## 3. Live Running Server Probe")
    if not live.get("found"):
        lines.append("- No running `llama-server` detected on configured port.")
    else:
        for proc in live.get("processes") or []:
            lines.append(f"- Process pid=`{proc.get('ProcessId')}` exe=`{proc.get('ExecutablePath')}`")
            lines.append(f"  cmd: `{proc.get('CommandLine')}`")
        for key in ("completion_bench", "chat_completions_bench"):
            b = live.get(key)
            if not b:
                continue
            tm = b.get("timings") or {}
            itl = b.get("itl") or {}
            tel = b.get("telemetry") or {}
            lines.append(
                f"- `{key}` ({b.get('endpoint')}): pp=`{tm.get('prompt_per_second')}` t/s ({tm.get('prompt_n')} tok) | "
                f"tg=`{tm.get('predicted_per_second')}` t/s ({tm.get('predicted_n')} tok, draft=`{tm.get('draft_n_accepted')}/{tm.get('draft_n')}`) | "
                f"TTFT=`{itl.get('ttft_ms')}` ms | ITL p50/p95/max=`{itl.get('itl_p50_ms')}/{itl.get('itl_p95_ms')}/{itl.get('itl_max_ms')}` ms | "
                f"WDDM ded/shr=`{tel.get('wddm_llama_dedicated_mib')}/{tel.get('wddm_llama_shared_mib')}` | err=`{b.get('error')}`"
            )
            if itl.get("first_16_itl_ms"):
                lines.append(f"  first 16 ITLs (ms): `{itl['first_16_itl_ms']}`")
        slm = live.get("server_log_metrics") or {}
        if slm:
            lines.append(
                f"- Latest `server.log`: offloaded=`{slm.get('offloaded_layers')}/{slm.get('total_layers')}` | "
                f"CUDA0 total=`{slm.get('cuda_total_mib')}` MiB (model=`{slm.get('cuda_model_mib')}`, kv=`{slm.get('cuda_kv_mib')}`, compute=`{slm.get('cuda_compute_mib')}`) | "
                f"CPU model=`{slm.get('cpu_model_mib')}` MiB"
            )
            if slm.get("cpu_features_line"):
                lines.append(f"  CPU ISA: `{slm['cpu_features_line']}`")
            if slm.get("warnings_and_errors"):
                lines.append("  Recent log warnings/errors:")
                for w in slm["warnings_and_errors"][:8]:
                    lines.append(f"  - `{w}`")
    lines.append("")

    ab = report.get("ab_results") or []
    if ab:
        lines.append("## 4. Controlled A/B Isolation Matrix")
        lines.append("| Case | Offload | CUDA0 MiB (M/KV/C) | WDDM Ded / Shr MiB | GPU% / Clk MHz | PP t/s | TG t/s | TTFT ms | ITL p50/max ms | Graph ok/fail | Notes |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for c in ab:
            lm = c.get("log_metrics") or {}
            b = c.get("bench") or {}
            tm = b.get("timings") or {}
            itl = b.get("itl") or {}
            tel = b.get("telemetry") or {}
            offload = f"{lm.get('offloaded_layers')}/{lm.get('total_layers')}"
            cuda_str = f"{lm.get('cuda_total_mib', 0):.0f} ({lm.get('cuda_model_mib', 0):.0f}/{lm.get('cuda_kv_mib', 0):.0f}/{lm.get('cuda_compute_mib', 0):.0f})"
            ded = tel.get("wddm_llama_dedicated_mib")
            shr = tel.get("wddm_llama_shared_mib")
            wddm_str = f"{ded['max']:.0f} / {shr['max']:.0f}" if (ded and shr) else "n/a"
            gpu_u = (tel.get("util_gpu_pct") or {}).get("med")
            clk = (tel.get("clk_gr_mhz") or {}).get("med")
            gpu_str = f"{gpu_u:.0f}% / {clk:.0f}" if (gpu_u is not None and clk is not None) else "n/a"
            pp = f"{tm['prompt_per_second']:.1f}" if tm.get("prompt_per_second") is not None else "err"
            tg_val = tm.get("predicted_per_second")
            if tg_val is None:
                tg_val = itl.get("wall_decode_tps")
            tg = f"{tg_val:.2f}" if tg_val is not None else "err"
            ttft = f"{itl['ttft_ms']:.0f}" if itl.get("ttft_ms") is not None else "n/a"
            itl_s = f"{itl.get('itl_p50_ms')}/{itl.get('itl_max_ms')}" if itl.get("itl_p50_ms") is not None else "n/a"
            gr_s = f"{lm.get('cuda_graph_warmup_complete', 0)}/{lm.get('cuda_graph_update_failures', 0)}"
            note = b.get("error") or (f"draft {tm.get('draft_n_accepted')}/{tm.get('draft_n')}" if tm.get("draft_n") else "")
            if lm.get("cuda_graphs_disabled_lines"):
                note = (note + " " if note else "") + "graphs-disabled"
            coh = b.get("coherence")
            if isinstance(coh, dict) and not coh.get("ok"):
                note = (note + " " if note else "") + f"INCOHERENT({coh.get('reason')})"
            lines.append(f"| `{c['id']}` | {offload} | {cuda_str} | {wddm_str} | {gpu_str} | {pp} | {tg} | {ttft} | {itl_s} | {gr_s} | {note} |")
        lines.append("")
        lines.append("### A/B Per-Token Latencies & Log Details")
        for c in ab:
            b = c.get("bench") or {}
            lm = c.get("log_metrics") or {}
            itl = (b.get("itl") or {}).get("first_16_itl_ms") or []
            lines.append(f"- **`{c['id']}`** ({c['desc']}): load={c.get('load_s')}s | ITLs={itl}")
            if b.get("sample_text"):
                coh = b.get("coherence") or {}
                snippet = " ".join(str(b["sample_text"]).split())[:200]
                lines.append(f"  - Sample ({coh.get('reason', 'n/a')}): `{snippet}`")
            if lm.get("cpu_features_line"):
                lines.append(f"  - ISA: `{lm['cpu_features_line']}`")
            if lm.get("cuda_graphs_disabled_lines"):
                lines.append(f"  - Graph disabled: `{lm['cuda_graphs_disabled_lines'][0]}`")
            if lm.get("warnings_and_errors"):
                lines.append(f"  - Warnings: `{lm['warnings_and_errors'][:3]}`")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Path resolution & main CLI
# ---------------------------------------------------------------------------
def load_settings() -> dict[str, Any]:
    if SETTINGS_PATH.is_file():
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def parse_model_from_cmd(cmd: str) -> str | None:
    m = re.search(r'(?:^|\s)(?:-m|--model)\s+"([^"]+)"', cmd) or re.search(r"(?:^|\s)(?:-m|--model)\s+(\S+)", cmd)
    return m.group(1) if m else None


def resolve_paths(args: argparse.Namespace, settings: dict[str, Any], running: list[dict[str, Any]]) -> tuple[Path | None, Path | None, int]:
    port = int(args.port or settings.get("llama_port") or 8081)

    server: Path | None = None
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates = [
        args.server,
        running[0].get("ExecutablePath") if running else None,
        settings.get("inkling_llama_server_path"),
        settings.get("llama_server_path"),
        str(REPO_ROOT / "llama.cpp" / "build-cuda-inkling2" / "bin" / "Release" / exe),
        str(REPO_ROOT / "llama.cpp" / "build-cuda-inkling2" / "bin" / exe),
    ]
    for c in candidates:
        if c and Path(c).is_file():
            server = Path(c)
            break

    model: Path | None = None
    model_candidates = [
        args.model,
        parse_model_from_cmd(str(running[0].get("CommandLine") or "")) if running else None,
        settings.get("selected_model"),
        settings.get("default_model"),
    ]
    for c in model_candidates:
        if c and Path(c).is_file():
            model = Path(c)
            break
    if model is None:
        mdir = Path(settings.get("models_folder") or (REPO_ROOT / "models"))
        if mdir.is_dir():
            ggufs = sorted(mdir.glob("*.gguf"), key=lambda p: ("inkling" not in p.name.lower(), p.name.lower()))
            if ggufs:
                model = ggufs[0]

    return server, model, port


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Diagnose slow prefill/decode on LocalAI GP104 / Inkling 2.")
    ap.add_argument("--model", help="Path to GGUF model (auto-detected if omitted)")
    ap.add_argument("--server", help="Path to llama-server binary (auto-detected if omitted)")
    ap.add_argument("--port", type=int, help="Running llama-server port (default from settings.json or 8081)")
    ap.add_argument("--ab-port", type=int, default=8099, help="Isolated port for A/B matrix (default 8099)")
    ap.add_argument("--ctx", type=int, help="Context size for A0-A3 (default from settings.json or 8192)")
    ap.add_argument("--threads", type=int, help="CPU threads for A0-A6 (default from settings.json or 8)")
    ap.add_argument("--prompt-tokens", type=int, default=512, help="Approximate prompt tokens per benchmark (default 512)")
    ap.add_argument("--n-predict", type=int, default=16, help="Decode tokens per A/B case (default 16)")
    ap.add_argument("--decode-budget", type=float, default=35.0, help="Max decode seconds per case before stopping early (default 35s)")
    ap.add_argument("--live-only", action="store_true", help="Only collect snapshot + probe running server; skip A/B matrix")
    ap.add_argument("--skip-live", action="store_true", help="Skip live running server probe")
    ap.add_argument("--no-stop-existing", action="store_true", help="Do not stop running llama-server before A/B matrix (may OOM on 8 GB VRAM!)")
    ap.add_argument("--cases", help="Comma-separated A/B case IDs to run (default: all)")
    args = ap.parse_args(argv)

    settings = load_settings()
    running = find_running_llama_servers()
    server_path, model_path, port = resolve_paths(args, settings, running)
    ctx = int(args.ctx or settings.get("context_size") or 8192)
    threads = int(args.threads or settings.get("threads") or 8)

    print(f"[profiler] repo={REPO_ROOT}", flush=True)
    print(f"[profiler] server={server_path} | model={model_path} | live_port={port}", flush=True)

    bin_dir = server_path.parent if server_path else None
    llama_dll_name = "llama.dll" if os.name == "nt" else ("libllama.dylib" if sys.platform == "darwin" else "libllama.so")
    cuda_dll_name = "ggml-cuda.dll" if os.name == "nt" else ("libggml-cuda.dylib" if sys.platform == "darwin" else "libggml-cuda.so")
    cpu_dll_name = "ggml-cpu.dll" if os.name == "nt" else ("libggml-cpu.dylib" if sys.platform == "darwin" else "libggml-cpu.so")
    repo_cu = REPO_ROOT / "kernels" / "inkling2.cu"
    llama_cu = REPO_ROOT / "llama.cpp" / "ggml" / "src" / "ggml-cuda" / "inkling2.cu"

    binaries = {
        "llama_server": file_info(server_path),
        "llama_dll": file_info(bin_dir / llama_dll_name if bin_dir else None),
        "ggml_cuda": file_info(bin_dir / cuda_dll_name if bin_dir else None),
        "ggml_cpu": file_info(bin_dir / cpu_dll_name if bin_dir else None),
        "repo_inkling2_cu": file_info(repo_cu),
        "llama_inkling2_cu": file_info(llama_cu),
        "inkling2_cu_in_sync": (
            repo_cu.read_bytes() == llama_cu.read_bytes()
            if repo_cu.is_file() and llama_cu.is_file()
            else None
        ),
    }

    live_pid = int(running[0]["ProcessId"]) if running else None
    report: dict[str, Any] = {
        "timestamp": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "system": query_system_info(),
        "settings": {k: settings.get(k) for k in ("context_size", "threads", "gpu_layers", "flash_attn", "parallel_slots", "reasoning", "inkling_moe_ot", "extra_args", "selected_model", "llama_port")},
        "nvidia_smi_initial": query_nvidia_smi(),
        "wddm_initial": query_windows_wddm_gpu_memory(live_pid),
        "binaries": binaries,
        "gguf": inspect_gguf(model_path) if model_path else {"exists": False},
        "live_probe": {"found": False},
        "ab_results": [],
    }

    prompt = make_prompt(args.prompt_tokens)

    # 1. Probe live server first (capturing the exact symptom state)
    if not args.skip_live:
        st_code, health = http_get_json(port, "/health", timeout=2.5)
        if st_code == 200:
            print(f"[profiler] probing live llama-server on :{port} (pid={live_pid})...", flush=True)
            _, props = http_get_json(port, "/props", timeout=3.0)
            _, slots = http_get_json(port, "/slots", timeout=3.0)
            comp_bench = stream_benchmark(
                port,
                "/completion",
                {
                    "prompt": prompt,
                    "n_predict": max(args.n_predict, 16),
                    "temperature": 0,
                    "cache_prompt": False,
                    "stream": True,
                    "timings_per_token": True,
                },
                timeout_s=180.0,
                decode_budget_s=args.decode_budget,
                target_pid=live_pid,
            )
            chat_bench = stream_benchmark(
                port,
                "/v1/chat/completions",
                {
                    "model": "local",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max(args.n_predict, 16),
                    "temperature": 0,
                    "stream": True,
                    "timings_per_token": True,
                    "reasoning_format": "deepseek",
                },
                timeout_s=180.0,
                decode_budget_s=args.decode_budget,
                target_pid=live_pid,
            )
            log_block = extract_latest_server_log_block(SERVER_LOG_PATH)
            report["live_probe"] = {
                "found": True,
                "port": port,
                "processes": running,
                "health": health,
                "props": props if isinstance(props, dict) else str(props)[:500],
                "slots": slots,
                "completion_bench": comp_bench,
                "chat_completions_bench": chat_bench,
                "server_log_metrics": parse_llama_log_metrics(log_block),
            }
            tm = comp_bench.get("timings") or {}
            print(
                f"[profiler] live /completion: pp={tm.get('prompt_per_second')} t/s, "
                f"tg={tm.get('predicted_per_second')} t/s, ttft={comp_bench['itl'].get('ttft_ms')} ms",
                flush=True,
            )
        else:
            print(f"[profiler] no live llama-server healthy on :{port}", flush=True)

    # 2. Controlled A/B isolation matrix
    if not args.live_only:
        if not server_path or not model_path:
            print("[profiler] skipping A/B matrix: missing server or model path (pass --server and --model)", flush=True)
        else:
            if running and not args.no_stop_existing:
                print(
                    f"[profiler] stopping existing llama-server PID(s) {[p.get('ProcessId') for p in running]} "
                    "to free VRAM for clean A/B measurements...",
                    flush=True,
                )
                for p in running:
                    if p.get("ProcessId"):
                        kill_pid(int(p["ProcessId"]))
                time.sleep(2.5)

            cases = build_ab_cases(ctx=ctx, threads=threads, model_path=model_path)
            if args.cases:
                wanted = {x.strip() for x in args.cases.split(",") if x.strip()}
                cases = [c for c in cases if c["id"] in wanted]

            for idx, case in enumerate(cases, 1):
                print(f"[profiler] [{idx}/{len(cases)}] running {case['id']}: {case['desc']} ...", flush=True)
                res = run_ab_case(
                    case,
                    server_path=server_path,
                    model_path=model_path,
                    port=args.ab_port,
                    prompt=prompt,
                    n_predict=args.n_predict,
                    decode_budget_s=args.decode_budget,
                )
                report["ab_results"].append(res)
                tm = (res.get("bench") or {}).get("timings") or {}
                tel = (res.get("bench") or {}).get("telemetry") or {}
                lm = res.get("log_metrics") or {}
                print(
                    f"[profiler]   -> pp={tm.get('prompt_per_second')} t/s | tg={tm.get('predicted_per_second')} t/s | "
                    f"CUDA0={lm.get('cuda_total_mib')} MiB | WDDM shr={tel.get('wddm_llama_shared_mib')} | "
                    f"err={(res.get('bench') or {}).get('error')}",
                    flush=True,
                )

    report["findings"] = diagnose(report)
    md = render_markdown(report)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    md_path = DATA_DIR / "profile_report.md"
    json_path = DATA_DIR / "profile_report.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 78)
    print(md)
    print("=" * 78)
    print(f"[profiler] saved Markdown report -> {md_path}")
    print(f"[profiler] saved JSON telemetry  -> {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
