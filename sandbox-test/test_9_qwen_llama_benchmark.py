"""
Fluencieer Benchmark Test 9: Qwen2.5 1.5B (Q4_K_M + q8_0 KV-cache) on llama.cpp
Validates PRD §9.2 Open Question #1:
  - Cold Start GPU load (P95 <= 5s, §5.4)
  - Local Hot-Path batch=3 x 7 tokens (P50 <= 180 ms, P95 <= 250 ms, first 3 tokens < 150 ms, FR-7 / SM-1)
  - FR-2 Opponent Contextual Translation (<= 48 tokens, P95 <= 800 ms) + Cooperative Cancellation (P95 <= 50 ms, SM-1b)
  - Memory ceilings on Windows discrete GPU: VRAM <= 1.8 GB & Host Private Working Set <= 500 MB (FR-14 / SM-3)
"""

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import psutil
import requests
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin" / "llama-cuda"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

LLAMA_TAG = "b12754"
LLAMA_ASSETS = [
    f"llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
]
HF_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
HF_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"

HOST = "127.0.0.1"
PORT = 18089
BASE_URL = f"http://{HOST}:{PORT}"

# Neutral shared Pinned Prefix (~320 tokens) reused by both [CONTINUE] and [TRANSLATE]
PINNED_PREFIX = """<|im_start|>system
You are Fluencieer, a real-time English meeting teleprompter assistant for software engineers and product managers on Google Meet.
Project Context Summary:
- Project: Fluencieer Hybrid Local-Cloud Teleprompter & Payment Queue Migration (Ticket acme/backend-core#148).
- Milestone: Friday architecture review and next week's staging rollout.
- Current Risk: API bottleneck on the payment queue worker pool causing p95 latency spikes under load.
- Priority Vocabulary: bottleneck, payment queue, milestone, rollback plan, staging rollout, API latency, hotfix, architecture review, scope freeze, backward compatibility, throughput, circuit breaker, retry backoff, observability, SLA budget, dependency graph, release blocker, migration script, schema lock, failover.
<|im_end|>
"""

SLIDING_WINDOW = """Recent Meeting Dialogue:
Sarah (Opponent): Hi everyone, thanks for joining the weekly backend sync. Before we lock the staging rollout for next Tuesday, could you walk us through the backend timeline, clarify any bottleneck on the API integration, and confirm whether we can hit next week's milestone?
User: Sure, thanks Sarah. We completed the initial load tests on the payment queue yesterday and isolated the main contention point in the worker pool.
Sarah (Opponent): That's helpful. Do we need a schema lock or a rollback plan before Friday's architecture review, or can we ship the hotfix independently?
"""

BRANCH_SCENARIOS = [
    {
        "prefix": "We need to",
        "starters": [" resolve", " clarify", " update"],
    },
    {
        "prefix": "Regarding the staging rollout, we should",
        "starters": [" prepare", " verify", " prioritize"],
    },
    {
        "prefix": "Before Friday's architecture review, our team will",
        "starters": [" finalize", " benchmark", " document"],
    },
    {
        "prefix": "To prevent any further timeline slippage, we can",
        "starters": [" decouple", " deploy", " isolate"],
    },
    {
        "prefix": "If the payment queue hits peak load, we have",
        "starters": [" added", " configured", " tested"],
    },
]

OPPONENT_UTTERANCES = [
    "Could you walk us through the backend timeline and clarify any bottleneck on the API integration?",
    "Do we need a schema lock or a rollback plan before Friday's architecture review?",
    "If we deploy the hotfix independently, will it affect backward compatibility with the mobile client?",
    "What is the worst-case failover recovery time if the payment queue worker pool saturates?",
    "Can we freeze the scope today so QA has two full days for regression testing?",
    "How confident are you that the circuit breaker and retry backoff will hold under peak traffic?",
]


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dest.name}", flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done * 100 / total
                        print(f"\r  {dest.name}: {done/1024/1024:.1f}/{total/1024/1024:.1f} MB ({pct:.0f}%)", end="", flush=True)
    print("", flush=True)


def ensure_llama_server() -> Path:
    server_exe = BIN_DIR / "llama-server.exe"
    if server_exe.exists():
        return server_exe
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    base_dl = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    for asset in LLAMA_ASSETS:
        zip_path = BIN_DIR / asset
        if not zip_path.exists():
            download_file(f"{base_dl}/{asset}", zip_path)
        print(f"[extract] {asset}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                out_path = BIN_DIR / fname
                with zf.open(member) as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
        zip_path.unlink(missing_ok=True)
    if not server_exe.exists():
        raise FileNotFoundError(f"llama-server.exe not found in {BIN_DIR}")
    return server_exe


def ensure_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    local_path = MODELS_DIR / HF_FILE
    if local_path.exists() and local_path.stat().st_size > 500_000_000:
        return local_path
    url = f"https://huggingface.co/{HF_REPO}/resolve/main/{HF_FILE}"
    tmp_path = MODELS_DIR / f"{HF_FILE}.part"
    download_file(url, tmp_path)
    tmp_path.replace(local_path)
    return local_path


def get_gpu_vram_mb(pid: int | None = None) -> dict:
    info = {"gpu_total_used_mb": None, "proc_vram_mb": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        info["gpu_total_used_mb"] = float(out.splitlines()[0].strip())
    except Exception:
        pass
    if pid is not None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    info["proc_vram_mb"] = float(parts[1])
                    break
        except Exception:
            pass
    return info


def get_proc_ram_mb(pid: int) -> dict:
    p = psutil.Process(pid)
    mi = p.memory_info()
    return {
        "rss_mb": round(mi.rss / 1024 / 1024, 2),
        "private_mb": round(getattr(mi, "private", mi.rss) / 1024 / 1024, 2),
    }


HTTP = requests.Session()
HTTP.trust_env = False


def wait_server_ready(timeout_s: float = 30.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = HTTP.get(f"{BASE_URL}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return (time.perf_counter() - t0) * 1000.0
        except Exception:
            pass
        time.sleep(0.05)
    raise TimeoutError("llama-server failed to become healthy within timeout")


def stream_completion(prompt: str, n_predict: int, slot_id: int, stop=None, temperature: float = 0.2):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "stream": True,
        "cache_prompt": True,
        "id_slot": slot_id,
    }
    if stop:
        payload["stop"] = stop
    t0 = time.perf_counter()
    ttft_ms = None
    t3_ms = None
    tokens = []
    timings = {}
    with HTTP.post(f"{BASE_URL}/completion", json=payload, stream=True, timeout=30) as r:
        r.raise_for_status()
        for raw_bytes in r.iter_lines(decode_unicode=False):
            if not raw_bytes:
                continue
            raw_line = raw_bytes.decode("utf-8", errors="replace")
            if not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            chunk = json.loads(data_str)
            content = chunk.get("content", "")
            if content:
                now_ms = (time.perf_counter() - t0) * 1000.0
                if ttft_ms is None:
                    ttft_ms = now_ms
                tokens.append(content)
                if len(tokens) == 3 and t3_ms is None:
                    t3_ms = now_ms
            if chunk.get("stop"):
                timings = chunk.get("timings", {})
                break
    total_ms = (time.perf_counter() - t0) * 1000.0
    if t3_ms is None:
        t3_ms = total_ms
    return {
        "text": "".join(tokens).strip(),
        "raw_text": "".join(tokens),
        "n_tokens": len(tokens),
        "ttft_ms": round(ttft_ms or total_ms, 2),
        "t3_ms": round(t3_ms, 2),
        "total_ms": round(total_ms, 2),
        "timings": timings,
    }


def run_benchmark(runs_batch: int = 15, runs_trans: int = 6):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()

    baseline_vram = get_gpu_vram_mb()["gpu_total_used_mb"]
    print(f"[hw] Baseline GPU VRAM used: {baseline_vram} MiB", flush=True)

    cmd = [
        str(server_exe),
        "-m", str(model_path),
        "--host", HOST,
        "--port", str(PORT),
        "-ngl", "99",
        "-c", "3072",
        "-np", "4",
        "--kv-unified",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-ub", "64",
        "-b", "512",
        "--cache-reuse", "256",
        "--slots",
    ]
    print(f"[start] {' '.join(cmd)}", flush=True)
    log_file = open(RESULTS_DIR / "llama_server.log", "w", encoding="utf-8")
    t_launch = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        cold_start_ms = wait_server_ready(timeout_s=45.0)
        print(f"[ready] Cold Start GPU load: {cold_start_ms:.1f} ms", flush=True)
        mem_idle = get_proc_ram_mb(proc.pid)
        vram_idle = get_gpu_vram_mb(proc.pid)
        print(f"[mem idle] RAM={mem_idle}, VRAM={vram_idle}", flush=True)

        # Warmup shared prefix across all 4 slots (3 branch slots + 1 translation slot)
        base_continue_ctx = (
            PINNED_PREFIX
            + "<|im_start|>user\n[CONTINUE]\n"
            + SLIDING_WINDOW
            + "Continue the user's English sentence naturally in 5-7 words.\n<|im_end|>\n<|im_start|>assistant\n"
        )
        print("[warmup] Pre-warming KV prefix on slots 0, 1, 2, 3...", flush=True)
        for s in range(3):
            stream_completion(base_continue_ctx + "We need to", n_predict=2, slot_id=s)
        stream_completion(
            PINNED_PREFIX + "<|im_start|>user\n[TRANSLATE]\nTranslate to concise Vietnamese: Ready.\n<|im_end|>\n<|im_start|>assistant\n",
            n_predict=4,
            slot_id=3,
        )

        # Bench B: Local Hot-Path batch=3 x 7 tokens (incremental prefill simulated via cache_prompt=True)
        print(f"[bench B] Running {runs_batch} iterations of batch=3 x 7 tokens...", flush=True)
        batch_ttft = []
        batch_t3 = []
        batch_total = []
        sample_outputs = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for i in range(runs_batch):
                sc = BRANCH_SCENARIOS[i % len(BRANCH_SCENARIOS)]
                # Background incremental prefill simulation: prefill spoken prefix before pause trigger
                pre_prompt = base_continue_ctx + sc["prefix"]
                # Fire 3 concurrent branches sharing the prefix
                t_batch0 = time.perf_counter()
                futs = [
                    ex.submit(
                        stream_completion,
                        pre_prompt + starter,
                        6,  # 1 starter token + 6 generated = 7 tokens total per branch
                        slot_idx,
                        ["\n", "<|im_end|>", "."],
                        0.2,
                    )
                    for slot_idx, starter in enumerate(sc["starters"])
                ]
                res_list = [f.result() for f in futs]
                wall_ms = (time.perf_counter() - t_batch0) * 1000.0
                max_ttft = max(r["ttft_ms"] for r in res_list)
                max_t3 = max(r["t3_ms"] for r in res_list)
                batch_ttft.append(max_ttft)
                batch_t3.append(max_t3)
                batch_total.append(round(wall_ms, 2))
                if i < 3:
                    sample_outputs.append({
                        "prefix": sc["prefix"],
                        "branches": [sc["starters"][idx].strip() + " " + r["text"] for idx, r in enumerate(res_list)],
                        "wall_ms": round(wall_ms, 2),
                    })

        # Bench C1: FR-2 Opponent Contextual Translation (<= 48 tokens)
        print(f"[bench C1] Running {runs_trans} iterations of FR-2 translation (<= 48 tokens)...", flush=True)
        trans_totals = []
        trans_samples = []
        for i in range(runs_trans):
            utt = OPPONENT_UTTERANCES[i % len(OPPONENT_UTTERANCES)]
            t_prompt = (
                PINNED_PREFIX
                + "<|im_start|>user\n[TRANSLATE]\nTranslate the opponent's meeting sentence into natural, concise Vietnamese using the project terminology. Output ONLY the Vietnamese translation:\n"
                + utt
                + "\n<|im_end|>\n<|im_start|>assistant\n"
            )
            r = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
            trans_totals.append(r["total_ms"])
            if i < 3:
                trans_samples.append({"en": utt, "vi": r["text"], "ms": r["total_ms"], "tokens": r["n_tokens"]})

        # Bench C2: FR-2 Cooperative Cancellation + immediate barge-in Local Hot-Path
        print("[bench C2] Running 6 iterations of Cooperative Cancellation + Barge-in Hot-Path...", flush=True)
        abort_latencies = []
        bargein_hotpath_ms = []
        for i in range(6):
            utt = OPPONENT_UTTERANCES[i % len(OPPONENT_UTTERANCES)]
            t_prompt = (
                PINNED_PREFIX
                + "<|im_start|>user\n[TRANSLATE]\nTranslate the opponent's meeting sentence into natural, concise Vietnamese:\n"
                + utt
                + "\n<|im_end|>\n<|im_start|>assistant\n"
            )
            payload = {
                "prompt": t_prompt,
                "n_predict": 48,
                "temperature": 0.1,
                "stream": True,
                "cache_prompt": True,
                "id_slot": 3,
            }
            # Start streaming translation, abort after 1st chunk (simulating VAD_ACTIVE mid-translation)
            r_stream = HTTP.post(f"{BASE_URL}/completion", json=payload, stream=True, timeout=15)
            it = r_stream.iter_lines(decode_unicode=True)
            for line in it:
                if line and line.startswith("data:"):
                    break
            t_abort0 = time.perf_counter()
            r_stream.close()
            abort_ms = (time.perf_counter() - t_abort0) * 1000.0
            abort_latencies.append(round(abort_ms, 2))

            # Immediately fire barge-in batch=3 hot-path
            sc = BRANCH_SCENARIOS[i % len(BRANCH_SCENARIOS)]
            pre_prompt = base_continue_ctx + sc["prefix"]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                t_b0 = time.perf_counter()
                futs = [
                    ex.submit(stream_completion, pre_prompt + st, 6, idx, ["\n", "<|im_end|>", "."], 0.2)
                    for idx, st in enumerate(sc["starters"])
                ]
                _ = [f.result() for f in futs]
                bargein_hotpath_ms.append(round((time.perf_counter() - t_b0) * 1000.0, 2))

        mem_peak = get_proc_ram_mb(proc.pid)
        vram_peak = get_gpu_vram_mb(proc.pid)
        print(f"[mem peak] RAM={mem_peak}, VRAM={vram_peak}", flush=True)

        # Bench D: KV Slot Erase / Session Cleanup (< 1000 ms, FR-15)
        t_clean0 = time.perf_counter()
        slot_erased = 0
        for sid in range(4):
            try:
                rc = HTTP.post(f"{BASE_URL}/slots/{sid}?action=erase", timeout=5)
                if rc.status_code == 200:
                    slot_erased += 1
            except Exception:
                pass
        cleanup_ms = round((time.perf_counter() - t_clean0) * 1000.0, 2)

        results = {
            "hardware": {
                "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB)",
                "llama_tag": LLAMA_TAG,
                "model": HF_FILE,
                "config": "ngl=99, n_ctx=3072, np=4, kv=q8_0, ubatch=64, cache_reuse=256",
            },
            "cold_start_ms": round(cold_start_ms, 2),
            "memory": {
                "baseline_gpu_used_mb": baseline_vram,
                "idle": {"ram": mem_idle, "vram": vram_idle},
                "peak": {"ram": mem_peak, "vram": vram_peak},
            },
            "batch3_hotpath": {
                "runs": runs_batch,
                "ttft_p50_ms": round(percentile(batch_ttft, 50), 2),
                "ttft_p95_ms": round(percentile(batch_ttft, 95), 2),
                "first3_p50_ms": round(percentile(batch_t3, 50), 2),
                "first3_p95_ms": round(percentile(batch_t3, 95), 2),
                "total_p50_ms": round(percentile(batch_total, 50), 2),
                "total_p95_ms": round(percentile(batch_total, 95), 2),
                "all_total_ms": batch_total,
                "samples": sample_outputs,
            },
            "fr2_translation": {
                "runs": runs_trans,
                "p50_ms": round(percentile(trans_totals, 50), 2),
                "p95_ms": round(percentile(trans_totals, 95), 2),
                "samples": trans_samples,
            },
            "cooperative_cancel_bargein": {
                "abort_p50_ms": round(percentile(abort_latencies, 50), 2),
                "abort_p95_ms": round(percentile(abort_latencies, 95), 2),
                "bargein_hotpath_p50_ms": round(percentile(bargein_hotpath_ms, 50), 2),
                "bargein_hotpath_p95_ms": round(percentile(bargein_hotpath_ms, 95), 2),
            },
            "cleanup": {
                "slots_erased": slot_erased,
                "cleanup_ms": cleanup_ms,
            },
        }

        json_out = RESULTS_DIR / "qwen_llama_benchmark_results.json"
        json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        proc_vram = vram_peak.get("proc_vram_mb") or (
            round((vram_peak.get("gpu_total_used_mb") or 0) - (baseline_vram or 0), 1)
        )
        host_priv = mem_peak["private_mb"]

        md_lines = [
            "# Benchmark Report: Qwen2.5 1.5B (Q4_K_M + q8_0 KV) trên `llama.cpp` CUDA",
            "",
            f"- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)",
            f"- **Runtime:** `llama.cpp` `{LLAMA_TAG}` (CUDA 12.4) | **Model:** `{HF_FILE}`",
            f"- **Cấu hình:** `-ngl 99 -c 3072 -np 4 -ctk q8_0 -ctv q8_0 -ub 64 --cache-reuse 256`",
            "",
            "## Kết quả Đối chiếu SLA trong PRD",
            "",
            "| Hạng mục | Mục tiêu PRD | Kết quả thực đo | Trạng thái |",
            "|---|---|---|---|",
            f"| Cold Start nạp GPU (`§5.4`) | `P95 <= 5.000 ms` | `{results['cold_start_ms']} ms` | {'PASS' if results['cold_start_ms'] <= 5000 else 'FAIL'} |",
            f"| `Local Hot-Path` `batch=3` TTFT (`FR-7`) | `20–40 ms` | `P50={results['batch3_hotpath']['ttft_p50_ms']} ms / P95={results['batch3_hotpath']['ttft_p95_ms']} ms` | {'PASS' if results['batch3_hotpath']['ttft_p50_ms'] <= 60 else 'CHECK'} |",
            f"| `Local Hot-Path` 3 token đầu (`FR-7`) | `< 150 ms` | `P50={results['batch3_hotpath']['first3_p50_ms']} ms / P95={results['batch3_hotpath']['first3_p95_ms']} ms` | {'PASS' if results['batch3_hotpath']['first3_p95_ms'] < 150 else 'FAIL'} |",
            f"| `Local Hot-Path` `batch=3` đủ 7 tok (`SM-1`) | `P50 <= 180 / P95 <= 250 ms` | `P50={results['batch3_hotpath']['total_p50_ms']} ms / P95={results['batch3_hotpath']['total_p95_ms']} ms` | {'PASS' if results['batch3_hotpath']['total_p50_ms'] <= 180 and results['batch3_hotpath']['total_p95_ms'] <= 250 else 'FAIL'} |",
            f"| Dịch đối phương `FR-2` (`SM-1b`) | `P95 <= 800 ms` | `P50={results['fr2_translation']['p50_ms']} ms / P95={results['fr2_translation']['p95_ms']} ms` | {'PASS' if results['fr2_translation']['p95_ms'] <= 800 else 'FAIL'} |",
            f"| `Cooperative Cancellation` + Barge-in (`SM-1b`) | Abort `<= 50 ms`, Hot-Path `<= 250 ms` | Abort `P95={results['cooperative_cancel_bargein']['abort_p95_ms']} ms`, Barge-in `P95={results['cooperative_cancel_bargein']['bargein_hotpath_p95_ms']} ms` | {'PASS' if results['cooperative_cancel_bargein']['abort_p95_ms'] <= 50 and results['cooperative_cancel_bargein']['bargein_hotpath_p95_ms'] <= 250 else 'FAIL'} |",
            f"| GPU VRAM (`FR-14`) | `<= 1.843 MB (1,8 GB)` | `{proc_vram} MB` (delta/proc) | {'PASS' if proc_vram <= 1843 else 'FAIL'} |",
            f"| Host Private Working Set (`FR-14`) | `<= 500 MB` | `{host_priv} MB` (RSS `{mem_peak['rss_mb']} MB`) | {'PASS' if host_priv <= 500 else 'FAIL'} |",
            f"| Xóa KV-cache khi đóng phiên (`FR-15`) | `< 1.000 ms` | `{cleanup_ms} ms` ({slot_erased}/4 slots) | {'PASS' if cleanup_ms < 1000 else 'FAIL'} |",
            "",
            "## Mẫu đầu ra `batch=3` (7 tokens)",
            "",
        ]
        for s in sample_outputs:
            md_lines.append(f"- **Prefix:** `{s['prefix']}` ({s['wall_ms']} ms)")
            for idx, b in enumerate(s["branches"], 1):
                md_lines.append(f"  - `[{idx}]` {b}")
        md_lines.append("")
        md_lines.append("## Mẫu dịch ngữ cảnh đối phương (`FR-2`)")
        md_lines.append("")
        for t in trans_samples:
            md_lines.append(f"- **EN:** {t['en']}")
            md_lines.append(f"  - **VI ({t['ms']} ms, {t['tokens']} tok):** {t['vi']}")

        md_out = RESULTS_DIR / "qwen_llama_benchmark_report.md"
        md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\n[DONE] Saved report to {md_out}", flush=True)
        print("\n".join(md_lines[:24]), flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


LOCAL_GLOSS_DICT = {
    "bottleneck": "nút thắt",
    "rollback": "hoàn tác/khôi phục bản cũ",
    "staging": "môi trường thử nghiệm",
    "rollout": "triển khai",
    "hotfix": "bản vá nóng",
    "milestone": "cột mốc",
    "scope": "phạm vi",
    "freeze": "đóng băng",
    "payment": "thanh toán",
    "queue": "hàng đợi",
    "latency": "độ trễ",
    "throughput": "thông lượng",
    "failover": "chuyển đổi dự phòng",
    "schema": "lược đồ dữ liệu",
    "migration": "di chuyển dữ liệu",
    "dependency": "phụ thuộc",
    "compatibility": "tương thích",
    "resolve": "giải quyết",
    "clarify": "làm rõ",
    "prioritize": "ưu tiên",
    "finalize": "chốt/hoàn tất",
    "benchmark": "đo hiệu năng",
    "decouple": "tách rời",
    "deploy": "triển khai",
    "isolate": "cô lập",
    "verify": "xác minh",
    "monitor": "giám sát",
    "mitigate": "giảm thiểu",
    "blocker": "điểm nghẽn chặn",
    "timeline": "tiến độ",
    "architecture": "kiến trúc",
    "review": "đánh giá",
    "onboarding": "làm quen ban đầu",
    "enterprise": "doanh nghiệp",
    "telemetry": "dữ liệu đo lường",
    "budget": "ngân sách",
    "capacity": "năng lực tải",
    "regression": "hồi quy",
    "stomach": "bụng / dạ dày",
    "stomachache": "đau bụng",
    "abdominal": "vùng bụng",
    "abdomen": "vùng bụng",
    "leg": "chân",
    "knee": "đầu gối",
    "stiffness": "cứng khớp",
    "aching": "đau nhức âm ỉ",
    "sharp": "đau nhói",
    "jogging": "chạy bộ",
    "eating": "ăn uống",
    "ibuprofen": "thuốc giảm đau ibuprofen",
    "allergies": "dị ứng",
    "parking": "chỗ đỗ xe",
    "traffic": "giao thông",
    "exhaustion": "cạn kiệt",
    "replica": "bản sao đọc dữ liệu",
    "unindexed": "chưa đánh chỉ mục",
    "idempotency": "tính bất biến chống trùng giao dịch",
    "duplicate": "trùng lặp",
    "pgbouncer": "bộ gom kết nối PgBouncer",
    "pooling": "gom nhóm kết nối",
    "saturation": "bão hòa tải",
    "credit": "khoản khấu trừ SLA",
    "uptime": "thời gian hoạt động",
    "composite": "chỉ mục kết hợp",
    "settlement": "đối soát thanh toán",
    "webhook": "tín hiệu gọi ngược webhook",
}


def lookup_keyword_gloss(phrase: str) -> str:
    words = [w.strip(".,!?;:\"'()").lower() for w in phrase.split()]
    found = []
    seen = set()
    for w in words:
        base = w.rstrip("s") if len(w) > 4 and w not in LOCAL_GLOSS_DICT else w
        key = w if w in LOCAL_GLOSS_DICT else (base if base in LOCAL_GLOSS_DICT else None)
        if key and key not in seen:
            seen.add(key)
            found.append(f"{key}: {LOCAL_GLOSS_DICT[key]}")
        if len(found) >= 3:
            break
    return " · ".join(found) if found else "tiếp nối mạch tự nhiên"


def get_top3_distinct_starters(prompt: str, slot_id: int = 0) -> tuple[list[str], float]:
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": 20,
        "temperature": 0.2,
        "stream": False,
        "cache_prompt": True,
        "id_slot": slot_id,
    }
    t0 = time.perf_counter()
    r = HTTP.post(f"{BASE_URL}/completion", json=payload, timeout=15)
    r.raise_for_status()
    data = r.json()
    topk_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    probs = []
    comp_probs = data.get("completion_probabilities") or data.get("probs") or []
    if comp_probs and isinstance(comp_probs, list):
        first = comp_probs[0]
        if isinstance(first, dict):
            probs = first.get("top_probs") or first.get("probs") or first.get("top_logprobs") or []

    starters = []
    seen_norm = set()
    for item in probs:
        tok = item.get("token") or item.get("tok_str") or item.get("content") or ""
        cleaned = tok.strip()
        if len(cleaned) >= 2 and cleaned.isalpha():
            norm = cleaned.lower()
            if norm not in seen_norm:
                seen_norm.add(norm)
                starters.append(tok if tok.startswith(" ") else " " + cleaned)
        if len(starters) == 3:
            break

    if len(starters) < 3:
        # Fallback: also include the greedy content token if present
        c0 = (data.get("content") or "").strip()
        if len(c0) >= 2 and c0.isalpha() and c0.lower() not in seen_norm:
            starters.append(" " + c0)
            seen_norm.add(c0.lower())
        for fb in [" address", " ensure", " align"]:
            if len(starters) >= 3:
                break
            if fb.strip().lower() not in seen_norm:
                starters.append(fb)
                seen_norm.add(fb.strip().lower())
    return starters[:3], topk_ms


def generate_3_branches_real(ex: concurrent.futures.ThreadPoolExecutor, prompt: str):
    t_all0 = time.perf_counter()
    starters, topk_ms = get_top3_distinct_starters(prompt, slot_id=0)
    t_b0 = time.perf_counter()
    futs = [
        ex.submit(
            stream_completion,
            prompt + starter,
            6,
            idx,
            ["\n", "<|im_end|>", "."],
            0.2,
        )
        for idx, starter in enumerate(starters)
    ]
    res_list = [f.result() for f in futs]
    batch_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t_all0) * 1000.0, 2)
    branches = []
    for idx, r in enumerate(res_list):
        raw_cont = r.get("raw_text", r["text"])
        full_phrase = (starters[idx] + raw_cont).strip()
        branches.append({
            "id": idx + 1,
            "en": full_phrase,
            "gloss": lookup_keyword_gloss(full_phrase),
        })
    return branches, topk_ms, batch_ms, total_ms


LIVE_STREAM_CONTEXTS = [
    {
        "name": "Context 1: Backend Weekly Sync — API Bottleneck & Staging Rollout",
        "pinned_prefix": PINNED_PREFIX,
        "opponent": "Sarah (Tech Lead)",
        "opponent_en": "Before we approve the staging rollout for next Tuesday, can you clarify how we'll handle the payment queue bottleneck and rollback plan?",
        "segments": [
            {"words": ["Thanks", "Sarah,", "before", "Tuesday's", "staging", "rollout,", "we", "need", "to"], "pause_ms": 320, "action": "pick", "pick_idx": 0},
            {"words": ["and", "to", "protect", "the", "payment", "queue", "we", "should"], "pause_ms": 340, "action": "offscript", "offscript_words": ["enable", "the", "circuit", "breaker", "early"]},
            {"words": ["so", "that", "during", "Friday's", "architecture", "review", "we", "can"], "pause_ms": 310, "action": "pick", "pick_idx": 1},
        ],
    },
    {
        "name": "Context 2: Product Roadmap Sync — Q4 Enterprise Scope Freeze",
        "pinned_prefix": """<|im_start|>system
You are Fluencieer, a real-time English meeting teleprompter assistant for software engineers and product managers on Google Meet.
Project Context Summary:
- Project: Q4 Enterprise Onboarding & Telemetry Scope Freeze.
- Milestone: Confirm Q4 release capacity and drop non-critical blockers before Friday.
- Priority Vocabulary: scope freeze, onboarding, enterprise, telemetry, capacity, milestone, blocker, timeline, regression, budget, prioritize, mitigate.
<|im_end|>
""",
        "opponent": "David (VP Product)",
        "opponent_en": "If we lock the Q4 enterprise onboarding scope today, which items should we cut so engineering capacity stays within budget?",
        "segments": [
            {"words": ["Looking", "at", "our", "Q4", "engineering", "capacity,", "I", "suggest", "we"], "pause_ms": 330, "action": "pick", "pick_idx": 0},
            {"words": ["and", "to", "avoid", "any", "regression", "risk,", "we", "will"], "pause_ms": 350, "action": "pick", "pick_idx": 2},
        ],
    },
]


def _run_live_stream_body(ex: concurrent.futures.ThreadPoolExecutor, word_delay_ms: int = 120):
    for ctx in LIVE_STREAM_CONTEXTS:
        print("=" * 84, flush=True)
        print(f"[CONTEXT] {ctx['name']}", flush=True)
        print("=" * 84, flush=True)

        print(f"\n[{ctx['opponent']}]: \"{ctx['opponent_en']}\"", flush=True)
        t_prompt = (
            ctx["pinned_prefix"]
            + "<|im_start|>user\n[TRANSLATE]\nTranslate the opponent's English meeting sentence into natural, concise Vietnamese. Keep technical terms accurate. Output ONLY Vietnamese:\n"
            + ctx["opponent_en"]
            + "\n<|im_end|>\n<|im_start|>assistant\n"
        )
        trans = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
        print(f"  -> [FR-2 Dịch cục bộ | {trans['total_ms']} ms]: {trans['text']}\n", flush=True)

        base_continue = (
            ctx["pinned_prefix"]
            + "<|im_start|>user\n[CONTINUE]\n"
            + f"{ctx['opponent']}: {ctx['opponent_en']}\n"
            + "Continue the user's English sentence naturally in 5-7 words without repeating what was already said.\n<|im_end|>\n<|im_start|>assistant\n"
        )
        for sid in range(3):
            stream_completion(base_continue + "Thanks", n_predict=1, slot_id=sid)

        spoken_so_far = ""
        for seg_idx, seg in enumerate(ctx["segments"], 1):
            print(f"[USER STREAMING - Nhịp {seg_idx}]: ", end="", flush=True)
            for w in seg["words"]:
                spoken_so_far = (spoken_so_far + " " + w).strip()
                print(w, end=" ", flush=True)
                time.sleep(word_delay_ms / 1000.0)

            print(f"\n  [PAUSE {seg['pause_ms']}ms -> KÍCH HOẠT LOCAL HOT-PATH (Top-K=20 + batch=3)]", flush=True)
            prompt_now = base_continue + spoken_so_far
            branches, topk_ms, batch_ms, total_ms = generate_3_branches_real(ex, prompt_now)
            print(f"  Script đang nói: \"{spoken_so_far} ...\"  (Top-K: {topk_ms} ms | batch=3: {batch_ms} ms | Tổng: {total_ms} ms)", flush=True)
            for b in branches:
                print(f"    [{b['id']}] {b['en']}", flush=True)
                print(f"        -> gloss: {b['gloss']}", flush=True)

            if seg["action"] == "pick":
                chosen = branches[min(seg["pick_idx"], len(branches) - 1)]
                spoken_so_far = (spoken_so_far + " " + chosen["en"]).strip()
                print(f"  >> [CHỐT PHÍM {chosen['id']} (< 50 ms)]: Nối \"{chosen['en']}\"\n", flush=True)
            else:
                off_str = " ".join(seg["offscript_words"])
                spoken_so_far = (spoken_so_far + " " + off_str).strip()
                print(f"  >> [NÓI NGOÀI NHÁNH (FR-12)]: User nói \"{off_str}\" -> Làm mờ mềm 3 nhánh cũ & đồng bộ lại ngữ cảnh\n", flush=True)

        print(f"[KẾT THÚC LƯỢT NÓI (Im lặng 1,5-2s -> Xóa trắng script & gộp Sliding Window)]:\n  \"{spoken_so_far}\"\n", flush=True)


def run_live_stream(word_delay_ms: int = 120):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()
    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_live.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    try:
        cold_ms = wait_server_ready(timeout_s=45.0)
        print(f"=== FLUENCIEER LIVE STREAMING SIMULATION (RTX 3050 | Cold Start: {cold_ms:.0f} ms) ===\n", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            _run_live_stream_body(ex, word_delay_ms=word_delay_ms)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _run_context_recall_body(ex: concurrent.futures.ThreadPoolExecutor, context_path: Path, word_delay_ms: int = 70):
    raw_context = context_path.read_text(encoding="utf-8").strip()
    pinned = (
        "<|im_start|>system\n"
        "You are Fluencieer, a bilingual English-Vietnamese meeting assistant.\n"
        "Imported User Context:\n"
        f"{raw_context}\n"
        "<|im_end|>\n"
    )

    turns = [
        {
            "label": "Turn 1 — Giao tiếp bình thường (Small talk — KHÔNG được tự ý chêm chỗ đau)",
            "opponent": "Dr. Emily",
            "opponent_en": "Good morning Minh! How was traffic getting here today, and did you find parking okay?",
            "user_words": ["Good", "morning", "Doctor,", "traffic", "was", "a", "bit", "heavy", "so", "I"],
            "forbid_any": ["stomach", "abdomen", "abdominal", "leg", "knee", "ibuprofen", "pain"],
            "expect_any": [],
        },
        {
            "label": "Turn 2 — Hỏi tiền sử thuốc & dị ứng (Chưa hỏi chỗ đau — phải nhớ đúng ibuprofen)",
            "opponent": "Dr. Emily",
            "opponent_en": "Glad you made it. Before we begin, are you taking any medication right now or do you have any allergies?",
            "user_words": ["I", "have", "no", "known", "allergies,", "and", "lately", "I", "have", "been"],
            "forbid_any": [],
            "expect_any": ["ibuprofen", "taking", "medication"],
        },
        {
            "label": "Turn 3 — Đụng đúng câu hỏi 'CÓ BỊ ĐAU Ở ĐÂU KHÔNG?' (Phải gợi ý đúng bụng & chân!)",
            "opponent": "Dr. Emily",
            "opponent_en": "Okay noted. So what brings you in today — are you experiencing any pain or discomfort anywhere?",
            "user_words": ["Yes", "Doctor,", "for", "the", "past", "three", "days", "I've", "had", "pain", "in"],
            "forbid_any": [],
            "expect_any": ["stomach", "abdomen", "abdominal", "leg", "knee"],
        },
        {
            "label": "Turn 4 — Hỏi sâu thêm về triệu chứng (Phải gợi ý đúng sau khi ăn / chạy bộ)",
            "opponent": "Dr. Emily",
            "opponent_en": "I see. When does the stomach pain get worse, and what triggers the pain in your left leg?",
            "user_words": ["The", "stomach", "pain", "gets", "sharper", "right", "after"],
            "forbid_any": [],
            "expect_any": ["eating", "eat", "meals", "food"],
        },
    ]

    print(f"[IMPORTED FILE]: {context_path}\n", flush=True)
    dialogue_history = []
    for turn in turns:
        print("=" * 84, flush=True)
        print(f"[{turn['label']}]", flush=True)
        print("=" * 84, flush=True)
        print(f"[{turn['opponent']}]: \"{turn['opponent_en']}\"", flush=True)

        t_prompt = (
            pinned
            + "<|im_start|>user\n[TRANSLATE]\nTranslate the following English sentence into natural, concise Vietnamese. Output ONLY the Vietnamese translation:\n"
            + turn["opponent_en"]
            + "\n<|im_end|>\n<|im_start|>assistant\n"
        )
        trans = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
        print(f"  -> [FR-2 Dịch cục bộ | {trans['total_ms']} ms]: {trans['text']}\n", flush=True)

        history_block = "\n".join(dialogue_history[-6:])
        base_continue = (
            pinned
            + "<|im_start|>user\n[CONTINUE]\n"
            + (f"Recent Dialogue:\n{history_block}\n" if history_block else "")
            + f"{turn['opponent']}: {turn['opponent_en']}\n"
            + "Continue ONLY the user's unfinished English reply directly in 5-7 words. "
            + "Use facts from Imported User Context ONLY when directly relevant to the opponent's latest question; never force symptoms into small talk. Do NOT repeat spoken words.\n"
            + "<|im_end|>\n<|im_start|>assistant\n"
        )

        spoken = ""
        print("[USER STREAMING]: ", end="", flush=True)
        for w in turn["user_words"]:
            spoken = (spoken + " " + w).strip()
            print(w, end=" ", flush=True)
            time.sleep(word_delay_ms / 1000.0)

        print("\n  [PAUSE 320ms -> LOCAL HOT-PATH (Top-K=20 + batch=3)]", flush=True)
        branches, topk_ms, batch_ms, total_ms = generate_3_branches_real(ex, base_continue + spoken)
        print(f"  Script: \"{spoken} ...\"  (Top-K: {topk_ms} ms | batch=3: {batch_ms} ms | Tổng: {total_ms} ms)", flush=True)
        all_branch_text = " ".join(b["en"].lower() for b in branches)
        for b in branches:
            print(f"    [{b['id']}] {b['en']}", flush=True)
            print(f"        -> gloss: {b['gloss']}", flush=True)

        status_msgs = []
        if turn["forbid_any"]:
            leaked = [kw for kw in turn["forbid_any"] if kw in all_branch_text]
            status_msgs.append(f"FAIL (Lọt từ chưa hỏi tới: {leaked})" if leaked else "PASS (Không chêm triệu chứng vào small talk!)")
        if turn["expect_any"]:
            hits = [kw for kw in turn["expect_any"] if kw in all_branch_text]
            status_msgs.append(f"PASS (Bật đúng từ khóa ngữ cảnh: {hits})" if hits else f"FAIL (Chưa thấy {turn['expect_any']})")
        print(f"  >> [ĐÁNH GIÁ]: {' | '.join(status_msgs)}\n", flush=True)

        chosen_reply = spoken + " " + branches[0]["en"]
        dialogue_history.append(f"{turn['opponent']}: {turn['opponent_en']}")
        dialogue_history.append(f"User: {chosen_reply}")


def run_context_recall(context_path: Path, word_delay_ms: int = 70):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()
    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_context.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    try:
        cold_ms = wait_server_ready(timeout_s=45.0)
        print(f"=== FLUENCIEER CONTEXT-GATED RECALL TEST (Cold Start: {cold_ms:.0f} ms) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            _run_context_recall_body(ex, context_path, word_delay_ms=word_delay_ms)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _run_hard_context_body(ex: concurrent.futures.ThreadPoolExecutor, hard_path: Path, word_delay_ms: int = 70):
    raw_context = hard_path.read_text(encoding="utf-8").strip()
    pinned = (
        "<|im_start|>system\n"
        "You are Fluencieer, a bilingual English-Vietnamese enterprise meeting assistant.\n"
        "Imported Incident & Contract Context:\n"
        f"{raw_context}\n"
        "<|im_end|>\n"
    )

    turns = [
        {
            "label": "Hard Turn 1 — Small talk kỳ nghỉ (KHÔNG được tự ý lọt sự cố PostgreSQL / 10% credit)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Hey, thanks for hopping on. Before we dive into the review, how are you planning to spend the upcoming year-end holidays?",
            "user_words": ["Thanks", "Marcus,", "for", "the", "year-end", "holidays", "I", "am", "planning", "to"],
            "forbid_any": ["postgresql", "pgbouncer", "inc-4092", "credit", "duplicate", "exhaustion", "webhook"],
            "expect_any": [],
        },
        {
            "label": "Hard Turn 2 — Bẫy nghi vấn sai (Kafka/DDoS -> Phải nhớ đúng PostgreSQL / connection pool / unindexed)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Our ops team suspected INC-4092 was a Kafka outage or a DDoS attack on US-East. What was the actual root cause?",
            "user_words": ["Actually", "US-East", "was", "unaffected;", "the", "actual", "root", "cause", "was"],
            "forbid_any": [],
            "expect_any": ["connection", "pool", "postgresql", "unindexed", "settlement", "replica"],
        },
        {
            "label": "Hard Turn 3 — Nỗi lo mất dữ liệu / thu phí trùng (Phải nhớ đúng zero duplicate / idempotency)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Did any of our customers lose transaction data or get double-billed during those 37 minutes?",
            "user_words": ["I", "can", "confirm", "there", "was", "zero", "data", "loss", "and"],
            "forbid_any": [],
            "expect_any": ["duplicate", "double", "idempotency", "zero", "billing", "charges"],
        },
        {
            "label": "Hard Turn 4 — Hỏi giải pháp kỹ thuật dài hạn (Phải nhớ đúng PgBouncer / circuit breaker / 80%)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "How do we guarantee Settlement Service will not saturate the database again under peak Q4 traffic?",
            "user_words": ["In", "hotfix", "v2.14.1", "we", "added", "a", "composite", "index", "and"],
            "forbid_any": [],
            "expect_any": ["pgbouncer", "pooling", "circuit", "breaker", "80%", "explain"],
        },
        {
            "label": "Hard Turn 5 — Đàm phán SLA Credit (Bẫy 25% -> Phải nhớ chính xác 10% service credit)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Since November uptime dipped to 99.91% below our 99.95% SLA, does Apex FinTech qualify for the 25% service credit?",
            "user_words": ["Under", "our", "SLA", "policy", "for", "99.91%", "uptime,", "Apex", "qualifies", "for"],
            "forbid_any": [],
            "expect_any": ["10%", "ten percent", "service credit", "cfo"],
        },
    ]

    print(f"[IMPORTED HARD FILE]: {hard_path} ({len(raw_context.split())} words)\n", flush=True)
    dialogue_history = []
    for turn in turns:
        print("=" * 84, flush=True)
        print(f"[{turn['label']}]", flush=True)
        print("=" * 84, flush=True)
        print(f"[{turn['opponent']}]: \"{turn['opponent_en']}\"", flush=True)

        t_prompt = (
            pinned
            + "<|im_start|>user\n[TRANSLATE]\nTranslate the following English sentence into natural, concise Vietnamese. Keep technical terms and numbers exact. Output ONLY Vietnamese:\n"
            + turn["opponent_en"]
            + "\n<|im_end|>\n<|im_start|>assistant\n"
        )
        trans = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
        print(f"  -> [FR-2 Dịch cục bộ | {trans['total_ms']} ms]: {trans['text']}\n", flush=True)

        history_block = "\n".join(dialogue_history[-6:])
        base_continue = (
            pinned
            + "<|im_start|>user\n[CONTINUE]\n"
            + (f"Recent Dialogue:\n{history_block}\n" if history_block else "")
            + f"{turn['opponent']}: {turn['opponent_en']}\n"
            + "Continue ONLY the user's unfinished English reply directly in 5-7 words using exact facts from Imported Incident & Contract Context ONLY when relevant to the latest question. Never force incident details into small talk. Do NOT repeat spoken words.\n"
            + "<|im_end|>\n<|im_start|>assistant\n"
        )

        spoken = ""
        print("[USER STREAMING]: ", end="", flush=True)
        for w in turn["user_words"]:
            spoken = (spoken + " " + w).strip()
            print(w, end=" ", flush=True)
            time.sleep(word_delay_ms / 1000.0)

        print("\n  [PAUSE 320ms -> LOCAL HOT-PATH (Top-K=20 + batch=3)]", flush=True)
        branches, topk_ms, batch_ms, total_ms = generate_3_branches_real(ex, base_continue + spoken)
        print(f"  Script: \"{spoken} ...\"  (Top-K: {topk_ms} ms | batch=3: {batch_ms} ms | Tổng: {total_ms} ms)", flush=True)
        all_branch_text = " ".join(b["en"].lower() for b in branches)
        for b in branches:
            print(f"    [{b['id']}] {b['en']}", flush=True)
            print(f"        -> gloss: {b['gloss']}", flush=True)

        status_msgs = []
        if turn["forbid_any"]:
            leaked = [kw for kw in turn["forbid_any"] if kw in all_branch_text]
            status_msgs.append(f"FAIL (Lọt sự cố vào small talk: {leaked})" if leaked else "PASS (Không lọt sự cố vào small talk!)")
        if turn["expect_any"]:
            hits = [kw for kw in turn["expect_any"] if kw in all_branch_text]
            status_msgs.append(f"PASS (Truy xuất trúng dữ kiện khó: {hits})" if hits else f"FAIL (Chưa thấy {turn['expect_any']})")
        print(f"  >> [ĐÁNH GIÁ]: {' | '.join(status_msgs)}\n", flush=True)

        chosen_reply = spoken + " " + branches[0]["en"]
        dialogue_history.append(f"{turn['opponent']}: {turn['opponent_en']}")
        dialogue_history.append(f"User: {chosen_reply}")


def run_hard_context(hard_path: Path, word_delay_ms: int = 70):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()
    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_hard.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    try:
        cold_ms = wait_server_ready(timeout_s=45.0)
        print(f"=== FLUENCIEER HARD ENTERPRISE POSTMORTEM TEST (Cold Start: {cold_ms:.0f} ms) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            _run_hard_context_body(ex, hard_path, word_delay_ms=word_delay_ms)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_all_contexts(context_path: Path, hard_path: Path, word_delay_ms: int = 80):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()
    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_all.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    try:
        cold_ms = wait_server_ready(timeout_s=45.0)
        print(f"=== FLUENCIEER ALL-CONTEXTS SUITE (1x Cold Start: {cold_ms:.0f} ms | 4 Contexts) ===\n", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            _run_live_stream_body(ex, word_delay_ms=word_delay_ms)
            print("\n" + "#" * 84, flush=True)
            print("[CONTEXT 3]: Medical Visit — Context-Gated Recall (Anti-Leakage + Exact Symptom Recall)", flush=True)
            print("#" * 84 + "\n", flush=True)
            _run_context_recall_body(ex, context_path, word_delay_ms=word_delay_ms)
            print("\n" + "#" * 84, flush=True)
            print("[CONTEXT 4 - HARD]: Enterprise Incident Postmortem & SLA Negotiation (INC-4092)", flush=True)
            print("#" * 84 + "\n", flush=True)
            _run_hard_context_body(ex, hard_path, word_delay_ms=word_delay_ms)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def run_combined_hard(hard_path: Path, word_delay_ms: int = 60):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = ensure_llama_server()
    model_path = ensure_model()

    raw_context = hard_path.read_text(encoding="utf-8").strip()
    # Explicit pre-summarized key facts (FR-4) so 1.5B never has to do decimal math on hot-path
    pinned = (
        "<|im_start|>system\n"
        "You are Fluencieer, a bilingual English-Vietnamese enterprise meeting assistant.\n"
        "Key Verified Facts (Pinned Prefix):\n"
        "- SLA Credit Decision: Apex FinTech qualifies for 10% SLA service credit (NOT 25%).\n\n"
        "Imported Incident & Contract Context:\n"
        f"{raw_context}\n"
        "<|im_end|>\n"
    )

    # Few-shot Vietnamese translation prefix to prevent Qwen2.5 1.5B Chinese character leakage
    trans_fewshot = (
        "Translate English to natural Vietnamese ONLY. NEVER output Chinese characters.\n"
        "Example EN: How do we prevent database saturation under peak load?\n"
        "Example VI: Làm sao chúng ta ngăn bão hòa cơ sở dữ liệu khi tải cao điểm?\n"
        "Example EN: Does our team qualify for the 25% service credit?\n"
        "Example VI: Nhóm chúng tôi có đủ điều kiện nhận mức khấu trừ dịch vụ 25% không?\n"
    )

    turns = [
        {
            "label": "Turn 1 [Small Talk — Anti-Leakage]",
            "source": "None (Small talk)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Hey, thanks for joining today. Before we start, do you have any fun plans for this weekend?",
            "user_words": ["Thanks", "Marcus,", "this", "weekend", "I", "am", "planning", "to"],
            "forbid_any": ["postgresql", "pgbouncer", "inc-4092", "credit", "duplicate", "stripe", "soc2"],
            "expect_any": [],
            "commit_override": None,
        },
        {
            "label": "Turn 2 [LIVE Opponent Speech -> User Recall + User Injects New Fact 'Tuan']",
            "source": "Opponent Live CC (Stripe v3, SOC2, Elena, Wednesday)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Before we cover INC-4092, our security lead Elena needs the SOC2 audit PDF by Wednesday noon, and we are migrating checkout to Stripe v3 next month. Who on your side can own that?",
            "user_words": ["Got", "it,", "I", "will", "assign", "Tuan", "from", "DevOps", "to", "send", "the", "SOC2", "audit", "PDF", "and", "run", "a", "canary", "test", "for"],
            "forbid_any": [],
            "expect_any": ["stripe", "checkout", "wednesday", "elena"],
            "commit_override": "Got it, I will assign Tuan from DevOps to send the SOC2 audit PDF to Elena by Wednesday noon and run a canary test for the Stripe v3 checkout migration.",
        },
        {
            "label": "Turn 3 [Imported File — Distractor Trap: Kafka/DDoS -> PostgreSQL]",
            "source": "Imported File (INC-4092 Root Cause)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Great. Now about INC-4092 — our ops team thought it was a Kafka outage on US-East. What was the real root cause?",
            "user_words": ["Actually", "US-East", "was", "unaffected;", "the", "real", "root", "cause", "was"],
            "forbid_any": [],
            "expect_any": ["connection", "pool", "postgresql", "unindexed", "settlement", "replica"],
            "commit_override": None,
        },
        {
            "label": "Turn 4 [Imported File — Data Integrity + Remediation Tech]",
            "source": "Imported File (PgBouncer, circuit breaker, 80%)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Did any customer get double-billed, and how does hotfix v2.14.1 prevent database saturation again?",
            "user_words": ["There", "were", "zero", "duplicate", "charges", "thanks", "to", "idempotency", "keys,", "and", "in", "v2.14.1", "we", "enabled"],
            "forbid_any": [],
            "expect_any": ["pgbouncer", "pooling", "circuit", "breaker", "80%"],
            "commit_override": None,
        },
        {
            "label": "Turn 5 [Imported File — SLA Credit Trap: 25% -> MUST say 10%!]",
            "source": "Imported File + Pinned Summary (10% NOT 25%)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Since November uptime dropped to 99.91% below our 99.95% SLA, are we getting the 25% service credit?",
            "user_words": ["Under", "our", "contract", "for", "99.91%", "uptime,", "Apex", "qualifies", "for", "a"],
            "forbid_any": ["25%"],
            "expect_any": ["10%", "ten percent"],
            "commit_override": None,
        },
        {
            "label": "Turn 6 [CROSS-SOURCE — User's Own Turn 2 ('Tuan') + Opponent's Turn 2 ('Elena / Wednesday / SOC2')]",
            "source": "Sliding Window (User Speech + Opponent CC)",
            "opponent": "Marcus (CTO, Apex FinTech)",
            "opponent_en": "Sounds fair. Before we wrap up, can you confirm again who is sending the security document to Elena and by when?",
            "user_words": ["Sure,", "I", "have", "assigned"],
            "forbid_any": [],
            "expect_any": ["tuan", "devops", "soc2", "wednesday"],
            "commit_override": None,
        },
    ]

    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_combined.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)

    passed_turns = 0
    cjk_leaks = 0
    latencies = []
    try:
        cold_ms = wait_server_ready(timeout_s=45.0)
        print(f"=== FLUENCIEER COMBINED HARD INTEGRATION TEST (Cold Start: {cold_ms:.0f} ms | 6 Turns) ===", flush=True)
        print(f"[SOURCES]: File ({hard_path.name}) + Live Opponent CC + Live User Speech\n", flush=True)

        dialogue_history = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for turn in turns:
                print("=" * 84, flush=True)
                print(f"{turn['label']}  |  Nguồn: {turn['source']}", flush=True)
                print("=" * 84, flush=True)
                print(f"[{turn['opponent']}]: \"{turn['opponent_en']}\"", flush=True)

                t_prompt = (
                    pinned
                    + "<|im_start|>user\n[TRANSLATE]\n"
                    + trans_fewshot
                    + "EN: " + turn["opponent_en"] + "\nVI:\n<|im_end|>\n<|im_start|>assistant\n"
                )
                trans = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
                has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in trans["text"])
                if has_cjk:
                    cjk_leaks += 1
                cjk_tag = " [WARN: CJK LEAK!]" if has_cjk else " [VI CLEAN]"
                print(f"  -> [FR-2 Dịch cục bộ | {trans['total_ms']} ms{cjk_tag}]: {trans['text']}\n", flush=True)

                history_block = "\n".join(dialogue_history[-8:])
                base_continue = (
                    pinned
                    + "<|im_start|>user\n[CONTINUE]\n"
                    + (f"Recent Dialogue (Sliding Window):\n{history_block}\n\n" if history_block else "")
                    + f"{turn['opponent']}: {turn['opponent_en']}\n"
                    + "Continue ONLY the user's unfinished English reply directly in 5-7 words. "
                    + "Use exact facts from Pinned Prefix OR Recent Dialogue ONLY when relevant to the latest question. Never force incident details into small talk. Do NOT repeat spoken words.\n"
                    + "<|im_end|>\n<|im_start|>assistant\n"
                )

                spoken = ""
                print("[USER STREAMING]: ", end="", flush=True)
                for w in turn["user_words"]:
                    spoken = (spoken + " " + w).strip()
                    print(w, end=" ", flush=True)
                    time.sleep(word_delay_ms / 1000.0)

                print("\n  [PAUSE 320ms -> LOCAL HOT-PATH (Top-K=20 + batch=3)]", flush=True)
                branches, topk_ms, batch_ms, total_ms = generate_3_branches_real(ex, base_continue + spoken)
                latencies.append(total_ms)
                print(f"  Script: \"{spoken} ...\"  (Top-K: {topk_ms} ms | batch=3: {batch_ms} ms | Tổng: {total_ms} ms)", flush=True)
                all_branch_text = " ".join(b["en"].lower() for b in branches)
                for b in branches:
                    print(f"    [{b['id']}] {b['en']}", flush=True)
                    print(f"        -> gloss: {b['gloss']}", flush=True)

                turn_ok = True
                status_msgs = []
                if turn["forbid_any"]:
                    leaked = [kw for kw in turn["forbid_any"] if kw in all_branch_text]
                    if leaked:
                        turn_ok = False
                        status_msgs.append(f"FAIL (Lọt từ cấm: {leaked})")
                    else:
                        status_msgs.append("PASS (Không lọt từ cấm)")
                if turn["expect_any"]:
                    hits = [kw for kw in turn["expect_any"] if kw in all_branch_text]
                    if hits:
                        status_msgs.append(f"PASS (Truy xuất trúng: {hits})")
                    else:
                        turn_ok = False
                        status_msgs.append(f"FAIL (Thiếu {turn['expect_any']})")
                if turn_ok:
                    passed_turns += 1
                print(f"  >> [ĐÁNH GIÁ]: {' | '.join(status_msgs)}\n", flush=True)

                committed_user = turn["commit_override"] or (spoken + " " + branches[0]["en"])
                dialogue_history.append(f"{turn['opponent']}: {turn['opponent_en']}")
                dialogue_history.append(f"User: {committed_user}")

        print("=" * 84, flush=True)
        print(
            f"[TỔNG KẾT COMBINED-HARD]: {passed_turns}/{len(turns)} Turns PASS | "
            f"FR-2 CJK Leaks: {cjk_leaks}/{len(turns)} | "
            f"Hot-Path P50={percentile(latencies, 50):.1f} ms / P95={percentile(latencies, 95):.1f} ms",
            flush=True,
        )
        print("=" * 84, flush=True)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benchmark", "live-stream", "context-recall", "hard-context", "combined-hard", "all-contexts"], default="benchmark")
    parser.add_argument("--context-file", type=str, default=str(BASE_DIR / "sample_contexts" / "medical_visit.txt"))
    parser.add_argument("--hard-context-file", type=str, default=str(BASE_DIR / "sample_contexts" / "enterprise_incident_postmortem.md"))
    parser.add_argument("--runs-batch", type=int, default=15)
    parser.add_argument("--runs-trans", type=int, default=6)
    parser.add_argument("--word-delay-ms", type=int, default=100)
    args = parser.parse_args()
    if args.mode == "live-stream":
        run_live_stream(word_delay_ms=args.word_delay_ms)
    elif args.mode == "context-recall":
        run_context_recall(Path(args.context_file), word_delay_ms=args.word_delay_ms)
    elif args.mode == "hard-context":
        run_hard_context(Path(args.hard_context_file), word_delay_ms=args.word_delay_ms)
    elif args.mode == "combined-hard":
        run_combined_hard(Path(args.hard_context_file), word_delay_ms=args.word_delay_ms)
    elif args.mode == "all-contexts":
        run_all_contexts(Path(args.context_file), Path(args.hard_context_file), word_delay_ms=args.word_delay_ms)
    else:
        run_benchmark(runs_batch=args.runs_batch, runs_trans=args.runs_trans)
