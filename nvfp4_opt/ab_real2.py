import json, os, subprocess, time, shutil, statistics, urllib.request, hashlib
BIN = r"D:\C++\LocalAI\llama.cpp\build-cuda-inkling2\bin"
SRV = BIN + r"\llama-server.exe"
MODEL = r"D:\C++\LocalAI\models\Inkling-2-Mini-UD-Q4_K_M.gguf"
PORT = 8093
PROMPT = ("Explain the memory hierarchy of a CPU and how a matrix multiplication should be tiled for it. " * 40).strip()
DLLS = {"old": BIN + r"\ggml-cpu.dll.bak-20261204-2135", "new": BIN + r"\ggml-cpu.dll.opt-v3"}
ACTIVE = BIN + r"\ggml-cpu.dll"
NRUNS = 8
results = {"old": [], "new": []}

def post(path, payload, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def wait_ready(proc, timeout=400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read(); return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("server not ready")

def cpu_load():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples | % { [math]::Round($_.CookedValue,1) }"], capture_output=True, text=True).stdout.split()
    return out

def run(which, tag):
    shutil.copyfile(DLLS[which], ACTIVE)
    h = hashlib.md5(open(ACTIVE, "rb").read()).hexdigest()[:8]
    cmd = [SRV, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--no-ui",
        "-c", "16384", "-ngl", "99", "-t", "8", "-tb", "16", "-fa", "on", "-np", "1", "--jinja",
        "-fit", "off", "--load-mode", "none", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ot", r"blk\.([0-5]|1[5-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU", "--no-op-offload"]
    env = os.environ.copy()
    env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;" + env.get("PATH", "")
    log = open(rf"D:\C++\LocalAI\nvfp4_opt\real2_{tag}.log", "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(proc)
        post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0, "cache_prompt": False})
        texts = []
        for i in range(NRUNS):
            b = post("/completion", {"prompt": PROMPT, "n_predict": 64, "temperature": 0, "cache_prompt": False})
            t = b["timings"]
            results[which].append((t["prompt_per_second"], t["predicted_per_second"], t["prompt_n"], t["predicted_n"]))
            texts.append(b["content"])
            print(f"{tag} [{which} dll {h}] run{i}: pp={t['prompt_per_second']:.2f} t/s ({t['prompt_n']} tok) tg={t['predicted_per_second']:.2f} t/s ({t['predicted_n']} tok) cpu_before={cpu_load()}", flush=True)
        return texts
    finally:
        proc.terminate()
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill()
        log.close()
        time.sleep(3)

texts = {}
try:
    for tag, w in [("A1", "old"), ("B1", "new"), ("B2", "new"), ("A2", "old")]:
        texts.setdefault(w, []).extend(run(w, tag))
finally:
    shutil.copyfile(DLLS["new"], ACTIVE)
    print("restored optimized dll:", hashlib.md5(open(ACTIVE, "rb").read()).hexdigest() == hashlib.md5(open(DLLS["new"], "rb").read()).hexdigest(), flush=True)
for w in ("old", "new"):
    r = results[w]
    if r:
        print(w, "pp best %.2f median %.2f | tg best %.2f median %.2f | n=%d" % (max(x[0] for x in r), statistics.median(x[0] for x in r), max(x[1] for x in r), statistics.median(x[1] for x in r), len(r)))
if texts.get("old") and texts.get("new"):
    print("identical output text across all runs:", len(set(texts["old"] + texts["new"])) == 1, "| distinct outputs:", len(set(texts["old"] + texts["new"])))

