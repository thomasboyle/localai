import json, os, subprocess, time, urllib.request

SRV = r"D:\C++\LocalAI\llama.cpp\build-cuda-inkling2\bin\llama-server.exe"
MODEL = r"D:\C++\LocalAI\models\Inkling-2-Mini-UD-Q4_K_M.gguf"
PORT = 8093
PROMPT = ("Explain the memory hierarchy of a CPU and how a matrix multiplication should be tiled for it. " * 40).strip()

def post(path, payload, timeout=180):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def wait_ready(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()
            return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("server not ready")

def run(label, extra, env_extra=None):
    cmd = [
        SRV, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--no-ui",
        "-c", "16384", "-ngl", "99", "-t", "8", "-tb", "16", "-fa", "on", "-np", "1", "--jinja",
        "-fit", "off", "--load-mode", "none", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
        "-ot", r"blk\.([0-5]|1[5-9]|2[0-3])\.ffn_.*_exps\.=CPU,token_embd\.weight=CPU",
    ] + extra
    env = os.environ.copy()
    env["PATH"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;" + env.get("PATH", "")
    if env_extra:
        env.update(env_extra)
    log_path = rf"D:\C++\LocalAI\{label}.log"
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        wait_ready(proc)
        # warmup
        post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0, "cache_prompt": False})
        body = post("/completion", {
            "prompt": PROMPT,
            "n_predict": 64,
            "temperature": 0,
            "cache_prompt": False,
            "timings_per_token": False,
        })
        t = body.get("timings", {})
        print(f"{label}: pp={t.get('prompt_per_second'):.2f} t/s ({t.get('prompt_n')} tok)  tg={t.get('predicted_per_second'):.2f} t/s ({t.get('predicted_n')} tok)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

if __name__ == "__main__":
    run("off_base", ["--no-op-offload"])
    run("off_on", [], {"GGML_OP_OFFLOAD_MIN_BATCH": "32"})
