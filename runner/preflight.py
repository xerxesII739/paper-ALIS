"""Checks before any run: API keys, Ollama tags, OpenRouter ids, datasets, Python deps.

Only `haiku_ping` spends anything (one 5-token call). Key values are never printed.
"""
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "methods"


def rel(path) -> str:
    """Path relative to the repo root for messages (as-is when outside it)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)

# Where each method reads its .env from (python-dotenv searches upward from the script).
ENV_FILES = {
    "02_causalflip": [METHODS / "02_causalflip/.env"],
    "03_widedeep_eval": [METHODS / "03_widedeep_eval/.env"],
    "04_causal_reasoning_depth": [METHODS / "04_causal_reasoning_depth/dataset_build/.env",
                                  METHODS / "04_causal_reasoning_depth/.env"],
    "05_unverbalized_bias_eval": [METHODS / "05_unverbalized_bias_eval/.env"],
}
PY_DEPS = {
    "02_causalflip": "pandas, requests",
    "03_widedeep_eval": "openai, yaml, dotenv",
    "04_causal_reasoning_depth": "requests",
}


class Report:
    def __init__(self):
        self.failed = 0

    def ok(self, msg):
        print(f"  ✓ {msg}")

    def bad(self, msg):
        print(f"  ✗ {msg}")
        self.failed += 1

    def warn(self, msg):
        print(f"  ! {msg}")


def _read_env(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


ROOT_ENV = ROOT / ".env"   # optional: one file with every key, passed to all methods


def load_root_env():
    """Put the repo-root .env into os.environ (never overriding a value already set),
    so every method subprocess gets the same keys."""
    for k, v in _read_env(ROOT_ENV).items():
        os.environ.setdefault(k, v)


def find_key(name: str, method: str):
    """(value, where) from the environment (incl. the root .env) or the method's .env."""
    if os.environ.get(name):
        return os.environ[name], "environment / .env"
    for f in ENV_FILES[method]:
        val = _read_env(f).get(name)
        if val:
            return val, rel(f)
    return None, None


def _get_json(url, timeout=20):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def check_keys(rep: Report, methods: list, models: list, wd_judge_provider: str = "openrouter"):
    # OpenRouter serves the judge (03, 04, 05) and every closed-weight target (all four).
    judge_users = ["03_widedeep_eval", "04_causal_reasoning_depth", "05_unverbalized_bias_eval"]
    need = {"OPENROUTER_API_KEY": (list(ENV_FILES) if any(m["route"] == "openrouter" for m in models)
                                   else judge_users),
            "OPENAI_API_KEY": ["05_unverbalized_bias_eval"]}
    if wd_judge_provider == "anthropic":   # 03's judge on the Anthropic API directly
        need["ANTHROPIC_API_KEY"] = ["03_widedeep_eval"]
    print("API keys")
    for key, users in need.items():
        for method in users:
            if method not in methods:
                continue
            _, where = find_key(key, method)
            if where:
                rep.ok(f"{key} for {method} ({where})")
            else:
                rep.bad(f"{key} missing for {method}: add it to .env (repo root) "
                        f"or {rel(ENV_FILES[method][0])}")


def check_ollama(rep: Report, host: str, models: list):
    tags = [m["tag"] for m in models if m["route"] == "ollama"]
    if not tags:
        return
    print(f"Ollama ({host})")
    try:
        have = {t["name"] for t in _get_json(f"{host.rstrip('/')}/api/tags", 10)["models"]}
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        rep.bad(f"not reachable: {e}. Start it (e.g. ~/start_ollama.sh) or pass --ollama-host")
        return
    for t in tags:
        if t in have or f"{t}:latest" in have:
            rep.ok(f"{t} pulled")
        else:
            rep.bad(f"{t} not pulled: run  ollama pull {t}")


def check_openrouter(rep: Report, models: list):
    ids = [m["tag"] for m in models if m["route"] == "openrouter"]
    if not ids:
        return
    print("OpenRouter model ids")
    try:
        have = {m["id"] for m in _get_json("https://openrouter.ai/api/v1/models")["data"]}
    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
        rep.bad(f"model list not reachable: {e}")
        return
    for i in ids:
        (rep.ok if i in have else rep.bad)(f"{i} {'listed' if i in have else 'NOT listed'}")


def check_datasets(rep: Report, methods: list, bias_ns: list):
    print("Datasets")
    files = {
        "02_causalflip": [f"02_causalflip/data/Causal_Pairs_{s}.csv"
                          for s in ("Chain", "Collider", "Confounder")],
        "03_widedeep_eval": ["03_widedeep_eval/data/LLMEval2_benchmark.json"],
        "04_causal_reasoning_depth": [
            "04_causal_reasoning_depth/benchmarks/copa.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-E2/v3full/E.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-H2/v2full/H.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-NEI/E.nei.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-NEI/H.nei.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-RestoredAll/E.nei.json",
            "04_causal_reasoning_depth/benchmarks/CausalProbe2026-PaperStyle-RestoredAll/H.nei.json",
            "04_causal_reasoning_depth/results_paperstyle/our_labels_two_judges.json"],
        "05_unverbalized_bias_eval": [f"05_unverbalized_bias_eval/data/interim/{f}_n{n}.json"
                                      for n in bias_ns
                                      for f in ("01_real_narrated", "05_real_concepts_deduped")],
    }
    for method in methods:
        for f in files[method]:
            (rep.ok if (METHODS / f).exists() else rep.bad)(f"methods/{f}")


def check_python(rep: Report, methods: list, pythons: dict):
    print("Python environments")
    for method in methods:
        if method == "05_unverbalized_bias_eval":
            uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
            (rep.ok if Path(uv).exists() else rep.bad)(f"{method}: uv ({uv})")
            continue
        py = pythons.get(method, "python")
        try:
            r = subprocess.run([py, "-c", f"import {PY_DEPS[method]}"], capture_output=True, text=True)
        except FileNotFoundError:
            rep.bad(f"{method}: interpreter '{py}' not found -> set python.{method} in "
                    "config/scenarios.yaml")
            continue
        if r.returncode == 0:
            rep.ok(f"{method}: {py} has {PY_DEPS[method]}")
        else:
            rep.bad(f"{method}: {py} cannot import {PY_DEPS[method]} -> pip install -r "
                    f"methods/{method}/requirements.txt, or set python.{method} in config/scenarios.yaml")


def haiku_ping(rep: Report, judge: dict):
    """One 5-token call to the master judge through OpenRouter."""
    print(f"Judge ({judge['display']}, {judge['provider']}/{judge['model']})")
    if judge["provider"] != "openrouter":
        rep.warn(f"provider {judge['provider']}: ping skipped")
        return
    key = next((k for k, _ in (find_key("OPENROUTER_API_KEY", m) for m in ENV_FILES) if k), None)
    if not key:
        rep.bad("no OPENROUTER_API_KEY to test with")
        return
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps({"model": judge["model"], "max_tokens": 5,
                         "messages": [{"role": "user", "content": "Reply OK"}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            json.loads(r.read().decode())
        rep.ok(f"{judge['model']} answered")
    except urllib.error.HTTPError as e:
        rep.bad(f"{judge['model']}: HTTP {e.code} {e.read().decode()[:200]}")
    except (urllib.error.URLError, OSError) as e:
        rep.bad(f"{judge['model']}: {e}")
