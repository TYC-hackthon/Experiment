import csv
import os
import re
import sys
import time
import requests

BASE_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:5000/api")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "https://sheep.ysh.xx.kg")
DATASET_FILE = "dataset/ds.csv"
OUTPUT_FILE = "Experiment/final.csv"

CSV_FIELDS = [
    "ID",
    "model",
    "branch",
    "selection",
    "answer",
    "correct",
    "time",
    "tokens",
    "response"
]

TARGET_MODELS = [
    "gemma3:4b",
    "gemma3:12b",
    "gemma4:12b",
    "qwen3.5:latest",
    "llama3.2:1b"
]

MODEL_FALLBACKS = {
    "qwen": ["qwen3.5:latest", "qwen:9b", "qwen2.5:7b"],
    "qwen3.5:latest": ["qwen3.5:latest", "qwen:9b", "qwen2.5:7b"],
    "llama3.2": ["llama3.2:1b", "llama3.2"],
    "llama3.2:1b": ["llama3.2:1b", "llama3.2"]
}

def extract_choice(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    if text.upper() in ["A", "B", "C", "D"]:
        return text.upper()
    
    match = re.search(r'(?:answer|choice|option|correct|\b|\()?([A-D])(?:\b|\.|\)|:)', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    for char in text:
        if char in ["A", "B", "C", "D"]:
            return char
    return ""

def load_existing_records(file_path: str):
    completed = set()
    if not os.path.exists(file_path):
        return completed
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q_id = row.get("ID", "")
                model = row.get("model", "")
                branch_str = row.get("branch", "")
                if q_id and model:
                    completed.add((q_id, model, branch_str))
    except Exception as e:
        print(f"[Warning] Failed to read existing {file_path}: {e}")
    return completed

def init_output_csv(file_path: str):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

def append_record(file_path: str, record: dict):
    with open(file_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(record)
        f.flush()

def fetch_available_models(base_url: str):
    try:
        url = f"{base_url}/ollama/models"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            return resp.json().get("data", {}).get("models", [])
    except Exception:
        pass
    return []

def clear_ollama_cache(model: str, ollama_url: str = OLLAMA_URL):
    try:
        url = f"{ollama_url.rstrip('/')}/api/generate"
        requests.post(url, json={"model": model, "keep_alive": 0}, timeout=10)
    except Exception as e:
        print(f"[Warning] Failed to clear Ollama cache for model {model}: {e}", flush=True)

def warmup_model(model: str, system_prompt: str):
    print(f"[{model}] Warming up model in VRAM...", flush=True)
    try:
        send_chat(
            prompt="Hi",
            parent_id=None,
            system_prompt=system_prompt,
            model=model,
            timeout=120,
            keep_alive="5m"
        )
        print(f"[{model}] Warm-up complete.", flush=True)
    except Exception as e:
        print(f"[{model}] Warm-up failed: {e}", flush=True)

def send_chat(prompt: str, parent_id=None, system_prompt=None, model="gemma3:4b", max_retries=5, timeout=300, keep_alive=None):
    payload = {
        "provider": "ollama",
        "model": model,
        "ollama_base_url": OLLAMA_URL,
        "message": prompt
    }
    if parent_id is not None:
        payload["parent_id"] = parent_id
    if system_prompt is not None:
        payload["system_prompt"] = system_prompt
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    models_to_try = MODEL_FALLBACKS.get(model, [model])

    for current_model in models_to_try:
        payload["model"] = current_model
        for attempt in range(1, max_retries + 1):
            try:
                start_t = time.time()
                resp = requests.post(f"{BASE_URL}/chat", json=payload, timeout=timeout)
                elapsed_t = round(time.time() - start_t, 4)

                if resp.status_code == 200:
                    res_data = resp.json().get("data", {})
                    load_duration = res_data.get("load_duration", 0.0)
                    total_duration = res_data.get("total_duration", 0.0)
                    eval_duration = res_data.get("eval_duration", 0.0)
                    prompt_eval_duration = res_data.get("prompt_eval_duration", 0.0)

                    if total_duration > 0 and load_duration > 0:
                        net_time = round(max(0.0, total_duration - load_duration), 4)
                    elif eval_duration > 0 or prompt_eval_duration > 0:
                        net_time = round(eval_duration + prompt_eval_duration, 4)
                    else:
                        net_time = round(max(0.0, elapsed_t - load_duration), 4)

                    res_data["elapsed_time"] = elapsed_t
                    res_data["net_time"] = net_time
                    res_data["used_model"] = current_model
                    return res_data
                elif resp.status_code == 404 and current_model != models_to_try[-1]:
                    print(f"[Warning] Model {current_model} returned 404. Trying fallback...")
                    break
                else:
                    print(f"[Retry {attempt}/{max_retries}] HTTP {resp.status_code} ({resp.text[:120]!r}) for {current_model}. Waiting {attempt * 3}s...")
                    time.sleep(attempt * 3)
            except Exception as e:
                print(f"[Retry {attempt}/{max_retries}] Exception: {e} for {current_model}. Waiting {attempt * 3}s...")
                time.sleep(attempt * 3)

    raise RuntimeError(f"Failed send_chat for model {model} after {max_retries} attempts.")

def run_experiment():
    print("Checking backend API connection...")
    try:
        health_resp = requests.get(f"{BASE_URL}/health", timeout=5)
        if health_resp.status_code != 200:
            print(f"[Error] Backend health check returned status {health_resp.status_code}.")
            sys.exit(1)
    except Exception as e:
        print(f"[Error] Cannot connect to Backend at {BASE_URL}. Ensure start-dev.sh is running.")
        print(f"Details: {e}")
        sys.exit(1)

    if not os.path.exists(DATASET_FILE):
        print(f"[Error] Dataset file {DATASET_FILE} not found.")
        sys.exit(1)

    import pandas as pd
    df = pd.read_csv(DATASET_FILE)
    print(f"Loaded {len(df)} questions from {DATASET_FILE}.")

    init_output_csv(OUTPUT_FILE)
    completed_keys = load_existing_records(OUTPUT_FILE)
    print(f"Found {len(completed_keys)} existing records in {OUTPUT_FILE}.")

    available_models = fetch_available_models(BASE_URL)
    print(f"Available Ollama models from backend: {available_models}")

    selected_models = []
    for tm in TARGET_MODELS:
        if tm in available_models:
            selected_models.append(tm)
        elif tm == "qwen" or tm.startswith("qwen"):
            found_qwen = next((m for m in available_models if "qwen" in m), None)
            if found_qwen:
                selected_models.append(found_qwen)
            else:
                selected_models.append(tm)
        elif tm == "llama3.2" or tm.startswith("llama3.2"):
            found_llama = next((m for m in available_models if "llama3.2" in m), None)
            if found_llama:
                selected_models.append(found_llama)
            else:
                selected_models.append(tm)
        else:
            selected_models.append(tm)

    selected_models = list(dict.fromkeys(selected_models))
    print(f"Models to test: {selected_models}")

    system_prompt = (
        "You are a reading comprehension test assistant. "
        "For any multiple choice question, reply with ONLY ONE uppercase letter (A, B, C, or D) corresponding to the correct choice."
    )

    for model in selected_models:
        print(f"\n========================================", flush=True)
        print(f" Starting evaluation for model: {model}", flush=True)
        print(f"========================================", flush=True)

        clear_ollama_cache(model)

        for branch_flag in [False, True]:
            branch_label = "Branching (branch=True)" if branch_flag else "Linear (branch=False)"
            print(f"\n--- Model: {model} | Mode: {branch_label} ---", flush=True)

            clear_ollama_cache(model)
            warmup_model(model, system_prompt)

            current_pid = None
            paragraph_node_id = None
            current_parent_id = None

            total_questions = len(df)
            for idx, row in df.iterrows():
                progress_pct = ((idx + 1) / total_questions) * 100
                progress_str = f"{idx + 1}/{total_questions} ({progress_pct:.1f}%)"
                q_id = str(row["id"]).strip()
                pid = str(row["pid"]).strip()
                expected_ans = str(row["answer"]).strip().upper()
                paragraph_text = str(row["paragraph"]).strip()
                question_text = str(row["question"]).strip()

                key = (q_id, model, str(branch_flag))
                if key in completed_keys:
                    print(f"[{model}][{branch_label}][{progress_str}] Skipping Q: {q_id} (Already recorded)", flush=True)
                    continue

                if pid != current_pid:
                    current_pid = pid
                    paragraph_node_id = None
                    current_parent_id = None

                if paragraph_node_id is None:
                    try:
                        print(f"[{model}][{branch_label}][{progress_str}] Sending paragraph for PID: {pid}", flush=True)
                        para_res = send_chat(
                            prompt=paragraph_text,
                            parent_id=None,
                            system_prompt=system_prompt,
                            model=model,
                            timeout=300,
                            keep_alive="5m"
                        )
                        paragraph_node_id = para_res.get("currentNodeId") or para_res.get("current_node_id")
                        current_parent_id = paragraph_node_id
                    except Exception as e:
                        print(f"[{model}][{branch_label}][{progress_str}] Error sending paragraph for PID {pid}: {e}", flush=True)
                        current_pid = None
                        paragraph_node_id = None
                        current_parent_id = None
                        time.sleep(2)
                        continue

                parent_id = paragraph_node_id if branch_flag else current_parent_id

                try:
                    res = send_chat(
                        prompt=question_text,
                        parent_id=parent_id,
                        system_prompt=system_prompt,
                        model=model,
                        timeout=300,
                        keep_alive="5m"
                    )

                    response_text = res.get("content", "").strip()
                    extracted_ans = extract_choice(response_text)
                    is_correct = (extracted_ans == expected_ans) if extracted_ans else False
                    elapsed_time = res.get("net_time") if res.get("net_time") is not None else res.get("elapsed_time", 0.0)
                    token_used = res.get("token_used") or res.get("tokens_used", 0)

                    if not branch_flag:
                        current_parent_id = res.get("currentNodeId") or res.get("current_node_id")

                    record = {
                        "ID": q_id,
                        "model": model,
                        "branch": str(branch_flag),
                        "selection": extracted_ans,
                        "answer": expected_ans,
                        "correct": str(is_correct),
                        "time": elapsed_time,
                        "tokens": token_used,
                        "response": response_text
                    }

                    append_record(OUTPUT_FILE, record)
                    completed_keys.add(key)

                    print(f"[{model}][{branch_label}][{progress_str}] Q: {q_id} | Expected: {expected_ans} | Got: {extracted_ans} | Correct: {is_correct} | Time: {elapsed_time}s | Tokens: {token_used}", flush=True)

                except Exception as e:
                    print(f"[{model}][{branch_label}][{progress_str}] Error processing Q {q_id}: {e}", flush=True)
                    if not branch_flag:
                        current_parent_id = None
                    time.sleep(2)

    print("\nExperiment execution completed.")
    print(f"Results stored in {OUTPUT_FILE}")

if __name__ == "__main__":
    run_experiment()
