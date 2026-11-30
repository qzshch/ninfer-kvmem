import argparse
import concurrent.futures
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
MODEL = "inkling-2-mini"
PLACEHOLDER = "ARCHIVEFILLERPLACEHOLDERXZ"
SHORT = "The first five prime numbers are 2, 3, 5, 7, 11. The next five prime numbers are"
EVENT_LOCK = threading.Lock()


def request(path, body=None, timeout=15):
    data = json.dumps(body, separators=(",", ":")).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{path} HTTP {error.code}: {error.read(512).decode(errors='replace')}") from error


def read(path, body=None, timeout=15):
    with request(path, body, timeout) as response:
        return json.load(response)


def tokenize(text):
    return read("/tokenize", {"content": text, "parse_special": True})["tokens"]


def progress(name, event, **fields):
    with EVENT_LOCK:
        print(json.dumps({"name": name, "event": event, "at": time.monotonic(), **fields},
                         ensure_ascii=False), flush=True)


def run(name, prompt, output_tokens=192, stop=None, observe_progress=False):
    body = {
        "model": MODEL, "prompt": prompt, "n_predict": output_tokens,
        "temperature": 0, "top_k": 1, "seed": 42, "stream": True, "return_tokens": True,
        "response_fields": ["content", "timings", "stop", "stop_type", "id_slot", "tokens", "kvmem",
                            "tokens_evaluated", "tokens_cached", "tokens_predicted"],
    }
    if stop:
        body["stop"] = stop
    if observe_progress:
        body["return_progress"] = True
        body["response_fields"].append("prompt_progress")
    started = time.monotonic()
    next_progress = started
    first = None
    timings = None
    chunks = []
    result = None
    progress(name, "submit", token_array_length=len(prompt) if isinstance(prompt, list) else None)
    with request("/completion", body, timeout=10800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                progress(name, "server_error", detail=event["error"])
                raise RuntimeError(f"{name}: {event['error']}")
            if event.get("prompt_progress") and time.monotonic() >= next_progress:
                progress(name, "prefill_progress", stats=event["prompt_progress"])
                next_progress = time.monotonic() + 20
            if event.get("content"):
                if first is None:
                    first = time.monotonic() - started
                    progress(name, "first_token", seconds=first)
                chunks.append(event["content"])
            if event.get("stop"):
                result = event
            if event.get("timings"):
                timings = event["timings"]
    if result is None:
        raise RuntimeError(f"{name}: stream ended without completion metadata")
    result["content"] = "".join(chunks) or result.get("content", "")
    result["timings"] = result.get("timings", timings)
    result["client_wall_s"] = time.monotonic() - started
    result["client_ttft_s"] = first
    progress(name, "done", evaluated=result.get("tokens_evaluated"),
             slot=result.get("id_slot"), timings=result.get("timings"),
             wall_s=result["client_wall_s"])
    if result.get("tokens_predicted", 0) == 0:
        raise RuntimeError(f"{name}: empty generation")
    if not result["content"] and result.get("tokens"):
        result["unparsed_generated_text"] = read("/detokenize", {"tokens": result["tokens"]})["content"]
    if isinstance(prompt, list) and result.get("tokens_evaluated") != len(prompt):
        raise RuntimeError(f"{name}: submitted {len(prompt)} tokens, server reports {result.get('tokens_evaluated')}")
    return result


def rendered(user):
    return read("/apply-template", {
        "model": MODEL, "messages": [{"role": "user", "content": user}],
        "chat_template_kwargs": {"enable_thinking": False},
    })["prompt"]


def filler(length, lane):
    ids = tokenize(f"\nArchive {lane} contains ordinary descriptions of clouds and mountain trails. ")
    return (ids * ((length + len(ids) - 1) // len(ids)))[:length]


def exactly(user, length, lane):
    cooked = rendered(user)
    if cooked.count(PLACEHOLDER) != 1:
        raise RuntimeError("template did not preserve the filler position")
    a, b = cooked.split(PLACEHOLDER)
    start, end = tokenize(a), tokenize(b)
    return start + filler(length - len(start) - len(end), lane) + end


def memory():
    props = read("/props")
    return props["kvmem"]["usage"]


def cold():
    code = "MALLOW-61483"
    user = (
        "Read the archive and answer the question at the end.\n"
        + ("Old routine observation about river water. " * 95)
        + f"\nThe sealed key for label FROSTY-BIRCH is {code}.\n"
        + PLACEHOLDER
        + "\nWhat is the sealed key for FROSTY-BIRCH? Reply with the exact key only."
    )
    control = run("cold-control-short", exactly(user, 1200, "birch"))
    prompt = exactly(user, 14336, "birch")
    before = memory()
    result = run("cold-recall", prompt)
    after = memory()
    fields = ("disk_read_bytes", "disk_written_bytes", "disk_hits", "disk_errors",
              "history_restored_bytes")
    delta = {key: after[key] - before[key] for key in fields}
    return {"control": control, "recall": result, "delta": delta,
            "control_answer_matched": code in control["content"],
            "answer_matched": code in result["content"]}


def long_prompt(length, lane, one_answer=False):
    markers = ("BLUE ORCHARD", "RED MARBLE", "SILVER HARBOR")
    marker = markers[lane]
    instruction = (f"Reply with exactly these words: {marker}" if one_answer
                   else f"Write the phrase {marker} eight times, separated by commas. "
                        "Output only the repeated phrase.")
    user = ("Read this archive and follow the instruction after it.\n" + PLACEHOLDER
            + "\n" + instruction)
    return exactly(user, length, lane), marker


def lane_snapshot():
    items = read("/slots")
    if isinstance(items, dict):
        items = items.get("slots", [])
    return [{k: slot[k] for k in ("id", "is_processing", "n_past", "n_ctx")
             if k in slot} for slot in items]


def parallel(length):
    prompts = [long_prompt(length, lane, one_answer=True) for lane in range(3)]
    barrier = threading.Barrier(3)
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.5):
            try:
                snap = lane_snapshot()
                samples.append({"at": time.monotonic(), "slots": snap})
            except (OSError, ValueError, RuntimeError):
                continue

    thread = threading.Thread(target=monitor, name="slot-monitor")
    thread.start()
    try:
        def task(lane):
            prompt, marker = prompts[lane]
            barrier.wait(timeout=10)
            result = run(f"lane-{lane}", prompt, observe_progress=length > 100000)
            result["expected_marker_present"] = marker in result["content"]
            result["exact_final_answer"] = marker == result["content"].strip()
            result["expected_marker"] = marker
            result["marker_in_unparsed_generation"] = marker in result.get("unparsed_generated_text", "")
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(task, range(3)))
    finally:
        stop.set()
        thread.join(timeout=17)
    peak = max((sum(bool(s.get("is_processing")) for s in row["slots"]) for row in samples),
               default=0)
    return {"lanes": results, "peak_active_slots": peak, "slot_samples": samples,
            "memory_after": memory()}


def main():
    parser = argparse.ArgumentParser()
    global BASE
    parser.add_argument("phase", choices=("smoke", "cold", "single", "draft", "triple"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--length", type=int, default=524032)
    parser.add_argument("--base-url", default=BASE)
    args = parser.parse_args()
    BASE = args.base_url.rstrip("/")
    phase = args.phase
    result = {"phase": phase}
    if phase == "smoke":
        result["chat"] = read("/v1/chat/completions", {
            "model": MODEL, "messages": [{"role": "user", "content":
                "Reply with exactly this one word: READY"}], "temperature": 0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120)
        result["raw"] = run("baseline-raw", SHORT, 48)
    elif phase == "cold":
        result.update(cold())
    elif phase == "single":
        prompt, marker = long_prompt(args.length, 0)
        result["request"] = run("single-long", prompt)
        result["answer_matched"] = marker in result["request"]["content"]
        result["memory_after"] = memory()
    elif phase == "draft":
        result["raw"] = run("draft-raw", SHORT, 48)
        result["parallel"] = parallel(args.length)
    elif phase == "triple":
        result.update(parallel(args.length))
    args.destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
