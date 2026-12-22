"""Benchmarks any OpenAI-compatible server: pagedllm, vLLM or llama.cpp.

The same client, prompts and output length are used for every server, so the
numbers can be compared. It keeps C requests in flight until 2 * C (at least 4)
have finished. Prompts are random token IDs and generation ignores the end
token, so every request does the same amount of work.

  python bench/bench_http.py --url http://127.0.0.1:8000 --model NAME --vocab 151643 \
      --concurrency 1,4,16 --label vllm --out vllm.json

Uses only the standard library.
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import time
import urllib.parse


def percentile(values, p):
    v = sorted(values)
    at = p / 100 * (len(v) - 1)
    low = int(at)
    high = min(low + 1, len(v) - 1)
    return v[low] + (at - low) * (v[high] - v[low])


async def request(host, port, body):
    """Returns the arrival time of each streamed piece, relative to sending."""
    reader, writer = await asyncio.open_connection(host, port, limit=1 << 22)
    data = json.dumps(body).encode()
    start = time.perf_counter()
    writer.write(f"POST /v1/completions HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
    await writer.drain()
    status = await reader.readline()
    if b" 200 " not in status:
        raise RuntimeError((status + await reader.read()).decode(errors="replace")[:500])
    times, finish, done = [], None, False
    async for line in reader:
        if not line.startswith(b"data: "):
            continue  # headers, chunk sizes and blank lines
        if line.startswith(b"data: [DONE]"):
            done = True
            break
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
        if event.get("choices"):
            times.append(time.perf_counter() - start)
    writer.close()
    if not done or finish != "length":
        raise RuntimeError(f"request ended early: finish_reason {finish}")
    return times


async def run(args, host, port, concurrency, rng):
    total = max(4, 2 * concurrency)
    prompts = [[rng.randrange(args.vocab) for _ in range(args.prompt)] for _ in range(total)]
    results = []

    async def worker():
        while prompts:
            body = {"model": args.model, "prompt": prompts.pop(), "max_tokens": args.output, "temperature": 0,
                    "ignore_eos": True, "stream": True}
            results.append(await request(host, port, body))

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    seconds = time.perf_counter() - start
    return {
        "tokens_per_s": total * args.output / seconds,
        "ttft": [t[0] * 1000 for t in results],
        "itl": [(b - a) * 1000 for t in results for a, b in zip(t, t[1:])],
        "pieces": sum(map(len, results)) / (total * args.output),
    }


def gpu_memory_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--precision", default="fp16")
    p.add_argument("--vocab", type=int, required=True, help="prompts use token IDs below this")
    p.add_argument("--concurrency", default="1,4,16")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--output", type=int, default=128)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--version", default="unknown", help="version of the server under test")
    p.add_argument("--out")
    args = p.parse_args()
    url = urllib.parse.urlparse(args.url)

    rng = random.Random(0)
    rows = []
    for c in map(int, args.concurrency.split(",")):
        await run(args, url.hostname, url.port, c, rng)  # warm-up
        runs = [await run(args, url.hostname, url.port, c, rng) for _ in range(args.runs)]
        speed = [r["tokens_per_s"] for r in runs]
        ttft = [t for r in runs for t in r["ttft"]]
        itl = [t for r in runs for t in r["itl"]]
        row = {
            "concurrency": c,
            "requests_per_run": max(4, 2 * c),
            "output_tokens_per_s": {"median": statistics.median(speed), "min": min(speed), "max": max(speed)},
            "ttft_ms": {"p50": percentile(ttft, 50), "p99": percentile(ttft, 99)},
            "itl_ms": {"p50": percentile(itl, 50), "p99": percentile(itl, 99)},
            # 1.0 means one streamed piece per token. Below that, a server grouped
            # tokens and its itl is not a per-token time.
            "pieces_per_token": statistics.mean(r["pieces"] for r in runs),
        }
        rows.append(row)
        print(f"{args.label} concurrency {c}: {row['output_tokens_per_s']['median']:.1f} tok/s, ttft p50 {row['ttft_ms']['p50']:.1f} ms, "
              f"itl p50 {row['itl_ms']['p50']:.2f} p99 {row['itl_ms']['p99']:.2f} ms, {row['pieces_per_token']:.2f} pieces/token", flush=True)
    result = {
        "benchmark": "http", "server": args.label, "server_version": args.version, "precision": args.precision,
        "commit": os.environ.get("PAGEDLLM_COMMIT", "unknown"), "driver": os.environ.get("PAGEDLLM_DRIVER", "unknown"),
        "model": args.model, "prompt_tokens": args.prompt, "output_tokens": args.output, "runs": args.runs,
        "gpu_memory_mib": gpu_memory_mib(), "results": rows,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


asyncio.run(main())
