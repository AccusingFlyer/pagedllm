"""End-to-end test of the HTTP server on the tiny random model.

  python tests/test_server.py SERVER_BINARY MODEL_DIR
"""
import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys

binary, model = sys.argv[1:]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]


def call(path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    data = body if isinstance(body, str) else json.dumps(body)
    c.request("GET" if body is None else "POST", path, None if body is None else data)
    r = c.getresponse()
    return r.status, r.read().decode()


def complete(body):
    status, text = call("/v1/completions", body)
    assert status == 200, text
    return json.loads(text)


def stream(path, body):
    status, text = call(path, {**body, "stream": True})
    assert status == 200, text
    events = [e.removeprefix("data: ") for e in text.strip().split("\n\n")]
    assert events[-1] == "[DONE]", events[-1]
    return [json.loads(e)["choices"][0] for e in events[:-1]]


server = subprocess.Popen(
    [binary, "--model", model, "--port", str(port), "--max-sequences", "4", "--max-length", "96", "--num-blocks", "12", "--tensor-core-rows", "0"],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
try:
    if not any("listening" in line for line in server.stdout):
        error = server.stderr.read()
        print(error)
        skip = "no CUDA GPU" in error and os.environ.get("PAGEDLLM_REQUIRE_GPU") != "1"
        sys.exit(77 if skip else 1)
    assert call("/health")[0] == 200
    assert json.loads(call("/v1/models")[1])["data"][0]["id"] == "tied"

    ask = {"prompt": "the cat sat", "max_tokens": 12, "temperature": 0}
    alone = complete(ask)
    assert alone["usage"]["prompt_tokens"] == 9, alone  # "the" is one token
    assert alone["choices"][0]["finish_reason"] in ("stop", "length")
    ids = complete({**ask, "prompt": [1, 2, 3]})
    assert ids["usage"]["prompt_tokens"] == 3

    # Streaming returns the same text, in pieces.
    pieces = stream("/v1/completions", ask)
    assert "".join(p["text"] for p in pieces) == alone["choices"][0]["text"]
    assert pieces[-1]["finish_reason"] == alone["choices"][0]["finish_reason"]

    chat = {"messages": [{"role": "system", "content": "hi"}, {"role": "user", "content": "yo"}], "max_tokens": 5, "temperature": 0}
    status, text = call("/v1/chat/completions", chat)
    assert status == 200, text
    content = json.loads(text)["choices"][0]["message"]["content"]
    assert "".join(p["delta"]["content"] for p in stream("/v1/chat/completions", chat)) == content

    # Many clients at once get what they would get alone.
    prompts = ["the cat", "a dog sat on the mat", "yyy", "the the the", "hello", "count to ten", "x", "the end"]
    bodies = [{"prompt": p, "max_tokens": 10, "temperature": 0.8, "seed": i} for i, p in enumerate(prompts)]
    expected = [complete(b)["choices"] for b in bodies]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert [r["choices"] for r in pool.map(complete, bodies)] == expected

    # A client that hangs up must not break the server or keep its blocks.
    for _ in range(4):
        with socket.create_connection(("127.0.0.1", port)) as c:
            body = json.dumps({"prompt": "the", "max_tokens": 80, "temperature": 0, "stream": True})
            c.sendall(f"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n{body}".encode())
            c.recv(100)
    assert complete(ask)["choices"] == alone["choices"]

    for bad in ["{", "[]", {}, {"prompt": ""}, {**ask, "max_tokens": 0}, {**ask, "max_tokens": 1000}, {**ask, "top_p": 0.5},
                {**ask, "stop": "x"}, {**ask, "temperature": -1}, {**ask, "prompt": [128]}, {**ask, "prompt": [-1]}]:
        status, text = call("/v1/completions", bad)
        assert status == 400 and json.loads(text)["error"]["message"], (bad, status, text)
    assert server.poll() is None, "server died"
    print("server: all checks passed")
finally:
    server.kill()
