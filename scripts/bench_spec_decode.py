import json, sys, time, urllib.request

port = int(sys.argv[1])
prompts = [
    "Explain in three sentences how a hash table works.",
    "List the planets of the solar system in order from the Sun.",
    "Write a Python function that returns the factorial of n.",
]
tot_tok = tot_s = 0.0
for p in prompts:
    body = json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 160, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    dt = time.time() - t0
    n = d["usage"]["completion_tokens"]
    tm = d.get("timings", {})
    tot_tok += n; tot_s += dt
    print(f"{n:4d} tok {dt:6.2f}s  gen {tm.get('predicted_per_second', 0):5.2f} tok/s  draft_acc {tm.get('draft_n_accepted','-')}/{tm.get('draft_n','-')}  | {d['choices'][0]['message']['content'][:60]!r}")
print(f"TOTAL {tot_tok:.0f} tok in {tot_s:.2f}s = {tot_tok/tot_s:.2f} tok/s end-to-end")
