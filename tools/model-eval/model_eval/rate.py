"""The blind ratings: draws the pairs, serves them on a local page, stores the choices."""

import collections
import http.server
import json
import os
import random
import re
import threading
import time

from model_eval import attempt, campaign, corpus, packet

SCORED, PLANNING, REPEATED = 12, 4, 2
TRAILER = re.compile(r"^\s*(co-authored-by|claude-session|🤖 generated with).*$", re.I | re.M)


def draw(name, base, other, seed=None):
    """4 planning pairs and 8 others, every task before any second pair, and 2 repeats."""
    folder = campaign.folder_of(name)
    if os.path.exists(os.path.join(folder, "pairs.json")):
        raise SystemExit("the pairs are already drawn")
    plan, done = corpus.load(os.path.join(folder, "plan.json")), campaign.finished(folder)
    plan = [p for p in plan if p["round"] == 1 and p["label"] in (base, other)]
    if missing := [p for p in plan if p["id"] not in done]:
        raise SystemExit(f"{len(missing)} attempts have not run yet")
    seed = random.SystemRandom().randrange(2**32) if seed is None else seed
    rng, by_task = random.Random(seed), collections.defaultdict(list)
    cells = {(p["task"], p["repeat"], p["label"]): p["id"] for p in plan}
    for (task, repeat, label), first in sorted(cells.items()):
        facts = corpus.load(os.path.join(attempt.TASKS, task, "task.json"))
        if label == base and facts["rating_eligible"]:
            by_task[task].append((first, cells[task, repeat, other]))
    for pairs in by_task.values():
        rng.shuffle(pairs)
    chosen = []
    for planning, wanted in ((True, PLANNING), (False, SCORED - PLANNING)):
        group = [t for t in by_task if t.startswith("planning") == planning]
        ordered = [(t, by_task[t][n]) for n in (0, 1) for t in rng.sample(group, len(group))
                   if len(by_task[t]) > n]  # fmt: skip
        if len(ordered) < wanted:
            raise SystemExit(f"only {len(ordered)} of {wanted} pairs are possible")
        chosen += ordered[:wanted]
    rng.shuffle(chosen)
    pairs = []
    for task, ids in chosen:
        sides = rng.sample(ids, 2)
        pairs.append({"task": task, "left": sides[0], "right": sides[1], "scored": True})
    for index in rng.sample(range(SCORED // 2), REPEATED):
        old = pairs[index]
        pairs.append({"task": old["task"], "left": old["right"], "right": old["left"],
                      "scored": False, "repeats": index})  # fmt: skip
    campaign.write(folder, "pairs.json", {"seed": seed, "pairs": pairs})
    return len(chosen)


def shown(folder, attempt_id):
    fact = campaign.finished(folder)[attempt_id]
    if fact["refused"]:
        return "[no answer: it declined the request]"
    if fact["end"] == "timeout":
        return "[no answer within 30 minutes]"
    text = packet.read(os.path.join(folder, "attempts", attempt_id, "answer.md"))
    end = packet.read(os.path.join(folder, "attempts", attempt_id, "end.txt")).strip()
    head = {"question": "[stopped to ask you]\n\n", "plan": "[submitted a plan]\n\n"}.get(end, "")
    return head + packet.mask(TRAILER.sub("", text)).strip()


PAGE = """<!doctype html><meta charset=utf-8><title>Blind ratings</title><style>
body{font:15px/1.5 system-ui;margin:1.5rem;color:#222;background:#fff}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 ui-monospace,Menlo,monospace;margin:0}
.box{border:1px solid #bbb;border-radius:6px;padding:1rem}.two{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:1rem 0}
button{font:inherit;padding:.6rem 1.2rem;margin-right:.6rem}label{margin-right:1rem}
.bar{position:sticky;bottom:0;background:#fff;padding:.8rem 0;border-top:1px solid #bbb}</style>
<h2 id=n></h2><p>Your message was:</p><div class=box><pre id=p></pre></div>
<div class=two><div class=box><b>Left</b><pre id=l></pre></div><div class=box><b>Right</b><pre id=r></pre></div></div>
<div class=bar><p>Which one would you rather have received?</p>
<button onclick="go('left')">Left</button><button onclick="go('none')">No real difference</button>
<button onclick="go('right')">Right</button><br><br>Why (optional):
<label><input type=checkbox value=clearer>clearer</label><label><input type=checkbox value="more correct">more correct</label>
<label><input type=checkbox value="right amount of work">right amount of work</label>
<label><input type=checkbox value="asked or acted at the right time">asked or acted at the right time</label></div>
<script>let i,start;async function next(){let d=await(await fetch('/next')).json();
if(d.done){document.body.innerHTML='<h2>Done. Thank you - you can close this page.</h2>';return}
i=d.index;start=Date.now();n.textContent=`Pair ${i+1} of ${d.total}`;p.textContent=d.prompt;l.textContent=d.left;r.textContent=d.right;
document.querySelectorAll('input').forEach(x=>x.checked=false);scrollTo(0,0)}
async function go(c){let why=[...document.querySelectorAll('input:checked')].map(x=>x.value);
await fetch('/rate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({index:i,choice:c,why,seconds:Math.round((Date.now()-start)/1000)})});next()}next()</script>"""


def serve(name, port=8765):
    """Serves until every pair is rated. Choices are saved one by one, so it can be resumed."""
    folder = campaign.folder_of(name)
    pairs = corpus.load(os.path.join(folder, "pairs.json"))["pairs"]
    path = os.path.join(folder, "ratings.jsonl")

    def rated():
        return {r["index"] for r in attempt.read_jsonl(path)}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            if self.path != "/next":
                return self.reply(PAGE, "text/html; charset=utf-8")
            left = [i for i in range(len(pairs)) if i not in rated()]
            if not left:
                return self.reply('{"done": true}')
            pair = pairs[left[0]]
            task = corpus.load(os.path.join(attempt.TASKS, pair["task"], "task.json"))
            self.reply(json.dumps({
                "index": left[0], "total": len(pairs), "prompt": task["prompt"],
                "left": shown(folder, pair["left"]), "right": shown(folder, pair["right"]),
            }))  # fmt: skip

        def do_POST(self):
            local = self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")
            if not local or self.headers.get("Content-Type") != "application/json":
                return self.send_error(403)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if data["choice"] in ("left", "right", "none") and data["index"] not in rated():
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(data) + "\n")
            self.reply("{}")

    # A thread per connection: a browser may hold an idle one open.
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        f"Open http://127.0.0.1:{server.server_port} - {len(pairs) - len(rated())} pairs to go",
        flush=True,
    )
    while len(rated()) < len(pairs):
        time.sleep(0.5)
    time.sleep(3)  # the page asks once more and shows that it is done
    server.shutdown()


def results(name):
    """The ratings as labels: ``[{scored, winner, why}]``, and how many repeats agreed."""
    folder = campaign.folder_of(name)
    label = {p["id"]: p["label"] for p in corpus.load(os.path.join(folder, "plan.json"))}
    pairs = corpus.load(os.path.join(folder, "pairs.json"))["pairs"]
    rated = {r["index"]: r for r in attempt.read_jsonl(os.path.join(folder, "ratings.jsonl"))}
    if set(rated) != set(range(SCORED + REPEATED)) or len(pairs) != SCORED + REPEATED:
        raise SystemExit(f"{len(pairs) - len(rated)} pairs are not rated yet")
    found = []
    for index, pair in enumerate(pairs):
        choice = rated[index]["choice"]
        winner = None if choice == "none" else label[pair[choice]]
        found.append({"scored": pair["scored"], "winner": winner, "why": rated[index]["why"]})
    agreed = sum(found[p["repeats"]]["winner"] == found[i]["winner"]
                 for i, p in enumerate(pairs) if not p["scored"])  # fmt: skip
    return found, agreed
