"""Exports redacted source material for the task author (Codex).

Reads the diff-diff session transcripts, the memory files, the repository history and
GitHub pull requests and issues. Writes redacted copies to a staging folder. The export
is deleted again when a final scan still finds a personal identifier or a secret.
"""

import collections
import glob
import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

HOME = os.path.expanduser("~")
USER = os.path.basename(HOME)
PROJECTS = os.path.join(HOME, ".claude", "projects")
MEMORY = os.path.join(PROJECTS, f"-Users-{USER}-diff-diff", "memory")
ARCHIVED = os.path.join(
    HOME, "diff-diff-eval-archive", "review-noise-2026-12", "transcripts", "*.jsonl.gz"
)
NOREPLY = "maintainer@example.invalid"

SECRETS = [
    r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}",
    r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"github_pat_[A-Za-z0-9_]{20,}",
    r"AKIA[0-9A-Z]{16}",
    r"xox[abprs]-[A-Za-z0-9-]{10,}",
    r"pypi-[A-Za-z0-9_-]{30,}",
    r"eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)bearer\s+[A-Za-z0-9._~+/-]{20,}",
]
EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
# Addresses that identify nobody.
SAFE_EMAIL = re.compile(r"(@example\.|\.invalid$|^noreply@|^git@github\.com$|@v?\d)", re.I)


PUBLIC = "https://github.com/igerber/diff-diff.git"


def git_identity():
    """The names and numeric account ids git and GitHub know the user by."""
    out = subprocess.run(
        ["git", "log", "--format=%an%x09%ae"], capture_output=True, text=True, check=True
    ).stdout
    ids = set(re.findall(r"(\d{5,})\+" + re.escape(USER) + "@", out))
    full = subprocess.run(["id", "-F"], capture_output=True, text=True).stdout.strip()
    return full, ids


class Redactor:
    def __init__(self):
        full, ids = git_identity()
        first = full.split()[0] if full else ""
        self.counts = collections.Counter()
        self.rules = [("secret", re.compile(p), "[SECRET]") for p in SECRETS]
        self.rules.append(("home", re.compile(re.escape(HOME)), "/Users/dev"))
        self.rules.append(("home", re.compile(re.escape(HOME.replace("/", "-"))), "-Users-dev"))
        for number in ids:
            self.rules.append(("account", re.compile(number), "0000000"))
        host = socket.gethostname().split(".")[0]
        names = [n for n in (full, first, USER, host) if len(n) > 3]
        self.identifiers = [re.compile(re.escape(n), re.I) for n in names]
        self.rules += [("name", pattern, "maintainer") for pattern in self.identifiers]

    def _email(self, match):
        if SAFE_EMAIL.search(match.group(0)):
            return match.group(0)
        self.counts["email"] += 1
        return "[EMAIL]"

    def __call__(self, text):
        text = re.sub(EMAIL, self._email, text)
        for name, pattern, new in self.rules:
            text, n = pattern.subn(new, text)
            self.counts[name] += n
        return text

    def leftovers(self, text):
        found = [p.pattern for p in self.identifiers if p.search(text)]
        found += [p for p in SECRETS if re.search(p, text)]
        found += ["email" for m in re.finditer(EMAIL, text) if not SAFE_EMAIL.search(m.group(0))][
            :1
        ]
        return found


NOISE = re.compile(
    r"<(system-reminder|task-notification|local-command-caveat)[^>]*>.*?</\1[^>]*>", re.S
)


def clean_user_text(text, limit=6000):
    text = NOISE.sub("", text).strip()
    if len(text) > limit:
        text = text[:limit] + f"\n[... {len(text) - limit} more characters cut]"
    return text


def tool_line(block):
    data = block.get("input") or {}
    if block.get("name") == "AskUserQuestion":
        return "ASK " + json.dumps(data, ensure_ascii=False)
    if block.get("name") == "ExitPlanMode":
        return "PLAN " + str(data.get("plan", ""))[:6000]
    brief = data.get("command") or data.get("file_path") or data.get("description") or ""
    return f"tool {block.get('name')}: " + " ".join(str(brief).split())[:200]


def conversation(lines):
    """Readable turns of one transcript: what was typed, said, asked and run."""
    asked, seen, turn = set(), set(), 0
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("isSidechain") or record.get("isMeta") or record.get("uuid") in seen:
            continue
        seen.add(record.get("uuid"))
        message = record.get("message") or {}
        content = message.get("content")
        stamp = str(record.get("timestamp"))[:16]
        if record.get("type") == "user":
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for block in blocks or []:
                if block.get("type") == "text":
                    text = clean_user_text(block["text"])
                    if text:
                        turn += 1
                        yield f"\n## USER {turn} [{stamp}]\n{text}"
                elif block.get("type") == "tool_result" and block.get("tool_use_id") in asked:
                    yield "ANSWER " + clean_user_text(str(block.get("content")))
        elif record.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if block.get("type") == "text" and block["text"].strip():
                    label = f"{message.get('model')} {record.get('effort')}"
                    yield f"\n### ASSISTANT ({label})\n{block['text']}"
                elif block.get("type") == "tool_use":
                    if block.get("name") in ("AskUserQuestion", "ExitPlanMode"):
                        asked.add(block.get("id"))
                    yield tool_line(block)


def write(path, text, redact):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(redact(text))


def export_transcripts(target, redact, skip):
    live = [
        p
        for p in glob.glob(os.path.join(PROJECTS, f"-Users-{USER}-diff-diff*", "*.jsonl"))
        if skip not in p
    ]
    for path in live:
        project = os.path.basename(os.path.dirname(path)).replace(f"-Users-{USER}-", "")
        name = f"{project}.{os.path.basename(path)[:8]}.md"
        with open(path, encoding="utf-8", errors="replace") as fh:
            write(os.path.join(target, "transcripts", name), "\n".join(conversation(fh)), redact)
    for path in glob.glob(ARCHIVED):
        name = os.path.basename(path).replace(".jsonl.gz", ".md")
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            write(
                os.path.join(target, "transcripts-old", name), "\n".join(conversation(fh)), redact
            )


def export_memory(target, redact):
    for path in glob.glob(os.path.join(MEMORY, "*.md")):
        with open(path, encoding="utf-8") as fh:
            write(os.path.join(target, "memory", os.path.basename(path)), fh.read(), redact)
    with open(os.path.join(HOME, ".claude", "CLAUDE.md"), encoding="utf-8") as fh:
        write(os.path.join(target, "global-CLAUDE.md"), fh.read(), redact)


def gh(*args):
    return json.loads(subprocess.run(["gh", *args], capture_output=True, check=True).stdout)


def export_github(target, redact, since):
    fields = "number,title,body,createdAt,mergedAt,mergeCommit,baseRefName,comments,reviews,files"
    listed = gh("pr", "list", "--state", "merged", "--limit", "300", "--search",
                f"merged:>={since}", "--json", "number,author")  # fmt: skip

    def one(number):
        pull = gh("pr", "view", str(number), "--json", fields)
        pull["inline_comments"] = [
            {k: c.get(k) for k in ("path", "line", "body", "created_at", "commit_id")}
            for c in gh("api", f"repos/{{owner}}/{{repo}}/pulls/{number}/comments?per_page=100")
        ]
        text = json.dumps(pull, indent=1, ensure_ascii=False)
        write(os.path.join(target, "github", f"pr-{number}.json"), text, redact)

    numbers = [item["number"] for item in listed if not item["author"].get("is_bot")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, numbers))
    issues = gh("issue", "list", "--state", "all", "--limit", "300", "--search",
                f"created:>={since}", "--json", "number,title,body,state,labels,comments")  # fmt: skip
    text = json.dumps(issues, indent=1, ensure_ascii=False)
    write(os.path.join(target, "github", "issues.json"), text, redact)


def git_env():
    """No git settings of this computer: they could name another address or another repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return {**env, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def export_history(target, redact):
    """A fresh download of the published main with the people taken out of the commits.

    Rewriting changes every hash, so each commit gets a tag ``o-<first 12 of the real hash>``.
    """
    repo = os.path.join(target, "download")  # never a local ref, which may hold other work
    env = git_env()
    subprocess.run(["git", "clone", "-q", "--bare", "--single-branch", "--no-tags", "--branch",
                    "main", PUBLIC, repo], check=True, env=env, cwd="/")  # fmt: skip
    clone = os.path.join(target, "repo")
    marks = os.path.join(target, "marks")
    subprocess.run(["git", "init", "-q", "-b", "main", clone], check=True, env=env)
    # Data is read by its declared length, so file contents are never touched.
    source = subprocess.Popen(
        ["git", "-C", repo, "fast-export", "--signed-tags=strip", "--signed-commits=strip",
         "--show-original-ids", f"--export-marks={marks}.old", "main"],
        stdout=subprocess.PIPE, env=env,
    )  # fmt: skip
    sink = subprocess.Popen(
        ["git", "-C", clone, "fast-import", "--quiet", "--force", f"--export-marks={marks}.new"],
        stdin=subprocess.PIPE,
        env=env,
    )
    in_commit = False
    for line in iter(source.stdout.readline, b""):
        if line.startswith((b"commit ", b"blob", b"reset ")):
            in_commit = line.startswith(b"commit ")
            if not line.startswith(b"blob"):
                line = line.split(b" ")[0] + b" refs/heads/main\n"
        elif in_commit and line.startswith((b"author ", b"committer ")):
            when = line.rsplit(b" ", 2)[1:]
            role = line.split(b" ")[0]
            line = role + b" maintainer <" + NOREPLY.encode() + b"> " + b" ".join(when)
        elif line.startswith(b"data "):
            body = source.stdout.read(int(line[5:]))
            if in_commit:
                body = redact(body.decode("utf-8", "replace")).encode()
                line = b"data %d\n" % len(body)
            sink.stdin.write(line + body)
            continue
        sink.stdin.write(line)
    sink.stdin.close()
    if source.wait() or sink.wait():
        raise RuntimeError("the history could not be rewritten")
    maps = []
    for suffix in (".old", ".new"):
        with open(marks + suffix) as fh:
            maps.append(dict(row.split() for row in fh))
        os.remove(marks + suffix)
    commits = set(
        subprocess.run(["git", "-C", repo, "rev-list", "main"], capture_output=True, text=True,
                       check=True, env=env)
        .stdout.split()
    )  # fmt: skip
    refs = "".join(
        f"create refs/tags/o-{old[:12]} {maps[1][mark]}\n"
        for mark, old in maps[0].items()
        if old in commits
    )
    subprocess.run(["git", "-C", clone, "update-ref", "--stdin"], input=refs, text=True, check=True,
                   env=env)  # fmt: skip
    subprocess.run(["git", "-C", clone, "checkout", "-q", "main"], check=True, env=env)
    shutil.rmtree(repo)


def scan(target, redact):
    """Leftover identifiers by file, in everything but the public repository's own files."""
    problems = {}
    for root, dirs, names in os.walk(target):
        if root == target and "repo" in dirs:
            dirs.remove("repo")
        for name in names:
            path = os.path.join(root, name)
            with open(path, encoding="utf-8", errors="replace") as fh:
                found = redact.leftovers(fh.read())
            if found:
                problems[os.path.relpath(path, target)] = found
    log = subprocess.run(
        ["git", "-C", os.path.join(target, "repo"), "log", "--all",
         "--format=%an %ae %cn %ce%n%B"], capture_output=True, check=True, env=git_env(),
    )  # fmt: skip
    found = redact.leftovers(log.stdout.decode("utf-8", "replace"))
    if found:
        problems["repo (commit messages)"] = found
    return problems


def export(target, since="2026-11-01", skip="diff-diff-model-eval"):
    """Fills ``target``, which must not exist yet. It appears only when it is whole and clean."""
    target = os.path.abspath(target)
    if os.path.lexists(target):
        raise SystemExit(f"{target} exists already; name a new folder")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part = tempfile.mkdtemp(prefix=".export-", dir=os.path.dirname(target))
    try:
        redact = Redactor()
        with ThreadPoolExecutor() as pool:
            steps = [
                pool.submit(export_history, part, redact),
                pool.submit(export_github, part, redact, since),
                pool.submit(export_memory, part, redact),
                pool.submit(export_transcripts, part, redact, skip),
            ]
        for step in steps:
            step.result()
        if problems := scan(part, redact):
            raise RuntimeError(f"nothing exported, identifiers left in: {problems}")
        os.rename(part, target)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return dict(redact.counts)
