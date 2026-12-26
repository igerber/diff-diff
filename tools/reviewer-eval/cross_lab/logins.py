"""Each review's own copy of a login. The real ones are read and never changed."""

import base64
import datetime
import json
import os
import re
import stat
import subprocess
import time

from adapters import codex_reviewer

from cross_lab import contain, identity, toolbox

CLAUDE_TOKEN = os.path.expanduser("~/.claude-eval-token")
AGY_ENV = {"AGY_CLI_DISABLE_AUTO_UPDATE": "1"}
CLAUDE_VAR = "CLAUDE_CODE_OAUTH_TOKEN"
CODEX_FILE = "home/.codex/auth.json"
NOT_GIVEN = "not-given-to-reviews"
# agy keeps its login in the keychain, or in a file where that is closed, as in our sandbox.
AGY_LASTS = 55 * 60  # seconds that a new login has to last at least
AGY_MARK = "home/.gemini/antigravity-unified-session"  # without this empty file it does not look
AGY_LOGIN = os.path.expanduser("~/.agy-eval-login")


def _codex_text():
    path = codex_reviewer._newest_auth_candidate(codex_reviewer._real_codex_home())
    if not path:
        raise contain.Refused("no Codex login; run `codex login`")
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _strings(value):
    if isinstance(value, dict):
        for one in value.values():
            yield from _strings(one)
    elif isinstance(value, str):
        yield value


def codex_values(text):
    """The secret values of an ``auth.json``."""
    try:
        data = json.loads(text)
    except ValueError:
        return []
    tokens = {k: v for k, v in (data.get("tokens") or {}).items() if k != "account_id"}
    return [v for v in (data.get("OPENAI_API_KEY"), *_strings(tokens)) if v]


def names(mode):
    """What identifies the account and opens nothing: Codex writes the id into its session file."""
    if mode == "agy":
        texts = _agy_login().values()
        return sorted({m for t in texts for m in re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", t)})
    if mode != "codex":
        return []
    found = (json.loads(_codex_text()).get("tokens") or {}).get("account_id")
    return [found] if found else []


def _codex_seconds_left(text):
    """How long the access token is valid; 0 when that cannot be read."""
    try:
        part = json.loads(text)["tokens"]["access_token"].split(".")[1]
        return (
            json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))["exp"] - time.time()
        )
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def _without_renewal(text):
    """An ``auth.json`` that cannot be renewed: a renewal would end the real login, and a review
    must not be able to change the login that later reviews use. ``check_time`` makes sure that
    it lasts."""
    data = json.loads(text)
    if data.get("tokens"):
        data["tokens"]["refresh_token"] = NOT_GIVEN
        now = datetime.datetime.now(datetime.timezone.utc)  # Codex renews what looks old
        data["last_refresh"] = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return json.dumps(data)


def _claude_token():
    try:
        found = os.stat(CLAUDE_TOKEN)
    except FileNotFoundError:
        raise contain.Refused(
            f"no Claude token; run `claude setup-token` and save it in {CLAUDE_TOKEN}"
        ) from None
    if stat.S_IMODE(found.st_mode) & 0o077:
        raise contain.Refused(f"{CLAUDE_TOKEN} must have mode 600")
    with open(CLAUDE_TOKEN, encoding="utf-8") as fh:
        token = fh.read().strip()
    if not re.fullmatch(r"sk-ant-[\w-]{20,}", token):
        raise contain.Refused(f"{CLAUDE_TOKEN} does not hold a Claude token")
    return token


def _agy_login():
    """``{file name: text}`` as saved by ``sign_in_agy``."""
    try:
        found = os.stat(AGY_LOGIN)
    except FileNotFoundError:
        raise contain.Refused("no login for agy; run `run_cross_lab.py login-agy`") from None
    if stat.S_IMODE(found.st_mode) & 0o077:
        raise contain.Refused(f"{AGY_LOGIN} must have mode 600")
    with open(AGY_LOGIN, encoding="utf-8") as fh:
        return json.load(fh)


def _agy_values(text):
    """Every long word of the file, whatever its format: Google's tokens have no spaces."""
    found = re.findall(r"[\w./+=-]{24,}", text)
    return [v for v in found if "googleapis.com" not in v]  # what the login may be used for


def _change_agy(text, name, value):
    data = json.loads(text)
    if not (data.get("token") or {}).get(name):
        raise contain.Refused(f"the login for agy has no {name}; run `run_cross_lab.py login-agy`")
    data["token"][name] = value
    return json.dumps(data)


def _agy_for_an_hour():
    """``({file name: text}, secret values)``: a login that a review cannot renew.

    ``agy`` renews it here, in a folder of its own, where no reviewer runs. Google's token then
    lasts for a few seconds less than an hour. A review that needs longer fails.
    """
    program, saved = toolbox.program("agy"), _agy_login()
    given, values = {}, []
    with contain.review_folder() as base, contain.Proxy(identity.hosts("agy")) as proxy:
        for name, text in saved.items():
            old = _change_agy(text, "expiry", "2020-01-01T00:00:00Z")
            _write_new(os.path.join(base, "home", name), old)
        _write_new(os.path.join(base, AGY_MARK), "")
        done = subprocess.run(
            contain.contained([program, "models"], base, toolbox.tools(), proxy.port,
                              identity.allowed("agy")),
            env=contain.environment(base, toolbox.tools(), proxy.port, AGY_ENV),
            cwd=os.path.join(base, "repo"), stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
        )  # fmt: skip
        for name, text in saved.items():
            new = contain.collect(base, f"home/{name}") or ""
            if done.returncode or not _is_json(new) or _token(new) in (None, _token(text)):
                raise contain.Refused("the login for agy could not be renewed; run `login-agy`")
            if _agy_seconds_left(new) < AGY_LASTS:
                raise contain.Refused("the new login for agy ends too soon")
            values += [*_agy_values(text), *_agy_values(new)]
            given[name] = _change_agy(new, "refresh_token", NOT_GIVEN)
    return given, sorted(set(values))


def _agy_seconds_left(text):
    """0 when that cannot be read."""
    try:
        return datetime.datetime.fromisoformat(json.loads(text)["token"]["expiry"]).timestamp() - time.time()  # fmt: skip
    except (KeyError, TypeError, ValueError):
        return 0


def _token(text):
    return (json.loads(text).get("token") or {}).get("access_token")


def _write_new(path, text):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
        fh.write(text)


def sign_in_agy():
    """The maintainer signs in once, in a sandbox like a review's, so the keychain stays closed."""
    program, hosts = toolbox.program("agy"), identity.hosts("agy")
    toolbox.checked("agy")
    with contain.review_folder() as base, contain.Proxy(hosts) as proxy:
        done = subprocess.run(
            contain.contained([program, "login", "--no-browser"], base, toolbox.tools(),
                              proxy.port, (*identity.allowed("agy"), "settings")),
            env=contain.environment(base, toolbox.tools(), proxy.port, AGY_ENV),
            cwd=os.path.join(base, "repo"),
        )  # fmt: skip
        found = {
            os.path.relpath(name, "home"): contain.collect(base, name)
            for name in contain.names(base, "home/.gemini", "")
            if "oauth-token" in os.path.basename(name)
        }
        refused = sorted({e["host"] for e in proxy.log if not e["allowed"]})
    if done.returncode or not found:
        raise contain.Refused(f"no login was saved; hosts that were refused: {refused}")
    if os.path.lexists(AGY_LOGIN):
        os.unlink(AGY_LOGIN)
    _write_new(AGY_LOGIN, json.dumps(found))
    return sorted(found), refused


def missing(mode):
    """Why this program has no usable login, or None."""
    try:
        {"codex": _codex_text, "claude": _claude_token, "agy": _agy_login}[mode]()
    except contain.Refused as exc:
        return str(exc)
    return None


def check_time(mode, seconds):
    """Parallel reviews must not each refresh the same login, so it has to outlast the run."""
    if mode == "codex" and _codex_seconds_left(_codex_text()) < seconds:
        raise contain.Refused("the Codex login ends too soon; use Codex once, which renews it")


def place(mode, base):
    """Copy the login into the review. Returns ``(extra environment, secret values)``."""
    if mode == "codex":
        text = _codex_text()
        path = os.path.join(base, CODEX_FILE)
        _write_new(path, _without_renewal(text))
        return {"CODEX_HOME": os.path.dirname(path)}, codex_values(text)
    if mode == "agy":
        given, values = _agy_for_an_hour()
        for name, text in given.items():
            _write_new(os.path.join(base, "home", name), text)
        _write_new(os.path.join(base, AGY_MARK), "")
        return AGY_ENV, values
    token = _claude_token()
    return {CLAUDE_VAR: token}, [token]


def _is_json(text):
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def _again(base, name, read, count):
    """The values in a login file after the review: a whole file, with as many as before. Otherwise
    a renewed one could be in the output and nobody would know it."""
    text = contain.collect(base, name) or ""
    found = read(text) if _is_json(text) else []
    if len(found) < max(count, 1):
        raise contain.Refused(
            f"no whole login in {name} after the review, so its output is not saved"
        )
    return found


def after(mode, base, values):
    """Values that were renewed during the review; nothing of them is kept."""
    if mode == "agy":

        def read(text):
            return _agy_values(text) if _token(text) else []

        return [v for name in _agy_login() for v in _again(base, f"home/{name}", read, 1)
                if v not in values]  # fmt: skip
    if mode != "codex":
        return []
    found = _again(base, CODEX_FILE, codex_values, len(values))
    return [v for v in found if v not in (*values, NOT_GIVEN)]
