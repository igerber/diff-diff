"""One macOS sandbox around a whole reviewer program, and the only way out of it.

macOS refuses a sandbox inside a sandbox, so the vendors' own ones are off and this one holds
the program and everything it starts. Its network is one local port, where ``Proxy`` lets
through the hosts of that vendor's models and login and nothing else.
"""

import contextlib
import fcntl
import os
import re
import secrets
import select
import shutil
import signal
import socket
import stat
import subprocess
import threading
import time

# Outside the home folder, so that the whole home folder can stay closed.
ROOT = "/Users/Shared/ddr"
SANDBOX = "/usr/bin/sandbox-exec"
COMMAND_LINE_TOOLS = "/Library/Developer/CommandLineTools"

# What programs need to start. `/usr/local` is closed again below.
SYSTEM_READS = (
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library/Developer",
    "/private/etc",
    "/private/var/db",
    "/private/var/select",
    "/dev",
)
CLOSED_AGAIN = ("/usr/local",)
# Background services a program may ask. Others could act for it outside the sandbox: fetch a
# page, open an app, read the clipboard or the keychain.
SERVICES = (
    "com.apple.SystemConfiguration.DNSConfiguration",
    "com.apple.SystemConfiguration.configd",
    "com.apple.logd",
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.system.opendirectoryd.membership",
    "com.apple.trustd",
    "com.apple.trustd.agent",
)
MAX_FILE = 64 * 1024 * 1024


class Refused(RuntimeError):
    """The harness will not go on, for a reason that the message gives."""


class NotStarted(Refused):
    """Nothing was sent, so this costs nothing."""


def folder(*names):
    """A private folder below ``ROOT``; ``/Users/Shared`` is open to every account."""
    path = ROOT
    os.makedirs(path, mode=0o700, exist_ok=True)
    for name in names:
        path = os.path.join(path, name)
        os.makedirs(path, mode=0o700, exist_ok=True)
    for place in (ROOT, path):
        found = os.lstat(place)
        if not stat.S_ISDIR(found.st_mode) or found.st_uid != os.getuid() or found.st_mode & 0o077:
            raise Refused(f"{place} must be a folder that only you can open")
    return path


@contextlib.contextmanager
def lock(name="harness"):
    """One command at a time."""
    with open(os.path.join(folder(), f"{name}.lock"), "w", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("another command of this harness is running") from None
        yield


# --------------------------------------------------------------------------- #
# The folder of one review
# --------------------------------------------------------------------------- #


def remove(path):
    """Delete a folder that a reviewer could write in; links in it are not followed."""

    def unlock(name):
        with contextlib.suppress(OSError):
            if hasattr(os, "lchflags"):
                os.lchflags(name, 0)  # macOS: a file can be locked against deletion
            if os.path.isdir(name) and not os.path.islink(name):
                os.chmod(name, 0o700)

    for _ in range(10):  # a program that is just ending can still write a file
        unlock(path)
        for here, below, files in os.walk(path):  # opens each folder before it goes in
            for name in (*below, *files):
                unlock(os.path.join(here, name))
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.lexists(path):
            return
        time.sleep(0.2)
    if os.path.lexists(path):
        raise Refused(f"{path} could not be deleted; it can hold a copy of a login")


def remove_leftovers():
    """Folders that a crash left behind. Call it only while holding ``lock``."""
    live = folder("live")
    for name in os.listdir(live):
        remove(os.path.join(live, name))


@contextlib.contextmanager
def review_folder():
    """``repo``, ``home``, ``tmp`` and ``out`` of one review, deleted however it ends."""
    base = os.path.join(folder("live"), secrets.token_hex(4))
    os.mkdir(base, 0o700)
    try:
        for name in ("repo", "home", "tmp", "out"):
            os.mkdir(os.path.join(base, name), 0o700)
        yield base
    finally:
        remove(base)


# --------------------------------------------------------------------------- #
# The sandbox
# --------------------------------------------------------------------------- #


def quoted(path):
    if '"' in path or "\\" in path or "\n" in path:
        raise Refused(f"unusual path: {path!r}")
    return f'"{path}"'


def parents(path):
    """Every folder above ``path``."""
    found = []
    while path != "/":
        path = os.path.dirname(path)
        found.append(path)
    return found


# The settings and the hook that keep agy off the web, which a review must not change.
LOCKED = ("home/.gemini/config", "home/.gemini/antigravity-cli/settings.json")
PROJECTS = "home/.gemini/config/projects"  # agy does not start without writing here


def profile(base, tools, port, allow=()):
    """The Seatbelt rules of one review. A later rule wins over an earlier one.

    ``allow`` is for agy. ``settings``: it may write its own, which only the sign-in needs. It does
    not work without the other two. ``listen``: it may wait for local
    connections, but still connect only to the proxy's port. ``terminal``: it may open terminals of
    its own, for its shell commands. macOS marks those, so the other ones stay closed.
    """
    base, tools = os.path.realpath(base), os.path.realpath(tools)

    def all_of(kind, paths):
        return " ".join(f"({kind} {quoted(p)})" for p in paths)

    above = sorted({p for path in (base, tools, *SYSTEM_READS) for p in parents(path)})
    links = ("/etc", "/tmp", "/var")  # links to /private/...
    writable = [os.path.join(base, name) for name in ("home", "tmp", "out")]
    locked = [os.path.join(base, name) for name in LOCKED]
    # Nor may a folder above them be moved away, with another one put in its place.
    around = sorted({p for name in locked for p in parents(name) if p.startswith(base + "/")})
    services = " ".join(f"(global-name {quoted(s)})" for s in SERVICES)
    local = [
        '(allow network-bind (local ip "localhost:*"))',
        '(allow network-inbound (local ip "localhost:*"))',
    ]
    terminal = [
        "(allow pseudo-tty)",
        '(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))',
        '(allow file-read* file-write* file-ioctl (require-all (regex #"^/dev/ttys[0-9]+$")'
        ' (extension "com.apple.sandbox.pty")))',
    ]
    return "\n".join(
        [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            f'(allow network-outbound (remote ip "localhost:{port}"))',
            *(local if "listen" in allow else ()),
            "(deny file-read*)",
            f"(allow file-read* {all_of('subpath', SYSTEM_READS)})",
            f"(deny file-read* {all_of('subpath', CLOSED_AGAIN)})",
            # Other terminals of this account, where a login may be typed.
            '(deny file-read* (regex #"^/dev/ttys"))',
            f"(allow file-read* {all_of('subpath', (base, tools))})",
            # Programs look up the folders above their own; the names in them stay hidden.
            f"(allow file-read-metadata {all_of('literal', (*above, *links))})",
            # Every program reads the root folder itself when it starts.
            '(allow file-read-data (literal "/"))',
            "(deny file-write*)",
            f"(allow file-write* {all_of('subpath', writable)})",
            *(
                ()
                if "settings" in allow
                else (
                    f"(deny file-write* {all_of('subpath', locked)})",
                    f"(allow file-write* {all_of('subpath', [os.path.join(base, PROJECTS)])})",
                    f"(deny file-write-unlink {all_of('literal', around)})",
                )
            ),
            '(allow file-write-data (literal "/dev/null") (literal "/dev/zero") (literal "/dev/tty")'
            ' (literal "/dev/dtracehelper"))',
            "(deny mach-lookup)",
            f"(allow mach-lookup {services})",
            "(deny mach-register)",
            "(deny appleevent-send)",
            "(deny lsopen)",
            "(deny job-creation)",
            # Other programs of this account carry keys in their environment.
            "(deny process-info*)",
            "(allow process-info* (target same-sandbox))",
            "(deny signal)",
            "(allow signal (target same-sandbox))",
            *(terminal if "terminal" in allow else ()),
        ]
    )


def contained(argv, base, tools, port, allow=()):
    return [SANDBOX, "-p", profile(base, tools, port, allow), *argv]


def environment(base, tools, port, extra=None):
    """Only what a review needs; nothing is inherited, so no key or login comes along."""
    proxy = f"http://127.0.0.1:{port}"
    env = {
        "HOME": os.path.join(base, "home"),
        "TMPDIR": os.path.join(base, "tmp"),
        "CLAUDE_CODE_TMPDIR": os.path.join(base, "tmp"),  # it does not use TMPDIR
        "TMPPREFIX": os.path.join(base, "tmp", "zsh"),  # where zsh keeps here-documents
        "MPLCONFIGDIR": os.path.join(base, "tmp", "mpl"),
        "XDG_CONFIG_HOME": os.path.join(base, "home", ".config"),
        "XDG_CACHE_HOME": os.path.join(base, "tmp", "cache"),
        "PATH": os.pathsep.join(
            [os.path.join(tools, "bin"), os.path.join(tools, "env", "bin")]
            + [os.path.join(COMMAND_LINE_TOOLS, "usr", "bin")]
            + ["/usr/bin", "/bin", "/usr/sbin", "/sbin"]
        ),
        # Apple's git and python3 otherwise start from Xcode, which is closed.
        "DEVELOPER_DIR": COMMAND_LINE_TOOLS,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "DIFF_DIFF_BACKEND": "python",
        "USER": "reviewer",
        "LOGNAME": "reviewer",
        "SHELL": "/bin/zsh",
        "LANG": "en_US.UTF-8",
        "NO_PROXY": "",
        "no_proxy": "",
    }
    for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY"):
        env[name] = env[name.lower()] = proxy
    env.update(extra or {})
    return env


# --------------------------------------------------------------------------- #
# The proxy
# --------------------------------------------------------------------------- #


# Hosts that the checks or the programs themselves ask for, and that stay closed.
EXPECTED = frozenset(
    ("github.com", "api.github.com", "play.googleapis.com", "aicode.googleapis.com",
     "lh3.googleusercontent.com", "ab.chatgpt.com", "api.openai.com", "statsig.anthropic.com",
     "pypi.org", "files.pythonhosted.org")
)  # fmt: skip


class Proxy:
    """Lets connections through to ``hosts`` on port 443, and logs every host asked for."""

    def __init__(self, hosts):
        self.hosts = frozenset(h.lower() for h in hosts)
        self.log = []
        self._lock = threading.Lock()
        self._open = set()
        self._closed = False

    def __enter__(self):
        self._server = socket.create_server(("127.0.0.1", 0), backlog=64)
        self.port = self._server.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._closed = True
        self._server.close()
        with self._lock:
            still = list(self._open)
        for one in still:
            with contextlib.suppress(OSError):
                one.shutdown(socket.SHUT_RDWR)

    def record(self):
        """The log for the evidence. A review chooses what it asks for, so a name could hold its
        login: only names that we know are kept."""
        known = self.hosts | EXPECTED
        with self._lock:
            return [{**e, "method": e["method"] if e["method"] == "CONNECT" else "other",
                     "host": e["host"] if e["host"] in known else "another host",
                     "port": e["port"] if e["port"] in (80, 443) else 0}
                    for e in self.log]  # fmt: skip

    def asked(self, host):
        """How connections to ``host`` were answered, in order."""
        with self._lock:
            return [entry["allowed"] for entry in self.log if entry["host"] == host.lower()]

    def _accept(self):
        while not self._closed:
            try:
                client, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client):
        upstream = None
        with self._lock:
            self._open.add(client)
        try:
            client.settimeout(30)
            head = b""
            while b"\r\n\r\n" not in head and len(head) < 65536:
                part = client.recv(4096)
                if not part:
                    return
                head += part
            head, _, rest = head.partition(b"\r\n\r\n")
            method, host, port = self._target(head)
            allowed = method == "CONNECT" and host in self.hosts and port == 443
            entry = {"time": round(time.time(), 1), "method": method, "host": host, "port": port}
            with self._lock:
                self.log.append({**entry, "allowed": allowed})
            if not allowed:
                body = b"This host is closed in this environment.\n"
                client.sendall(
                    b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\n\r\n"
                    + body
                )
                return
            upstream = socket.create_connection((host, port), timeout=30)
            with self._lock:
                self._open.add(upstream)
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            self._pass_on(client, upstream)
        except OSError:
            pass
        finally:
            for one in (client, upstream):
                if one is not None:
                    with self._lock:
                        self._open.discard(one)
                    one.close()

    @staticmethod
    def _target(head):
        """``(method, host, port)`` of a request line; plain HTTP is never allowed."""
        words = head.split(b"\r\n", 1)[0].decode("latin-1").split()
        if len(words) < 2:
            return "?", "?", 0
        place = re.sub(r"^\w+://", "", words[1]).split("/", 1)[0]
        host, _, port = place.rpartition(":")
        if not host or not port.isdigit():
            host, port = place, "443" if words[0] == "CONNECT" else "80"
        return words[0].upper(), host.strip("[]").lower().rstrip("."), int(port)

    @staticmethod
    def _pass_on(one, other):
        one.settimeout(None)
        other.settimeout(None)
        ways = {one: other, other: one}
        while ways:
            ready, _, _ = select.select(list(ways), [], [], 3600)
            if not ready:
                return
            for source in ready:
                data = source.recv(65536)
                if data:
                    ways[source].sendall(data)
                    continue
                with contextlib.suppress(OSError):
                    ways[source].shutdown(socket.SHUT_WR)
                del ways[source]


# --------------------------------------------------------------------------- #
# Running a program and keeping what it printed
# --------------------------------------------------------------------------- #


# What logins of the three vendors look like: Google's two tokens, a signed token, Anthropic's.
# So a value that was renewed during a review is found even if nobody knows it.
LOGIN = re.compile(
    r"ya29\.[\w.-]{20,}|\b1//[\w-]{30,}|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}|sk-ant-[\w-]{20,}"
)


class Mask:
    """Replaces login values before anything is written; ``hits`` counts them.

    ``names`` are replaced too, but not counted: they identify the account and open nothing.
    """

    def __init__(self, values, names=()):
        self.values = sorted({v for v in values if v and len(v) >= 16}, key=len, reverse=True)
        self.names = [n for n in names if n]
        self.hits = 0

    def __call__(self, text):
        for value in self.values:
            self.hits += text.count(value)
            text = text.replace(value, "<login>")
        text, more = LOGIN.subn("<login>", text)
        self.hits += more
        for name in self.names:
            text = text.replace(name, "<account>")
        return text


def stop(process):
    """End the program and what it started."""
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=wait)


STARTING = threading.Lock()  # so that a review does not start while its arm is being stopped


def run(argv, base, tools, proxy, text="", env=None, timeout=3600, watch=None, stopped=None,
        allow=(), held=None):  # fmt: skip
    """Run ``argv`` in the sandbox. Its output stays in memory: it can hold a login that was renewed
    during the review, which no mask knows yet.

    ``watch(line)`` sees each output line as it arrives and returns a reason to stop, or None.
    ``stopped()`` is asked every half second. Returns ``(exit code, reason to stop or None, stdout, stderr)``.
    """
    with STARTING:
        if (stopped and stopped()) or (held and held()):
            raise NotStarted("stopped before the program was started")
        process = subprocess.Popen(
            contained(argv, base, tools, proxy.port, allow),
            cwd=os.path.join(base, "repo"),
            env=environment(base, tools, proxy.port, env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            encoding="utf-8",
            errors="replace",
        )
    reasons, stdout, stderr = [], bytearray(), bytearray()

    def feed():
        with contextlib.suppress(OSError, ValueError):
            if not (stopped and stopped()):
                process.stdin.write(text)
            process.stdin.close()

    def keep(pipe, kept, look):
        while line := pipe.readline(MAX_FILE):
            data = line.encode("utf-8")
            if len(kept) + len(data) > MAX_FILE:
                reasons.append("too much output")
                return
            kept += data
            try:
                reason = look(line) if look else None
            except Exception as exc:  # a line that nobody watched could hold a web call
                reason = f"the output could not be watched: {type(exc).__name__}"
            if reason and not reasons:
                reasons.append(reason)

    jobs = [
        threading.Thread(target=feed, daemon=True),
        threading.Thread(target=keep, args=(process.stdout, stdout, watch), daemon=True),
        threading.Thread(target=keep, args=(process.stderr, stderr, None), daemon=True),
    ]
    try:
        for job in jobs:
            job.start()
        deadline = time.monotonic() + timeout
        while process.poll() is None and not reasons:
            if time.monotonic() > deadline:
                reasons.append("timeout")
            elif stopped and stopped():
                reasons.append("stopped")
            else:
                time.sleep(0.1)
    finally:
        stop(process)
        for job in jobs:
            job.join(timeout=10)
    return (
        process.returncode,
        reasons[0] if reasons else None,
        stdout.decode("utf-8"),
        stderr.decode("utf-8"),
    )


def collect(base, name):
    """A file that a reviewer could have written, read without following it anywhere else.

    ``name`` is relative to the review's folder. None when it is missing; ``Refused`` for a link,
    a pipe, a file with a second name, or a huge one.
    """
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise Refused(f"unusual name: {name!r}")
    here = os.open(base, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            try:
                below = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=here)
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise Refused(f"{name} is not in a plain folder: {exc.strerror}") from None
            os.close(here)
            here = below
        try:
            # Without O_NONBLOCK a named pipe would wait for a writer forever.
            file = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=here)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise Refused(f"{name} is not a plain file: {exc.strerror}") from None
        with os.fdopen(file, "rb") as fh:
            found = os.fstat(fh.fileno())
            if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1 or found.st_size > MAX_FILE:
                raise Refused(f"{name} is not a plain file of a normal size")
            return fh.read(MAX_FILE).decode("utf-8", "replace")
    finally:
        os.close(here)


def names(base, below, suffix):
    """Files with this ending below a folder of the review, for ``collect``."""
    found = []
    for folder, _, files in os.walk(os.path.join(base, below)):  # does not follow links
        found += [
            os.path.relpath(os.path.join(folder, f), base) for f in files if f.endswith(suffix)
        ]
    return sorted(found)
