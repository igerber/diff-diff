#!/bin/bash
# Runs as root in a fresh container, see .claude/scripts/fork_sandbox.py. It reads a tar with the code
# from stdin, but only after it has checked that there is no way out, and it unpacks, builds and runs
# that code only as an ordinary user without any capability.
#
#   start.sh SECONDS rust|python COMMAND [ARGUMENT...]
set -euo pipefail

fail() {
    echo "sandbox: $*"
    exit 90
}

[ "$(id -u)" = 0 ] || fail "not started as root"
[ "$(ls /sys/class/net)" = lo ] || fail "there is a network: $(ls /sys/class/net | tr '\n' ' ')"
if grep -E '^[^ ]+ [^ ]+ (virtiofs|9p|nfs4?|cifs|fuse[^ ]*) ' /proc/mounts; then
    fail "a folder of the host is mounted"
fi

mkdir /box
chown 1000:1000 /box
exec setpriv --reuid=1000 --regid=1000 --clear-groups --inh-caps=-all --ambient-caps=-all \
    --bounding-set=-all --no-new-privs \
    env -i HOME=/box LANG=en_US.UTF-8 TZ=Etc/UTC MPLBACKEND=Agg \
    PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo CARGO_NET_OFFLINE=true \
    timeout --kill-after=10 "$1" bash -euo pipefail -c '
fail() { echo "sandbox: $*"; exit 90; }
[ "$(id -u)" = 1000 ] || fail "still root"
[ "$(grep -cE "^Cap(Inh|Prm|Eff|Bnd|Amb):.*[1-9a-f]" /proc/self/status || true)" = 0 ] || fail "capabilities left"
grep -q "^NoNewPrivs:.*1$" /proc/self/status || fail "new privileges are possible"

cd /box
tar -x -f - || fail "the code did not arrive"
exec < /dev/null
cd work
export DIFF_DIFF_BACKEND="$1" PYTHONPATH=/box/work
shift
if [ "$DIFF_DIFF_BACKEND" = rust ]; then
    cp /opt/sandbox/rust/Cargo.lock rust/Cargo.lock
    # The wheel stays here, so the step that bundles the system libraries is left out.
    maturin build --release --offline --auditwheel skip -o /box/dist \
        --features extension-module,openblas > /box/build.log 2>&1 \
        || { tail -n 60 /box/build.log; fail "the Rust build failed"; }
    python -m zipfile -e /box/dist/*.whl /box/wheel
    cp /box/wheel/diff_diff/*.so diff_diff/
fi
echo "sandbox: ready"
exec "$@"
' start "${@:2}"
