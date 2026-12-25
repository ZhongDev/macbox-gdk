#!/bin/sh
# mesh-probe.sh waits while a title runs. Needs no Wine: cargo, pgrep and sleep
# are stand-ins, pgrep's for a process list with gdk-run.exe as Wine shows it.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-mesh-probe.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/tools/macos" "$tmp/bin"
# Homebrew's cargo must not come before the stand-in.
sed '/^export PATH=/d' tools/macos/mesh-probe.sh > "$tmp/tools/macos/mesh-probe.sh"
cat > "$tmp/bin/cargo" <<'SH'
#!/bin/sh
echo '  Executable unittests src/lib.rs (probe.exe)'
SH
cat > "$tmp/bin/pgrep" <<'SH'
#!/bin/sh
printf '%s\n' 'Z:\title\target\release\gdk-run.exe run --execute' | grep -qE "$2"
SH
# The wait itself: stop there.
printf '#!/bin/sh\nexit 7\n' > "$tmp/bin/sleep"
printf '#!/bin/sh\n' > "$tmp/bin/wine"
chmod +x "$tmp/bin/"*
: > "$tmp/probe.exe"
code=0
PATH="$tmp/bin:$PATH" WINE="$tmp/bin/wine" sh "$tmp/tools/macos/mesh-probe.sh" > "$tmp/out" 2>&1 || code=$?
grep -q 'waiting for it to end' "$tmp/out" && [ "$code" = 7 ] || {
    cat "$tmp/out"
    echo "FAIL: the probe did not wait for the title (status $code)" >&2
    exit 1
}
echo "mesh-probe.sh waits for a title: ok"
