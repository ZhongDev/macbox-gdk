#!/bin/sh
# test-metal.sh refuses a bridge older than the script that builds it, and only
# such a one. Needs no Wine: with none, it stops at the next check.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-bridge-age.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/tools/macos" "$tmp/target/metal/x86_64-windows" "$tmp/target/metal/x86_64-unix"
cp tools/macos/test-metal.sh "$tmp/tools/macos/"
: > "$tmp/target/metal/x86_64-windows/macbox_metal.dll"
# $1: the bridge's time, $2: its script's, $3: what test-metal.sh says.
check() {
    touch -t "$1" "$tmp/target/metal/x86_64-unix/macbox_metal.so"
    touch -t "$2" "$tmp/tools/macos/metal-bridge.sh"
    ! WINE="$tmp/none" sh "$tmp/tools/macos/test-metal.sh" > "$tmp/out" 2>&1 || {
        echo "FAIL: test-metal.sh went on without Wine" >&2
        exit 1
    }
    grep -q "$3" "$tmp/out" || { cat "$tmp/out"; echo "FAIL: expected '$3'" >&2; exit 1; }
}
check 202601010000 202601020000 'build the bridge again'
check 202601020000 202601010000 'Set WINE to a Wine executable'
echo "test-metal.sh and the bridge's age: ok"
