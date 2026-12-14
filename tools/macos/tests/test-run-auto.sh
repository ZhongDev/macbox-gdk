#!/bin/sh
# Synthetic check of tools/macos/test-run.sh --auto, with no Wine and no
# title: a stand-in runner writes the log lines the script reads (input,
# `frame presented` draw counts, frame summaries) and answers the keys file
# the way the runtime does (`Enter` held while the file names it). One
# stand-in leaves its start screen at the first tap, the other never does.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-test-run-auto.XXXXXX")
trap 'touch "$tmp/closed"; rm -rf "$tmp"' EXIT
export FAKE_DIR="$tmp"

# Wine: only taskkill is used, and it closes the stand-in.
cat > "$tmp/wine" <<'SH'
#!/bin/sh
case "$*" in *taskkill*) touch "$FAKE_DIR/closed" ;; esac
SH
# The runner: about 160 frames a second; 11 draws a frame on the start
# screen (`wraps` still), 4 while loading for 2 s, then 5000 in the world
# (`wraps` moving in both). FAKE_MODE=ignores stays on the start screen.
cat > "$tmp/runner" <<'SH'
#!/bin/sh
keys=$(printf '%s' "$MACBOX_KEYS_FILE" | sed 's/^Z://' | tr '\\' '/')
echo "INFO gdk_hle::modules::gameinput: GameInputCreate"
frame=0 draws=0 next=1 tick=0 state=start wraps=100 skipped=0 loading=0 held=0 taps=0
while [ ! -f "$FAKE_DIR/closed" ] && [ "$tick" -lt 300 ]; do
    if [ -f "$keys" ] && grep -q '^Enter$' "$keys"; then
        if [ "$held" = 0 ]; then
            taps=$((taps + 1))
            echo "fake: Enter held ($taps)"
            [ "${FAKE_MODE:-}" = ignores ] || [ "$state" != start ] || state=load
        fi
        held=1
    else
        held=0
    fi
    case $state in
        start) per=11 ;;
        load) per=4 wraps=$((wraps + 7)) loading=$((loading + 1)); [ "$loading" -lt 10 ] || state=world ;;
        world) per=5000 wraps=$((wraps + 3)) skipped=2 ;;
    esac
    i=0
    while [ "$i" -lt 32 ]; do
        frame=$((frame + 1)) draws=$((draws + per)) i=$((i + 1))
        if [ "$frame" = "$next" ]; then
            echo "INFO gdk_gpu::queue: frame presented (since the last line: draws and dispatches, and those run on the host) frame=$frame draws=$draws drawn=0 dispatches=0 dispatched=0"
            draws=0 next=$((next * 2))
        fi
    done
    tick=$((tick + 1))
    [ $((tick % 3)) != 0 ] || echo "INFO gdk_gpu::metal: metal frame summary frame=$frame fps=160.00 frame_ms=6.2 p50_ms=6.0 p95_ms=7.0 p99_ms=8.0 max_ms=9.0 over_100ms=0 gpu_ms=3.0 upload_ms=0.1 present_ms=0.20 wraps=$wraps skipped=$skipped gpu_errors=0"
    sleep 0.2
done
SH
chmod +x "$tmp/wine" "$tmp/runner"
: > "$tmp/title.exe"
export WINE="$tmp/wine" TEST_RUN_RUNNER="$tmp/runner"

fail() { echo "FAIL: $*" >&2; exit 1; }
row() { tail -1 "$tmp/out/results.tsv"; }
col() { row | cut -f"$1"; }

# A dry run names the keys file and starts nothing.
tools/macos/test-run.sh --auto --dry-run --out "$tmp/out" "$tmp/title.exe" > "$tmp/dry.txt"
grep -qF 'MACBOX_KEYS_FILE=Z:\' "$tmp/dry.txt" && grep -qF 'out\<stamp>.keys' "$tmp/dry.txt" || fail "dry run: no keys file"
[ ! -f "$tmp/out/results.tsv" ] || fail "dry run wrote results"

# Leaves its start screen at the first tap: one tap, then measured.
tools/macos/test-run.sh --auto --label responds --press 1 --tap-every 2 --load 1 --measure 2 --world-by 30 \
    --out "$tmp/out" "$tmp/title.exe"
[ "$(col 4)" = ok ] || fail "responds: status $(col 4), not ok"
case "$(col 12)" in "auto: taps=1, frame "*) ;; *) fail "responds: press column '$(col 12)'" ;; esac
[ "$(grep -c 'fake: Enter held' "$(col 14)")" = 1 ] || fail "responds: the runner did not see exactly one tap"
[ "$(col 19)" -gt 0 ] 2> /dev/null || fail "responds: no skipped draws counted ('$(col 19)')"
ls "$tmp/out"/*.keys > /dev/null 2>&1 && fail "responds: a keys file was left behind"
rm -f "$tmp/closed"
sleep 1

# Never leaves it: taps stop at --taps and the run is `no-world`.
FAKE_MODE=ignores tools/macos/test-run.sh --auto --label ignores --press 1 --taps 2 --tap-every 1 --world-by 8 \
    --out "$tmp/out" "$tmp/title.exe"
[ "$(col 4)" = no-world ] || fail "ignores: status $(col 4), not no-world"
case "$(col 12)" in "auto: taps=2, no world"*) ;; *) fail "ignores: press column '$(col 12)'" ;; esac
[ "$(grep -c 'fake: Enter held' "$(col 14)")" = 2 ] || fail "ignores: the runner did not see two taps"
ls "$tmp/out"/*.keys > /dev/null 2>&1 && fail "ignores: a keys file was left behind"
echo "test-run --auto: ok"
