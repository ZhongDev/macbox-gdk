#!/bin/sh
# Synthetic check of tools/macos/test-run.sh --auto, with no Wine and no
# title: a stand-in runner writes the log lines the script reads (input,
# `frame presented` draw counts, frame summaries, MACBOX_METAL_STATS
# breakdowns with `amd_traps`) and answers the keys file
# the way the runtime does (`Enter` held while the file names it). One
# stand-in leaves its start screen at the first tap, the other never does.
# Also checks that the script holds the Mac awake (caffeinate) until it
# ends, whether it ends normally, by TERM or by KILL, and not with
# --allow-sleep.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-test-run-auto.XXXXXX")
script=""
trap '[ -z "$script" ] || kill "$script" 2> /dev/null || true; touch "$tmp/closed"; rm -rf "$tmp"' EXIT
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
while [ -d "$FAKE_DIR" ] && [ ! -f "$FAKE_DIR/closed" ] && [ "$tick" -lt 300 ]; do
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
    # MACBOX_METAL_STATS's breakdown: 2.5 emulated traps a frame in the world.
    [ $((tick % 3)) != 0 ] || [ "$state" != world ] || echo "INFO gdk_gpu::metal: metal cpu breakdown frame=$frame watch=; guard lock waits 0.0 ms, 0 others; amd_traps=2.5 a frame (clzero_loop 2.0, retrapped 0.5) sync=x"
    sleep 0.2
done
SH
chmod +x "$tmp/wine" "$tmp/runner"
: > "$tmp/title.exe"
export WINE="$tmp/wine" TEST_RUN_RUNNER="$tmp/runner"

fail() { echo "FAIL: $*" >&2; exit 1; }
row() { tail -1 "$tmp/out/results.tsv"; }
col() { row | cut -f"$1"; }
# The script's caffeinate hold (script pid).
held() { pgrep -f "^caffeinate -d -i -w $1\$" > /dev/null 2>&1; }
# Starts the script in the background (options...), as $script.
start() {
    tools/macos/test-run.sh "$@" > "$tmp/run.txt" 2>&1 &
    script=$!
}
# Waits up to 10 s for the script's hold; false if the script ended first.
seen_held() {
    i=0
    while [ "$i" -lt 20 ]; do
        held "$script" && return 0
        kill -0 "$script" 2> /dev/null || return 1
        sleep 0.5
        i=$((i + 1))
    done
    return 1
}
# Waits up to 5 s for the hold to end.
released() {
    i=0
    while held "$1" && [ "$i" -lt 10 ]; do sleep 0.5; i=$((i + 1)); done
    ! held "$1"
}

# A dry run names the keys file and starts nothing.
tools/macos/test-run.sh --auto --dry-run --out "$tmp/out" "$tmp/title.exe" > "$tmp/dry.txt"
grep -qF 'MACBOX_KEYS_FILE=Z:\' "$tmp/dry.txt" && grep -qF 'out\<stamp>.keys' "$tmp/dry.txt" || fail "dry run: no keys file"
[ ! -f "$tmp/out/results.tsv" ] || fail "dry run wrote results"

# Leaves its start screen at the first tap: one tap, then measured. The
# Mac is held awake while the script runs, and not after.
start --auto --label responds --press 1 --tap-every 2 --load 1 --measure 2 --world-by 30 --out "$tmp/out" "$tmp/title.exe"
seen_held || { cat "$tmp/run.txt"; fail "responds: no caffeinate hold while running"; }
wait "$script" || { cat "$tmp/run.txt"; fail "responds: the script failed"; }
released "$script" || fail "responds: the caffeinate hold outlived the script"
[ "$(col 4)" = ok ] || fail "responds: status $(col 4), not ok"
case "$(col 12)" in "auto: taps=1, frame "*) ;; *) fail "responds: press column '$(col 12)'" ;; esac
[ "$(grep -c 'fake: Enter held' "$(col 14)")" = 1 ] || fail "responds: the runner did not see exactly one tap"
[ "$(col 19)" -gt 0 ] 2> /dev/null || fail "responds: no skipped draws counted ('$(col 19)')"
[ "$(col 20)" = 2.5 ] || fail "responds: amd_traps column '$(col 20)', not 2.5"
ls "$tmp/out"/*.keys > /dev/null 2>&1 && fail "responds: a keys file was left behind"
rm -f "$tmp/closed"
sleep 1

# Never leaves it: taps stop at --taps and the run is `no-world`. With
# --allow-sleep, nothing holds the Mac awake.
FAKE_MODE=ignores start --auto --label ignores --press 1 --taps 2 --tap-every 1 --world-by 8 --allow-sleep \
    --out "$tmp/out" "$tmp/title.exe"
! seen_held || fail "ignores: a caffeinate hold despite --allow-sleep"
wait "$script" || { cat "$tmp/run.txt"; fail "ignores: the script failed"; }
[ "$(col 4)" = no-world ] || fail "ignores: status $(col 4), not no-world"
case "$(col 12)" in "auto: taps=2, no world"*) ;; *) fail "ignores: press column '$(col 12)'" ;; esac
[ "$(col 20)" = - ] || fail "ignores: amd_traps column '$(col 20)', not -"
[ "$(grep -c 'fake: Enter held' "$(col 14)")" = 2 ] || fail "ignores: the runner did not see two taps"
ls "$tmp/out"/*.keys > /dev/null 2>&1 && fail "ignores: a keys file was left behind"
rm -f "$tmp/closed"
sleep 1

# Stopped with TERM mid-run: the title is closed, the keys file removed and
# the hold released.
FAKE_MODE=ignores start --auto --label term --press 1 --world-by 60 --out "$tmp/out" "$tmp/title.exe"
seen_held || { cat "$tmp/run.txt"; fail "term: no caffeinate hold while running"; }
sleep 3
kill -TERM "$script"
code=0
wait "$script" || code=$?
[ "$code" = 130 ] || fail "term: exit status $code, not 130"
[ -f "$tmp/closed" ] || fail "term: the title was not closed"
released "$script" || fail "term: the caffeinate hold outlived the script"
ls "$tmp/out"/*.keys > /dev/null 2>&1 && fail "term: a keys file was left behind"
rm -f "$tmp/closed"
sleep 1

# Killed outright: no trap runs, and caffeinate still ends with it.
FAKE_MODE=ignores start --auto --label kill --press 1 --world-by 60 --out "$tmp/out" "$tmp/title.exe"
seen_held || { cat "$tmp/run.txt"; fail "kill: no caffeinate hold while running"; }
kill -KILL "$script"
wait "$script" 2> /dev/null || true
released "$script" || fail "kill: the caffeinate hold outlived the script"
touch "$tmp/closed"
echo "test-run --auto and keep-awake: ok"
