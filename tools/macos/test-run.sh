#!/bin/sh
# Unattended test run, for comparing performance between builds or switches.
# Starts a title with tools/macos/run.sh, presses the pad's A button once the
# title has asked for input (`MACBOX_KEYS` Enter, which the keyboard's
# stand-in pad maps to A), lets it load, averages the Metal frame summaries
# (and their frame-time tails) over a measuring window, then closes the title the way its window's close
# button does (WM_CLOSE, so it ends normally and caches are saved) and appends
# a row to a results table.
#
# Usage:
#   tools/macos/test-run.sh [options] /path/to/title.exe [run options...]
#   tools/macos/test-run.sh --summary [--out DIR]
#
# Options:
#   --label NAME       name of this configuration in the results (default: the
#                      MACBOX_* switches set by the caller, or `default`)
#   --press SECONDS    press A this long after the title first asks for input
#                      (default 20; with --auto, the earliest tap, default 5)
#   --keys SPEC        a whole `MACBOX_KEYS` script instead of --press
#   --auto             tap A until the title leaves its start screen, instead
#                      of one press at a fixed time: a tap only while the
#                      title's screen holds still (two frame summaries in a
#                      row with the same `wraps`) and the frames since the
#                      last `frame presented` line averaged fewer than
#                      --world-draws draws; tapping ends for good once a
#                      span reaches it, and --load counts from there. Taps go
#                      through the keys file (`MACBOX_KEYS_FILE`, Enter held
#                      0.4 s): a runtime that does not read that file never
#                      sees them, and its runs end `no-world`
#   --world-draws N    draws per frame that mean the title is past its start
#                      screen and loads (default 500)
#   --taps N           most taps per run (default 5)
#   --tap-every SECONDS  least time between taps (default 10)
#   --world-by SECONDS give up on a run whose draws have not reached
#                      --world-draws this long after input (default 300)
#   --load SECONDS     time from the press to the start of measuring (default
#                      75; with --auto, from the end of the start screen,
#                      default 30)
#   --measure SECONDS  length of the measuring window (default 60)
#   --runs N           repeat the run N times (default 1)
#   --uncapped         lift the title's frame-rate cap (`MACBOX_FRAME_HZ=1000`),
#                      so the frame rate shows headroom; capped runs that reach
#                      the cap compare better by GPU time
#   --keep-pads        leave host controllers visible to the title; by default
#                      they are hidden (`MACBOX_HOST_PADS=0`) so the scripted
#                      press reaches the stand-in pad, which only shows when no
#                      host pad does
#   --allow-sleep      let the display and the Mac sleep when idle; by default
#                      `caffeinate -d -i` holds them awake from start to end,
#                      between runs too (no host input reaches macOS in a
#                      scripted run, so nothing else resets its idle timer)
#   --out DIR          where logs and results.tsv go (default target/test-runs)
#   --dry-run          print what a run would set and start, then stop before
#                      starting it
#   --summary          print each label's mean over its successful runs, exit
#
# Every MACBOX_* switch set by the caller passes through, so an A/B test is:
#   MACBOX_SOME_SWITCH=0 tools/macos/test-run.sh --label off --runs 3 title.exe
#   tools/macos/test-run.sh --label baseline --runs 3 title.exe
#   tools/macos/test-run.sh --summary
#
# A run's status is `ok`, `crashed` (the title ended before the measuring
# window did), `stalled` (no frame began for `MACBOX_STALL_S` seconds at
# some point, crashed after it or not: `stacks.txt` beside `crashes.log`
# has every thread's stack), `no-input` (it never asked for input), `no-press` (macbox's count of wrapped title memory, `wraps` in
# the frame summaries, did not move after the press: the title probably did
# not take it, so the window measured the start screen), `no-world` (with
# --auto: the draws never reached --world-draws by --world-by) or `no-data`.
# Each row also counts the draws skipped in the measuring window while their
# pipelines were made (`skipped`): a run with many measured a cold cache.
# With MACBOX_METAL_STATS=1 it also has `amd_traps`, the instructions the
# loader emulated where they trapped (AMD-only ones such as clzero, and
# rdpid) a frame in the window, from the `metal cpu breakdown` lines, whose
# `amd_traps=` gives them by kind; `-` without the switch.
set -eu
cd "$(dirname "$0")/../.."
ROOT="$PWD"

label="" press="" keys="" load="" measure=60 runs=1 keep_pads=0 summary=0 uncapped=0 dry_run=0 awake=1
auto=0 world_draws=500 max_taps=5 tap_every=10 world_by=300
out="$ROOT/target/test-runs"
whole() { # option value: a whole number, or stop
    case "$2" in '' | *[!0-9]*) echo "$1 takes a whole number, not '$2'" >&2; exit 2 ;; esac
}
while [ $# -gt 0 ]; do
    case "$1" in
        --label) label="$2"; shift 2 ;;
        --press) press="$2"; shift 2 ;;
        --keys) keys="$2"; shift 2 ;;
        --auto) auto=1; shift ;;
        --world-draws) whole "$1" "${2-}"; world_draws="$2"; shift 2 ;;
        --taps) whole "$1" "${2-}"; max_taps="$2"; shift 2 ;;
        --tap-every) whole "$1" "${2-}"; tap_every="$2"; shift 2 ;;
        --world-by) whole "$1" "${2-}"; world_by="$2"; shift 2 ;;
        --load) load="$2"; shift 2 ;;
        --measure) measure="$2"; shift 2 ;;
        --runs) runs="$2"; shift 2 ;;
        --keep-pads) keep_pads=1; shift ;;
        --uncapped) uncapped=1; shift ;;
        --allow-sleep) awake=0; shift ;;
        --out) out="$2"; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --summary) summary=1; shift ;;
        -h|--help) sed -n '2,/^set -eu/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        --) shift; break ;;
        -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
        *) break ;;
    esac
done
if [ "$auto" = 1 ]; then
    [ -z "$keys" ] || { echo "--auto taps on its own; leave out --keys" >&2; exit 2; }
    press=${press:-5} load=${load:-30}
    whole --press "$press"
else
    press=${press:-20} load=${load:-75}
fi
mkdir -p "$out"
results="$out/results.tsv"

if [ "$summary" = 1 ]; then
    [ -f "$results" ] || { echo "no results yet in $results" >&2; exit 1; }
    awk -F'\t' 'NR > 1 {
        n[$2]++
        if ($4 != "ok") { bad[$2]++; next }
        k[$2]++; fps[$2] += $5; fps2[$2] += $5 * $5; fms[$2] += $7; gms[$2] += $8; ums[$2] += $9
        if (!($2 in low) || $6 < low[$2]) low[$2] = $6
        # Frame-time tails (columns 15-18), absent from rows of older builds.
        if ($15 != "" && $15 != "-") {
            t[$2]++; p95[$2] += $15; p99[$2] += $16; stalls[$2] += $18
            if ($17 > mx[$2]) mx[$2] = $17
        }
        # Emulated traps a frame (column 20), with MACBOX_METAL_STATS=1 only.
        if ($20 != "" && $20 != "-") { a[$2]++; amd[$2] += $20 }
    }
    END {
        printf "%-28s %4s %4s %8s %7s %9s %9s %9s %8s %7s %7s %8s %7s %9s\n", "label", "ok", "bad", "fps", "+/-", "frame ms", "gpu ms", "upload ms", "min fps", "p95 ms", "p99 ms", "max ms", "stalls", "amd traps"
        for (l in n) {
            if (!k[l]) { printf "%-28s %4d %4d\n", l, 0, bad[l]; continue }
            m = fps[l] / k[l]; v = fps2[l] / k[l] - m * m; sd = v > 0 ? sqrt(v) : 0
            printf "%-28s %4d %4d %8.2f %7.2f %9.1f %9.1f %9.1f %8.2f", l, k[l], bad[l], m, sd, fms[l] / k[l], gms[l] / k[l], ums[l] / k[l], low[l]
            if (t[l]) printf " %7.1f %7.1f %8.1f %7.1f", p95[l] / t[l], p99[l] / t[l], mx[l], stalls[l] / t[l]
            else printf " %7s %7s %8s %7s", "-", "-", "-", "-"
            if (a[l]) printf " %9.1f\n", amd[l] / a[l]
            else printf " %9s\n", "-"
        }
    }' "$results"
    exit 0
fi

[ $# -ge 1 ] || { echo "usage: $0 [options] /path/to/title.exe [run options...] (see --help)" >&2; exit 2; }
exe="$1"
shift
[ -f "$exe" ] || { echo "no title executable at $exe" >&2; exit 1; }

if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run ./setup.sh first" >&2; exit 1; }
WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/macbox-gdk/wineprefix}"
export WINEPREFIX

if pgrep -f 'gdk-run\.exe' > /dev/null 2>&1; then
    echo "a title is already running under gdk-run.exe; close it first" >&2
    exit 1
fi

[ "$uncapped" = 0 ] || export MACBOX_FRAME_HZ="${MACBOX_FRAME_HZ:-1000}"
# The caller's switches, for the results (paths left out).
switches=$(env | grep '^MACBOX_' | grep -vE '^MACBOX_(KEYS|HOST_PADS)=|_(DIR|PATH|FILE|CONFIG|TABLES|CACHE|DLL|LIB)=' | sort | tr '\n' ' ' | sed 's/ $//')
[ -n "$label" ] || label="${switches:-default}"
commit=$(git rev-parse --short HEAD 2> /dev/null || echo unknown)
[ -z "$(git status --porcelain --untracked-files=no 2> /dev/null)" ] || commit="$commit+dirty"

if [ "$auto" = 1 ]; then
    # Taps go through the keys file, one per run (`MACBOX_KEYS_FILE`): while
    # it names `Enter`, the runtime holds Enter, the stand-in pad's A.
    first_press=$press
else
    [ -n "$keys" ] || keys="$press:Enter:0.4"
    export MACBOX_KEYS="${MACBOX_KEYS:-$keys}"
    # The first press, in whole seconds after the title asks for input.
    first_press=${MACBOX_KEYS%%:*}
    first_press=${first_press%%.*}
    case "$first_press" in '' | *[!0-9]*) echo "cannot read a press time from MACBOX_KEYS=$MACBOX_KEYS" >&2; exit 2 ;; esac
fi
[ "$keep_pads" = 1 ] || export MACBOX_HOST_PADS=0

# For tools/macos/tests/test-run-auto.sh only: a command run in place of
# tools/macos/run.sh, with the same arguments, that writes a synthetic log.
runner=${TEST_RUN_RUNNER:-}
winpath() { case "$1" in /*) printf 'Z:%s' "$1" | tr '/' '\\' ;; *) printf '%s' "$1" ;; esac; }

if [ "$dry_run" = 1 ]; then
    printf 'label: %s\ncommit: %s\nresults: %s\n' "$label" "$commit" "$results"
    if [ "$auto" = 1 ]; then
        echo "input: auto, taps from ${press} s after input, at most $max_taps, ${tap_every} s apart, until $world_draws draws/frame (by ${world_by} s)"
        printf 'keys file: MACBOX_KEYS_FILE=%s\n' "$(winpath "$out/<stamp>.keys")"
    else
        printf 'input: MACBOX_KEYS=%s\n' "$MACBOX_KEYS"
    fi
    echo "timing: load ${load} s, measure ${measure} s, runs $runs"
    env | grep -E '^MACBOX_(HOST_PADS|FRAME_HZ)=' | sort | sed 's/^/set: /'
    if [ "$awake" = 1 ]; then echo "awake: caffeinate -d -i -w $$, until this script ends"; else echo "awake: no (--allow-sleep)"; fi
    printf 'would start: %s %s%s\n' "${runner:-sh tools/macos/run.sh run --execute}" "$exe" "${*:+ $*}"
    exit 0
fi
[ -f "$results" ] || printf 'date\tlabel\tcommit\tstatus\tfps\tfps_min\tframe_ms\tgpu_ms\tupload_ms\tgpu_errors\tsamples\tpress\tswitches\tlog\tp95_ms\tp99_ms\tmax_ms\tover_100ms\tskipped\tamd_traps\n' > "$results"

ESC=$(printf '\033')
lines() { wc -l < "$1" | tr -d ' '; }
summaries() { # log first last: the frame summaries between two line numbers, colours stripped
    sed -n "$2,$3p" "$1" | sed "s/${ESC}\[[0-9;]*m//g" | grep 'metal frame summary' || true
}
wraps() { sed -n 's/.* wraps=\([0-9]*\).*/\1/p'; }
# The mean `amd_traps=` a frame of the MACBOX_METAL_STATS breakdowns between
# two line numbers (log first last), or `-` when there are none.
amd_traps() {
    sed -n "$2,$3p" "$1" | sed "s/${ESC}\[[0-9;]*m//g" | grep 'metal cpu breakdown' |
        sed -n 's/.* amd_traps=\([0-9.]*\).*/\1/p' |
        awk '{ n++; s += $1 } END { if (n) printf "%.1f\n", s / n; else print "-" }'
}
# --auto: whether the title's screen holds still, from the frame summaries
# after line `since` (log since): the last two show the same `wraps`.
steady() {
    summaries "$1" "$2" '$' | wraps | tail -2 | awk 'NR == 1 { a = $1 } NR == 2 && $1 == a { same = 1 } END { exit !same }'
}
# --auto: the first `frame presented` line from line `from` on whose span
# (the frames since the line before, at half its frame number) averaged
# `least` draws or more over 8 frames or more (log from least).
past_start() {
    awk -v from="$2" -v least="$3" -v esc="$ESC" '
        function v(k,   s) { s = $0; if (!sub(".* " k "=", "", s)) return ""; sub(/ .*/, "", s); return s }
        NR >= from && /frame presented/ {
            gsub(esc "\\[[0-9;]*m", "")
            f = v("frame") + 0; n = f - int(f / 2)
            if (n >= 8 && v("draws") / n >= least) { printf "frame %d, %.0f draws/frame\n", f, v("draws") / n; exit }
        }' "$1"
}
keys_file=""
tap() { # holds Enter in the keys file for 0.4 s; written whole, then removed
    printf 'Enter\n' > "$keys_file.new" && mv -f "$keys_file.new" "$keys_file"
    sleep 0.4
    rm -f "$keys_file"
}
pid=""
close_title() {
    [ -z "$keys_file" ] || rm -f "$keys_file" "$keys_file.new"
    [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null || return 0
    # Without /F, taskkill posts WM_CLOSE to the process's windows.
    WINEDEBUG=-all WINEMSYNC=1 "$WINE" taskkill /im gdk-run.exe > /dev/null 2>&1 || true
    waited=0
    while kill -0 "$pid" 2> /dev/null && [ "$waited" -lt 90 ]; do sleep 1; waited=$((waited + 1)); done
    if kill -0 "$pid" 2> /dev/null; then
        echo "the title did not close within 90 s; stopping its Wine prefix" >&2
        "$(dirname "$WINE")/wineserver" -k > /dev/null 2>&1 || true
    fi
    wait "$pid" 2> /dev/null || true
}
# The display and the Mac stay awake until this script ends, however it
# ends: the EXIT trap stops caffeinate, and `-w` ends it with this process
# even if the script is killed outright.
awake_pid=""
stop_awake() {
    [ -z "$awake_pid" ] || kill "$awake_pid" 2> /dev/null || true
    awake_pid=""
}
trap 'stop_awake' EXIT
trap 'close_title; exit 130' INT TERM
if [ "$awake" = 1 ]; then
    if command -v caffeinate > /dev/null 2>&1; then
        caffeinate -d -i -w $$ &
        awake_pid=$!
    else
        echo "no caffeinate: the display may sleep during the runs" >&2
    fi
fi

run=1
while [ "$run" -le "$runs" ]; do
    stamp=$(date +%Y%m%d-%H%M%S)
    log="$out/$stamp.log"
    echo "run $run/$runs ($label): log $log"
    if [ "$auto" = 1 ]; then
        keys_file="$out/$stamp.keys"
        rm -f "$keys_file"
        export MACBOX_KEYS_FILE="$(winpath "$keys_file")"
    fi
    if [ -n "$runner" ]; then
        "$runner" "$exe" "$@" > "$log" 2>&1 &
    else
        sh tools/macos/run.sh run --execute "$exe" "$@" > "$log" 2>&1 &
    fi
    pid=$!

    # The press counts from the title's first request for input.
    waited=0
    until grep -q 'GameInputCreate' "$log" 2> /dev/null; do
        if ! kill -0 "$pid" 2> /dev/null || [ "$waited" -ge 900 ]; then break; fi
        sleep 1
        waited=$((waited + 1))
    done
    input_line=$(grep -n 'GameInputCreate' "$log" 2> /dev/null | head -1 | cut -d: -f1)
    status=ok press_line="" from_line="" to_line="" taps=0 world=""
    if [ -z "$input_line" ]; then
        if kill -0 "$pid" 2> /dev/null; then status=no-input; else status=crashed; fi
    elif [ "$auto" = 1 ]; then
        start=$(date +%s)
        next_tap=$((start + first_press))
        give_up=$((start + world_by))
        since=$input_line from_at="" to_at=""
        while :; do
            now=$(date +%s)
            if ! kill -0 "$pid" 2> /dev/null; then status=crashed; break; fi
            if [ -z "$world" ]; then
                world=$(past_start "$log" "$input_line" "$world_draws")
                if [ -n "$world" ]; then
                    world="$world, $((now - start)) s after input"
                    echo "  past the start screen at $world, after $taps taps"
                    from_at=$((now + load))
                    to_at=$((from_at + measure))
                elif [ "$now" -ge "$give_up" ]; then
                    status=no-world
                    break
                elif [ "$taps" -lt "$max_taps" ] && [ "$now" -ge "$next_tap" ] && steady "$log" "$since"; then
                    [ -n "$press_line" ] || press_line=$(lines "$log")
                    tap
                    taps=$((taps + 1))
                    # The next tap waits for two summaries after this one.
                    since=$(lines "$log")
                    next_tap=$((now + tap_every))
                fi
            fi
            if [ -n "$world" ]; then
                [ -n "$from_line" ] || [ "$now" -lt "$from_at" ] || from_line=$(lines "$log")
                if [ "$now" -ge "$to_at" ]; then to_line=$(lines "$log"); break; fi
            fi
            sleep 1
        done
    else
        start=$(date +%s)
        press_at=$((start + first_press))
        from_at=$((press_at + load))
        to_at=$((from_at + measure))
        while :; do
            now=$(date +%s)
            if ! kill -0 "$pid" 2> /dev/null; then status=crashed; break; fi
            [ -n "$press_line" ] || [ "$now" -lt "$press_at" ] || press_line=$(lines "$log")
            [ -n "$from_line" ] || [ "$now" -lt "$from_at" ] || from_line=$(lines "$log")
            if [ "$now" -ge "$to_at" ]; then to_line=$(lines "$log"); break; fi
            sleep 2
        done
    fi
    close_title
    pid=""
    grep -q 'unhandled exception' "$log" 2> /dev/null && status=crashed
    grep -q 'no frame begun' "$log" 2> /dev/null && status=stalled

    # Did the press take? `wraps` holds still on the start screen and moves
    # once the title loads. Summaries come every 5 s.
    pressed=unknown
    if [ -n "$press_line" ]; then
        after=$(summaries "$log" "$press_line" "${from_line:-$(lines "$log")}" | wraps)
        before=$(summaries "$log" "$input_line" "$press_line" | wraps | tail -1)
        [ -n "$before" ] || before=$(printf '%s\n' "$after" | head -1)
        moved=$(printf '%s\n' "$after" | awk -v b="$before" 'NF { n++; if ($1 != b) { print n * 5; exit } }')
        if [ -n "$moved" ]; then pressed="~${moved}s"; else pressed=no; fi
    fi
    took=$pressed
    # --auto: the taps, and where the start screen ended.
    [ "$auto" = 0 ] || pressed="auto: taps=$taps, ${world:-no world}${press_line:+, wraps moved: $took}"

    fps="" fps_min="" frame_ms="" gpu_ms="" upload_ms="" gpu_errors="" samples=0
    p95_ms="" p99_ms="" max_ms="" over_100ms="" skipped="" amd=-
    if [ -n "$from_line" ] && [ -n "$to_line" ]; then
        set -- $(summaries "$log" "$from_line" "$to_line" | awk '
            function v(k,   s) { s = $0; if (!sub(".* " k "=", "", s)) return ""; sub(/ .*/, "", s); return s }
            { n++; f = v("fps"); fs += f; if (n == 1 || f < lo) lo = f
              fm += v("frame_ms"); gm += v("gpu_ms"); um += v("upload_ms"); e = v("gpu_errors"); if (e > ge) ge = e
              x = v("p95_ms"); if (x != "") { t++; p95 += x; p99 += v("p99_ms"); st += v("over_100ms"); x = v("max_ms"); if (x + 0 > mx) mx = x }
              x = v("skipped"); if (x != "") { k++; sk += x } }
            END { if (n) printf "%.2f %.2f %.1f %.1f %.1f %d %d", fs / n, lo, fm / n, gm / n, um / n, ge, n; else printf "- - - - - - 0"
                  if (t) printf " %.1f %.1f %.1f %d", p95 / t, p99 / t, mx, st; else printf " - - - -"
                  if (k) printf " %d\n", sk; else print " -" }') "$@"
        fps=$1 fps_min=$2 frame_ms=$3 gpu_ms=$4 upload_ms=$5 gpu_errors=$6 samples=$7
        p95_ms=$8 p99_ms=$9 max_ms=${10} over_100ms=${11} skipped=${12}
        shift 12
        amd=$(amd_traps "$log" "$from_line" "$to_line")
    fi
    if [ "$status" = ok ]; then
        if [ "$samples" = 0 ]; then status=no-data; elif [ "$took" = no ]; then status=no-press; fi
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$stamp" "$label" "$commit" "$status" \
        "$fps" "$fps_min" "$frame_ms" "$gpu_ms" "$upload_ms" "$gpu_errors" "$samples" "$pressed" "$switches" "$log" \
        "$p95_ms" "$p99_ms" "$max_ms" "$over_100ms" "$skipped" "$amd" >> "$results"
    echo "  $status: fps $fps (min $fps_min), frame $frame_ms ms (p95 $p95_ms, p99 $p99_ms, max $max_ms, $over_100ms over 100 ms), gpu $gpu_ms ms, upload $upload_ms ms over $samples summaries, $skipped draws skipped, $amd amd traps a frame; press landed: $pressed"
    run=$((run + 1))
done
