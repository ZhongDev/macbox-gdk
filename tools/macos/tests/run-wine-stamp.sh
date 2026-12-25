#!/bin/sh
# run.sh says when the installed Wine is not the one the patches give, and only
# then. Needs no Wine: a made-up one without D3DMetal, where run.sh stops next.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-run-stamp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
mkdir -p "$tmp/tools/macos/patches" "$tmp/target/wine-cx/bin"
cp tools/macos/run.sh tools/macos/build-crossover-wine.sh tools/macos/build-deps.sh "$tmp/tools/macos/"
echo 'a patch' > "$tmp/tools/macos/patches/one.patch"
wine="$tmp/target/wine-cx/bin/wine"
printf '#!/bin/sh\n' > "$wine"
chmod +x "$wine"
unset WINE MACBOX_MSC_LIB CROSSOVER_VERSION
export HOME="$tmp"
run() {
    ! "$tmp/tools/macos/run.sh" config > "$tmp/out" 2>&1 || fail "run.sh went on without D3DMetal"
    grep -q 'D3DMetal is missing' "$tmp/out" || { cat "$tmp/out"; fail "run.sh stopped elsewhere"; }
}
warned() { grep -q 'does not match the patches' "$tmp/out"; }

"$tmp/tools/macos/build-crossover-wine.sh" --stamp > "$tmp/target/wine-cx/.macbox-patches"
run
! warned || fail "a warning about a Wine that matches"
echo 'another patch' > "$tmp/tools/macos/patches/two.patch"
run
warned || fail "no warning about a Wine without the newest patch"
rm "$tmp/target/wine-cx/.macbox-patches"
run
warned || fail "no warning about a Wine without a stamp"
export WINE="$wine"
run
! warned || fail "a warning about a Wine the user named"
echo "run.sh and the installed Wine: ok"
