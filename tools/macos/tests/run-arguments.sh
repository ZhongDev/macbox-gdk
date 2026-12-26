#!/bin/sh
# run.sh hands the title's files over as Wine paths, relative ones from the
# folder it is called from, and leaves the other arguments alone. Needs no
# Wine: wine and cargo are stand-ins, and wine's prints its arguments.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(cd "$(mktemp -d "${TMPDIR:-/tmp}/macbox-run-arguments.XXXXXX")" && pwd)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/tools/macos" "$tmp/bin" "$tmp/games/sub"
# Homebrew's cargo must not come before the stand-in.
sed '/^export PATH=/d' tools/macos/run.sh > "$tmp/tools/macos/run.sh"
cat > "$tmp/bin/cargo" <<'SH2'
#!/bin/sh
[ "$1" != metadata ] || echo '{"target_directory":"/built"}'
SH2
printf '#!/bin/sh\nshift\nprintf "%%s\\n" "$@"\n' > "$tmp/bin/wine"
chmod +x "$tmp/bin/"*
: > "$tmp/converter"
# Files called as a command, an option and an argument of the title's too.
for file in 'a title.exe' sub/other.exe run --execute raw.txt; do
    : > "$tmp/games/$file"
done
unset DXC_LIB MACBOX_HELPER_DXC MACBOX_DIAGNOSTICS
export HOME="$tmp" PATH="$tmp/bin:$PATH" WINE="$tmp/bin/wine" MACBOX_GPU=d3d12 MACBOX_MSC_LIB="$tmp/converter"
games="Z:$(printf '%s' "$tmp/games" | tr / '\\')"

(cd "$tmp/games" && sh ../tools/macos/run.sh run --execute 'a title.exe' sub/other.exe missing.exe sub \
    "$tmp/games/raw.txt" 'Z:\raw.txt' -- raw.txt) > "$tmp/out"
printf '%s\n' run --execute "$games\\a title.exe" "$games\\sub\\other.exe" missing.exe sub \
    "$games\\raw.txt" 'Z:\raw.txt' -- raw.txt > "$tmp/expected"
diff "$tmp/expected" "$tmp/out" || { echo "FAIL: run.sh's arguments (expected above, got below)" >&2; exit 1; }
echo "run.sh and its arguments: ok"
