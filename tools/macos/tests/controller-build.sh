#!/bin/zsh
# Exercise the Wine upgrade without compiling Wine or touching the shared cache.
set -eu
ROOT="${0:A:h:h:h:h}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/macbox-controller.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
fail() { print -u2 -- "$*"; exit 1; }

libs=(gmp.10 nettle.8 hogweed.6 gnutls.30 freetype.6 SDL2-2.0.0)

prepare() {
  local fixture="$tmp/$1"
  mkdir -p "$fixture/tools/macos" "$fixture/bin"
  # Isolate the shared cache and native wrappers from every real checkout.
  sed 's|ALIAS="$HOME/Library/Caches/macbox-gdk"|ALIAS="$CONTROLLER_TEST_CACHE"|' \
    "$ROOT/tools/macos/build-crossover-wine.sh" > "$fixture/tools/macos/build-crossover-wine.sh"
  grep -q 'ALIAS="$CONTROLLER_TEST_CACHE"' "$fixture/tools/macos/build-crossover-wine.sh" \
    || fail "test cache isolation did not apply"
  cp "$ROOT/tools/macos/build-deps.sh" "$fixture/tools/macos/"
  print 'NATIVE_TOOLS="$CONTROLLER_TEST_BIN"' > "$fixture/tools/macos/native-build-tools.sh"
  local prefix="$fixture/target/wine-cx" obj="$fixture/target/crossover/build"
  local src="$fixture/target/crossover/sources/wine"
  mkdir -p "$src/dlls/win32u" "$obj/include" "$prefix/bin" \
    "$prefix/lib/wine/x86_64-unix" "$prefix/lib/wine/x86_64-windows" \
    "$prefix/lib/external/D3DMetal.framework" \
    "$fixture/target/deps/lib"
  print '/* macbox-gdk fallback */' > "$src/dlls/win32u/vulkan.c"
  print 'old configuration' > "$obj/Makefile"
  print '/* no SDL */' > "$obj/include/config.h"
  print 'previous-install' > "$prefix/.macbox-patches"
  print 'keep D3DMetal' > "$prefix/lib/external/D3DMetal.framework/sentinel"
  local lib
  for lib in $libs; do print "$lib fixture" > "$fixture/target/deps/lib/lib$lib.dylib"; done
  sed -n 's/^  "\([^ ]*\.tar\.[^ ]*\) .*/\1/p' "$fixture/tools/macos/build-deps.sh" > "$fixture/target/deps/.relinked"
  printf '#!/bin/sh\nexit 0\n' > "$prefix/bin/wine"
  printf '#!/bin/sh\nshift\nexec "$@"\n' > "$fixture/bin/arch"
  printf '#!/bin/sh\nprintf "1\\n"\n' > "$fixture/bin/sysctl"
  cat > "$src/configure" <<'CONFIGURE'
#!/bin/sh
set -eu
printf '%s\n' "$@" > configure.args
mkdir -p include
if [ "${CONTROLLER_TEST_NO_SDL:-0}" = 0 ]; then
  printf '#define SONAME_LIBSDL2 "libSDL2-2.0.0.dylib"\n' > include/config.h
fi
CONFIGURE
  cat > "$fixture/bin/make" <<'MAKE'
#!/bin/sh
set -eu
for target in "$@"; do
  case "$target" in
    -j*) ;;
    server/wineserver|dlls/ntdll/ntdll.so|dlls/ntdll/x86_64-windows/ntdll.dll|\
    dlls/dbghelp/x86_64-windows/dbghelp.dll|dlls/mmdevapi/x86_64-windows/mmdevapi.dll|\
    dlls/setupapi/x86_64-windows/setupapi.dll|\
    dlls/winebus.sys/winebus.so|dlls/winecoreaudio.drv/winecoreaudio.so|\
    dlls/win32u/win32u.so|dlls/winemac.drv/winemac.so)
      mkdir -p "$(dirname "$target")"
      printf 'rebuilt %s\n' "$target" > "$target" ;;
    *) echo "unexpected full build/install: $target" >&2; exit 1 ;;
  esac
done
MAKE
  chmod +x "$prefix/bin/wine" "$src/configure" "$fixture/bin/"*
}

run_build() {
  local fixture="$tmp/$1"
  CONTROLLER_TEST_CACHE="$fixture/cache" CONTROLLER_TEST_BIN="$fixture/bin" \
    CONTROLLER_TEST_NO_SDL="${2:-0}" DEPS="${3:-$fixture/target/deps}" \
    PATH="$fixture/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    zsh "$fixture/tools/macos/build-crossover-wine.sh" > "$fixture/log" 2>&1
}

# A source archive with two files to patch, dated as archives are, and a patch
# to each. Of a made-up version, whose archive has no known checksum.
archive() {
  local fixture="$tmp/$1" part
  local src="$fixture/archive/sources/wine"
  mkdir -p "$fixture/archive"
  cp -R "$fixture/target/crossover/sources" "$fixture/archive/"
  mkdir -p "$fixture/tools/macos/patches"
  for part in setupapi/devinst dbghelp/dwarf; do
    mkdir -p "$src/dlls/${part:h}"
    print 'original' > "$src/dlls/$part.c"
    touch -t 202001010000 "$src/dlls/$part.c"
    change "$1" "$part" patched
  done
  /usr/bin/tar -czf "$fixture/target/crossover/crossover-sources-1.0.tar.gz" -C "$fixture/archive" sources
}
change() {
  printf -- '--- a/dlls/%s.c\n+++ b/dlls/%s.c\n@@ -1 +1 @@\n-original\n+%s\n' "$2" "$2" "$3" \
    > "$tmp/$1/tools/macos/patches/${2:t}.patch"
}

prepare upgrade
run_build upgrade || { cat "$tmp/upgrade/log"; fail "upgrade failed"; }
prefix="$tmp/upgrade/target/wine-cx"
[[ -f $prefix/lib/wine/x86_64-unix/winebus.so ]] || fail "existing Wine did not gain the SDL controller bus"
[[ "$(< "$prefix/lib/wine/x86_64-unix/winebus.so")" == 'rebuilt dlls/winebus.sys/winebus.so' ]] || fail "wrong controller bus installed"
[[ -f $prefix/lib/wine/x86_64-unix/winecoreaudio.so ]] || fail "existing Wine did not gain the patched CoreAudio driver"
[[ "$(< "$prefix/lib/wine/x86_64-unix/winecoreaudio.so")" == 'rebuilt dlls/winecoreaudio.drv/winecoreaudio.so' ]] || fail "wrong CoreAudio driver installed"
[[ "$(< "$prefix/lib/wine/x86_64-windows/ntdll.dll" 2> /dev/null)" == 'rebuilt dlls/ntdll/x86_64-windows/ntdll.dll' ]] || fail "existing Wine did not gain the patched ntdll.dll"
[[ "$(< "$prefix/lib/wine/x86_64-windows/dbghelp.dll" 2> /dev/null)" == 'rebuilt dlls/dbghelp/x86_64-windows/dbghelp.dll' ]] || fail "existing Wine did not gain the patched dbghelp.dll"
[[ "$(< "$prefix/lib/wine/x86_64-windows/setupapi.dll" 2> /dev/null)" == 'rebuilt dlls/setupapi/x86_64-windows/setupapi.dll' ]] || fail "existing Wine did not gain the patched setupapi.dll"
for part in win32u/win32u.so winemac.drv/winemac.so; do
  [[ "$(< "$prefix/lib/wine/x86_64-unix/${part:t}" 2> /dev/null)" == "rebuilt dlls/$part" ]] || fail "existing Wine did not gain the patched ${part:t}"
done
cmp "$prefix/lib/libSDL2-2.0.0.dylib" "$tmp/upgrade/target/deps/lib/libSDL2-2.0.0.dylib"
[[ "$(< "$prefix/lib/external/D3DMetal.framework/sentinel")" == 'keep D3DMetal' ]] || fail "D3DMetal changed"
args="$tmp/upgrade/target/crossover/build/configure.args"
! grep -q -- '--without-sdl' "$args" || fail "SDL disabled"
grep -q '^SDL2_LIBS=' "$args" || fail "SDL library flags missing"
[[ -f $prefix/.macbox-patches ]] || fail "successful upgrade not stamped"
expected_stamp="$(zsh "$tmp/upgrade/tools/macos/build-crossover-wine.sh" --stamp)"
[[ "$(< "$prefix/.macbox-patches")" == "$expected_stamp" ]] || fail "successful upgrade kept the previous stamp"

prepare missing-sdl
if run_build missing-sdl 1; then fail "configure without SDL was accepted"; fi
grep -q 'configure did not find SDL2' "$tmp/missing-sdl/log" || { cat "$tmp/missing-sdl/log"; fail "wrong configure error"; }
prefix="$tmp/missing-sdl/target/wine-cx"
[[ -f $prefix/.macbox-patches ]] || fail "failed build removed the previous stamp"
[[ "$(< "$prefix/.macbox-patches")" == previous-install ]] || fail "failed build changed the previous stamp"
[[ ! -e $prefix/lib/wine/x86_64-unix/winebus.so ]] || fail "failed build installed controller bus"
[[ "$(< "$prefix/lib/external/D3DMetal.framework/sentinel")" == 'keep D3DMetal' ]] || fail "failed build changed D3DMetal"

# A patch that is gone from the repository is gone from the source too, and the
# file it changed is newer than its object, so that make compiles it again.
prepare patches
archive patches
export CROSSOVER_VERSION=1.0
print '1.0 previous' > "$tmp/patches/target/wine-cx/.macbox-patches"
src="$tmp/patches/target/crossover/sources/wine/dlls"
run_build patches || { cat "$tmp/patches/log"; fail "patching failed"; }
[[ "$(cat "$src/setupapi/devinst.c" "$src/dbghelp/dwarf.c")" == $'patched\npatched' ]] || fail "the patches are not in the source"
sleep 1
rm "$tmp/patches/tools/macos/patches/dwarf.patch"
run_build patches || { cat "$tmp/patches/log"; fail "building without a patch failed"; }
[[ "$(< "$src/dbghelp/dwarf.c")" == original ]] || fail "a removed patch stayed in the source"
[[ "$(< "$src/setupapi/devinst.c")" == patched ]] || fail "the patch that is left is not in the source"
[[ $src/dbghelp/dwarf.c -nt $tmp/patches/target/crossover/sources/.macbox-version ]] || fail "make would keep the object of a removed patch"
# A changed patch, on a source from before the list of its files was kept.
rm "$tmp/patches/target/crossover/sources/.macbox-files"
change patches setupapi/devinst changed
run_build patches || { cat "$tmp/patches/log"; fail "building with a changed patch failed"; }
[[ "$(< "$src/setupapi/devinst.c")" == changed ]] || fail "a changed patch is not in the source"

# An interrupted extraction leaves nothing that a later run takes for a source.
prepare interrupted
archive interrupted
print '1.0 previous' > "$tmp/interrupted/target/wine-cx/.macbox-patches"
rm -rf "$tmp/interrupted/target/crossover/sources"
cat > "$tmp/interrupted/bin/tar" <<'TAR'
#!/bin/sh
while [ "$1" != -C ]; do shift; done
mkdir -p "$2/sources/wine/dlls"
exit 1
TAR
chmod +x "$tmp/interrupted/bin/tar"
if run_build interrupted; then fail "a failed extraction was accepted"; fi
rm "$tmp/interrupted/bin/tar"
run_build interrupted || { cat "$tmp/interrupted/log"; fail "the run after an interrupted extraction failed"; }
[[ ! -e $tmp/interrupted/target/crossover/sources.part ]] || fail "a part of the source was left behind"

# Another CrossOver version is another stamp, and never goes into an installed
# Wine of the first one.
prepare version
archive version
script="$tmp/version/tools/macos/build-crossover-wine.sh"
[[ "$(zsh "$script" --stamp)" != "$(CROSSOVER_VERSION=2.0 zsh "$script" --stamp)" ]] || fail "the stamp ignores the CrossOver version"
if run_build version; then fail "parts of another version went into an installed Wine"; fi
grep -q 'is CrossOver 26.3.0, not 1.0: remove' "$tmp/version/log" || { cat "$tmp/version/log"; fail "wrong version error"; }
[[ ! -e $tmp/version/target/wine-cx/bin/wineserver ]] || fail "a refused version was installed"
[[ ! -e $tmp/version/target/crossover/sources/wine/dlls/dbghelp ]] || fail "a refused version replaced the source"
unset CROSSOVER_VERSION

# A newer library is another stamp and reaches the installed Wine.
prepare library
script="$tmp/library/tools/macos/build-crossover-wine.sh"
before="$(zsh "$script" --stamp)"
sed -i '' 's/gnutls-[0-9.]*\.tar/gnutls-99.tar/' "$tmp/library/tools/macos/build-deps.sh"
[[ "$(zsh "$script" --stamp)" != "$before" ]] || fail "the stamp ignores the libraries' versions"
cp -R "$tmp/library/target/deps" "$tmp/library/deps-x86"
print 'newer gnutls' > "$tmp/library/deps-x86/lib/libgnutls.30.dylib"
for tool in otool install_name_tool codesign; do printf '#!/bin/sh\n' > "$tmp/library/bin/$tool"; chmod +x "$tmp/library/bin/$tool"; done
run_build library 0 "$tmp/library/deps-x86" || { cat "$tmp/library/log"; fail "building with a newer library failed"; }
[[ "$(< "$tmp/library/target/wine-cx/lib/libgnutls.30.dylib")" == 'newer gnutls' ]] || fail "a newer library did not reach the installed Wine"

# build-deps.sh keeps its libraries while it has the tarballs of all the
# versions it lists, and builds them again when one is new.
deps="$tmp/library/target/deps-x86"
mkdir -p "$deps/lib" "$tmp/library/target/deps-src"
for lib in $libs; do print old > "$deps/lib/lib$lib.dylib"; done
for name in $(sed -n 's/^  "\([^ ]*\.tar\.[^ ]*\) .*/\1/p' "$tmp/library/tools/macos/build-deps.sh"); do touch "$tmp/library/target/deps-src/$name"; done
printf '#!/bin/sh\nexit 1\n' > "$tmp/library/bin/curl"
chmod +x "$tmp/library/bin/curl"
build_deps() { CONTROLLER_TEST_BIN="$tmp/library/bin" PATH="$tmp/library/bin:$PATH" zsh "$tmp/library/tools/macos/build-deps.sh" "$deps" > "$tmp/library/log" 2>&1; }
build_deps && grep -q 'already built' "$tmp/library/log" || { cat "$tmp/library/log"; fail "libraries of the listed versions were not kept"; }
rm "$tmp/library/target/deps-src/gnutls-99.tar.xz"
if build_deps; then fail "a library of a new version was not built"; fi
grep -q 'could not download' "$tmp/library/log" || { cat "$tmp/library/log"; fail "wrong download error"; }
[[ ! -e $deps/lib/libgnutls.30.dylib ]] || fail "a library of an old version was kept"
print 'controller build: 6 checks passed'
