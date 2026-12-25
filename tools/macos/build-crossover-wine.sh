#!/bin/zsh
# Builds CodeWeavers' CrossOver Wine (GPL source, published by CodeWeavers)
# for x86_64 under Rosetta and installs it into target/wine-cx. D3DMetal is
# made for this Wine, and its memory APIs are new enough for MacBox.
#
# DEPS names an x86_64 prefix with FreeType, GnuTLS and SDL2, as
# tools/macos/build-deps.sh builds it.
#
# The patches in tools/macos/patches are applied to the source. A Wine that
# is already installed gets its server, ntdll (Unix library and PE DLL), HID
# bus, CoreAudio, win32u, Mac driver, mmdevapi, dbghelp and setupapi rebuilt,
# and
#   tools/macos/build-crossover-wine.sh --stamp
# prints the stamp of the CrossOver version, the patches and the libraries
# that setup.sh and run.sh compare with the install's.
set -eu
VERSION="${CROSSOVER_VERSION:-26.3.0}"
ROOT="${0:A:h:h:h}"
PATCHES=("${0:A:h}"/patches/*.patch(N))
# The libraries' versions are in the stamp, so that a newer one reaches an
# installed Wine.
LIBS="$(sed -n 's/^  "\([^ ]*\.tar\.[^ ]*\) .*/\1/p' "$ROOT/tools/macos/build-deps.sh")"
stamp() { print -r -- "$VERSION $({ cat "${PATCHES[@]}" /dev/null; print -r -- "$LIBS"; } | shasum -a 256 | cut -c1-64)"; }
if [[ ${1-} == --stamp ]]; then stamp; exit 0; fi
DEPS_REAL="${DEPS:?set DEPS to an x86_64 prefix with FreeType, GnuTLS and SDL2}"
# Wine's build splits flags at spaces, and both the project and the deps
# can live under folders with spaces in their names. Space-free links to
# them keep every path in the build free of spaces.
ALIAS="$HOME/Library/Caches/macbox-gdk"
mkdir -p "$ALIAS" "$ROOT/target"
ln -sfn "$ROOT/target" "$ALIAS/target"
# The deps are copied, and each library's recorded path is pointed at the
# copy, because a prefix built elsewhere may record a folder that is gone.
DEPS="$ALIAS/target/deps"
# Refresh a copy of other versions.
if [[ "$(cat "$DEPS/.relinked" 2> /dev/null)" != "$LIBS" || ! -f $DEPS/lib/libSDL2-2.0.0.dylib ]]; then
  rm -rf "$DEPS"
  ditto "$DEPS_REAL" "$DEPS"
  for lib in "$DEPS"/lib/*.dylib(.N); do
    old_dir="$(otool -D "$lib" | sed -n 2p)"
    old_dir="${old_dir:h}"
    install_name_tool -id "$DEPS/lib/${lib:t}" "$lib" 2> /dev/null
    for ref in $(otool -L "$lib" | awk 'NR > 2 {print $1}' | grep -F "$old_dir/" || true); do
      install_name_tool -change "$ref" "$DEPS/lib/${ref:t}" "$lib" 2> /dev/null
    done
    codesign -f -s - "$lib" 2> /dev/null || true
  done
  print -r -- "$LIBS" > "$DEPS/.relinked"
fi
[[ -f $DEPS/lib/libSDL2-2.0.0.dylib ]] || { echo "$DEPS_REAL has no SDL2: build it with tools/macos/build-deps.sh" >&2; exit 1; }
WORK="$ALIAS/target/crossover"
OBJ="$WORK/build"
PREFIX="$ALIAS/target/wine-cx"
BREW="${BREW:-/opt/homebrew}"
. "${0:A:h}/native-build-tools.sh"
x86() { arch -x86_64 /usr/bin/env PATH="$NATIVE_TOOLS:$BREW/opt/bison/bin:$BREW/opt/flex/bin:$BREW/bin:/usr/bin:/bin:/usr/sbin:/sbin" "$@"; }

mkdir -p "$WORK"
TAR="$WORK/crossover-sources-$VERSION.tar.gz"
verify_source_tar() {
  [[ $VERSION != 26.3.0 ]] ||
    printf '%s  %s\n' ac99c8ca4b3848f3e81784135f023df266b61c2345726ea55a50b3e030dd6872 "$1" | shasum -a 256 -c --quiet
}
fetch_source_tar() {
  [[ ! -f $TAR ]] || ! verify_source_tar "$TAR" || return 0
  (
    partial="$(mktemp "$TAR.part.XXXXXX")"
    trap 'rm -f "$partial"' EXIT
    curl -fL --retry 3 -o "$partial" "https://media.codeweavers.com/pub/crossover/source/crossover-sources-$VERSION.tar.gz"
    verify_source_tar "$partial" || { echo "checksum mismatch for ${TAR:t}" >&2; exit 1; }
    mv "$partial" "$TAR"
  )
}
# The files the patches change. FILES keeps those that patches in this source
# changed, some of which may be gone from the repository since.
patched() { grep -h '^+++ ' "${PATCHES[@]}" /dev/null | awk '{sub(/^b\//, "", $2); print $2}' | sort -u; }
FILES="$WORK/sources/.macbox-files"

# An installed Wine has D3DMetal's DLLs copied over Wine's own, and make
# install would put Wine's back. Rebuild the server, the ntdll, HID bus,
# CoreAudio, win32u and Mac driver Unix libraries and the ntdll, mmdevapi,
# dbghelp and setupapi PE DLLs, which D3DMetal does not replace. The HID bus
# rebuild adds SDL2 support.
# A prefix needs nothing: its copies of Wine's DLLs only name them, and Wine
# loads the installed ones.
installed=0
if [[ -x $PREFIX/bin/wine ]]; then
  installed=1
  # Parts of one version do not work in a Wine of another. A stamp from before
  # they named the version is of 26.3.0.
  have="$(cat "$PREFIX/.macbox-patches" 2> /dev/null || true)"
  [[ $have == *' '* ]] || have="26.3.0 $have"
  [[ ${have%% *} == $VERSION ]] || { echo "the installed Wine is CrossOver ${have%% *}, not $VERSION: remove $PREFIX and run ./setup.sh again" >&2; exit 1; }
  outside=($({ patched; cat "$FILES" 2> /dev/null; } | sort -u |
    grep -v -e '^server/' -e '^dlls/ntdll/unix/' -e '^dlls/ntdll/sync\.c$' \
      -e '^dlls/ntdll/loader\.c$' -e '^dlls/ntdll/ntdll_misc\.h$' \
      -e '^dlls/winecoreaudio\.drv/coreaudio\.c$' -e '^dlls/mmdevapi/spatialaudio\.c$' \
      -e '^dlls/dbghelp/dwarf\.c$' -e '^dlls/setupapi/devinst\.c$' \
      -e '^dlls/win32u/sysparams\.c$' -e '^dlls/winemac\.drv/display\.c$' \
      -e '^dlls/winemac\.drv/window\.c$' || true))
  (( ${#outside} == 0 )) || { echo "the patches change ${outside[*]}: remove $PREFIX and build Wine again" >&2; exit 1; }
fi

# The source is unpacked beside its place and moved there whole, so that an
# interrupted run leaves no part of one. Another version's source goes, and the
# build folder with it: its objects and Makefile are of that source. A source
# without a version is from before it was kept, of 26.3.0.
if [[ ! -d $WORK/sources/wine || "$(cat "$WORK/sources/.macbox-version" 2> /dev/null || print 26.3.0)" != $VERSION ]]; then
  fetch_source_tar
  new="$WORK/sources.part"
  rm -rf "$new"
  mkdir "$new"
  tar -xzf "$TAR" -C "$new" || { rm -rf "$new"; exit 1; }
  print -r -- "$VERSION" > "$new/sources/.macbox-version"
  : > "$new/sources/.macbox-files"
  rm -rf "$WORK/sources" "$OBJ"
  mv "$new/sources" "$WORK/sources"
  rmdir "$new"
fi
SRC="$WORK/sources/wine"

# The files that patches in this source changed are taken from the archive
# again and all patches go in afresh, so nothing of a removed or changed one
# stays. -m dates the files now: make would keep the objects of one that no
# patch changes any more. A source without the list is from before it was kept,
# with patches to the files that they change now. The list is written before
# any patch goes in, so that the next run makes good an interrupted one.
# shortcut: the archive does not have a file that a patch adds, so tar would
# stop here at the next run; leave such files out when a patch adds one.
[[ -f $FILES ]] || patched > "$FILES"
old=(${(f)"$(cat "$FILES")"})
{ print -rl -- $old; patched; } | sed '/^$/d' | sort -u > "$FILES.new"
mv "$FILES.new" "$FILES"
if (( ${#old} )); then
  fetch_source_tar
  tar -xmzf "$TAR" -C "$WORK" sources/wine/$^old
fi
for p in $PATCHES; do
  echo "applying ${p:t}"
  patch -d "$SRC" -p1 -f -s < "$p" >&2 || { echo "${p:t} does not apply to CrossOver $VERSION" >&2; exit 1; }
done
patched > "$FILES"

# CrossOver's win32u names libvulkan even when Wine is built without
# Vulkan. A fallback name lets it compile, and loading it then fails
# cleanly at run time. D3DMetal does not use Vulkan.
VK="$SRC/dlls/win32u/vulkan.c"
if ! grep -q 'macbox-gdk fallback' "$VK"; then
  printf '%s\n' '/* macbox-gdk fallback */' '#ifndef SONAME_LIBVULKAN' '#define SONAME_LIBVULKAN "libvulkan.1.dylib"' '#endif' | cat - "$VK" > "$VK.new"
  mv "$VK.new" "$VK"
fi

mkdir -p "$OBJ"
cd "$OBJ"
# Reconfigure a cached build that was made without SDL2.
if [[ ! -f Makefile ]] || ! grep -q '^#define SONAME_LIBSDL2 ' include/config.h 2> /dev/null; then
  echo "configuring CrossOver Wine"
  # The prefix has spaces in it, so autoconf's default site file path would
  # be split at the first one. No site file is needed.
  # pipe2 is new in macOS 27. With a macOS 27 SDK configure finds it, and
  # on macOS 26 Wine then calls a missing pipe2 and crashes at its first
  # start . Wine's fallback, pipe and fcntl, works on every macOS.
  CONFIG_SITE=/dev/null x86 "$SRC/configure" --prefix="$PREFIX" --enable-archs=x86_64 \
    ac_cv_func_pipe2=no \
    CC="clang -arch x86_64" CXX="clang++ -arch x86_64" \
    CFLAGS="-g -O2 -I$DEPS/include -Wno-error=incompatible-function-pointer-types -Wno-error=int-conversion" \
    LDFLAGS="-L$DEPS/lib -Wl,-rpath,@loader_path/../.." \
    PKG_CONFIG_PATH="$DEPS/lib/pkgconfig" \
    FREETYPE_CFLAGS="-I$DEPS/include/freetype2" FREETYPE_LIBS="-L$DEPS/lib -lfreetype" \
    GNUTLS_CFLAGS="-I$DEPS/include" GNUTLS_LIBS="-L$DEPS/lib -lgnutls" \
    SDL2_CFLAGS="-I$DEPS/include/SDL2 -D_THREAD_SAFE" SDL2_LIBS="-L$DEPS/lib -lSDL2" \
    --without-gstreamer --without-cups --without-sane --without-krb5 \
    --without-netapi --without-pcap --without-usb --without-v4l2 --without-capi \
    --without-gphoto --without-x --without-wayland --without-pulse --without-alsa \
    --without-oss --without-udev --without-inotify --without-vulkan --without-opencl \
    --without-ffmpeg > configure.log 2>&1 || { tail -20 configure.log; exit 1; }
  grep -q '^#define SONAME_LIBSDL2 ' include/config.h || { echo "configure did not find SDL2 in $DEPS, see $OBJ/configure.log" >&2; exit 1; }
fi
if (( installed )); then
  echo "rebuilding the server, ntdll, HID bus, CoreAudio, win32u, Mac driver, mmdevapi, dbghelp and setupapi of the installed CrossOver Wine"
  x86 make -j"$(sysctl -n hw.ncpu)" server/wineserver dlls/ntdll/ntdll.so \
    dlls/ntdll/x86_64-windows/ntdll.dll dlls/dbghelp/x86_64-windows/dbghelp.dll \
    dlls/mmdevapi/x86_64-windows/mmdevapi.dll dlls/setupapi/x86_64-windows/setupapi.dll \
    dlls/winebus.sys/winebus.so dlls/winecoreaudio.drv/winecoreaudio.so \
    dlls/win32u/win32u.so dlls/winemac.drv/winemac.so > make.log 2>&1 || {
      grep -E 'error:|\*\*\*' make.log | grep -v Wno-error | head -5
      exit 1
    }
  install -m 755 server/wineserver "$PREFIX/bin/wineserver"
  install -m 755 dlls/ntdll/ntdll.so "$PREFIX/lib/wine/x86_64-unix/ntdll.so"
  install -m 644 dlls/ntdll/x86_64-windows/ntdll.dll "$PREFIX/lib/wine/x86_64-windows/ntdll.dll"
  install -m 644 dlls/dbghelp/x86_64-windows/dbghelp.dll "$PREFIX/lib/wine/x86_64-windows/dbghelp.dll"
  install -m 644 dlls/mmdevapi/x86_64-windows/mmdevapi.dll "$PREFIX/lib/wine/x86_64-windows/mmdevapi.dll"
  install -m 644 dlls/setupapi/x86_64-windows/setupapi.dll "$PREFIX/lib/wine/x86_64-windows/setupapi.dll"
  install -m 755 dlls/winebus.sys/winebus.so "$PREFIX/lib/wine/x86_64-unix/winebus.so"
  install -m 755 dlls/winecoreaudio.drv/winecoreaudio.so "$PREFIX/lib/wine/x86_64-unix/winecoreaudio.so"
  install -m 755 dlls/win32u/win32u.so "$PREFIX/lib/wine/x86_64-unix/win32u.so"
  install -m 755 dlls/winemac.drv/winemac.so "$PREFIX/lib/wine/x86_64-unix/winemac.so"
else
  echo "building CrossOver Wine"
  x86 make -j"$(sysctl -n hw.ncpu)" > make.log 2>&1 || { grep -E 'error:|\*\*\*' make.log | grep -v Wno-error | head -5; exit 1; }
  x86 make install > install.log 2>&1
fi
# install replaces the inode, so Rosetta cannot retain an old cached code
# signature.
for lib in gmp.10 nettle.8 hogweed.6 gnutls.30 freetype.6 SDL2-2.0.0; do
  install -m 755 "$DEPS/lib/lib$lib.dylib" "$PREFIX/lib/"
done
stamp > "$PREFIX/.macbox-patches"
echo "installed in $PREFIX"
