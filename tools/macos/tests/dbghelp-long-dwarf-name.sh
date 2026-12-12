#!/bin/sh
# Regression probe for tools/macos/patches/dbghelp-dwarf-long-name.patch:
# dbghelp must parse DWARF names of MAX_SYM_NAME (2000) bytes or more without
# corrupting its pool, for SymInitializeW with invade set and for
# MiniDumpWriteDump. CrossOver's dbghelp reads DWARF 2 to 4 only, so the probe
# is built with DWARF 4; with DWARF 5 it would skip the unit and always pass.
set -eu
cd "$(dirname "$0")/../../.."
wine=${WINE:-$PWD/target/wine-cx/bin/wine}
[ -x "$wine" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-dbghelp-dwarf.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
export WINEDEBUG="${WINEDEBUG:--all}"
trap '[ ! -d "$WINEPREFIX" ] || "$server" -w; rm -rf "$tmp"' EXIT

tools/macos/gnullvm-cc.sh -gdwarf-4 -O0 -Wall -Wextra -x c - -ldbghelp -o "$tmp/dbghelp-dwarf.exe" <<'C'
#include <stdio.h>
#include <windows.h>
#include <dbghelp.h>

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define DUP2(x) CAT(x, x)
#define DUP4(x) DUP2(DUP2(x))
#define DUP8(x) DUP2(DUP4(x))
#define DUP16(x) DUP2(DUP8(x))
#define DUP32(x) DUP2(DUP16(x))
#define DUP64(x) DUP2(DUP32(x))
#define DUP128(x) DUP2(DUP64(x))
#define DUP256(x) DUP2(DUP128(x))

/* 16 * 256 = 4096-character symbol name, exceeding MAX_SYM_NAME (2000). */
#define LONG_FN_NAME CAT(long_dwarf_sym_, DUP256(abcdef0123456789))

__attribute__((noinline))
static int LONG_FN_NAME(int a, int b, int c, int d)
{
    return a + b + c + d;
}

__attribute__((noinline))
static int follow_up_with_params(int x, int y, int z, int w)
{
    return LONG_FN_NAME(x, y, z, w) + 1;
}

int main(void)
{
    HANDLE proc = GetCurrentProcess();
    char dump_path[MAX_PATH];
    HANDLE file;
    BOOL ok;

    if (follow_up_with_params(1, 2, 3, 4) != 11)
    {
        fprintf(stderr, "unexpected function result\n");
        return 1;
    }

    if (!SymInitializeW(proc, NULL, TRUE))
    {
        fprintf(stderr, "SymInitializeW failed: %lu\n", GetLastError());
        return 1;
    }
    SymCleanup(proc);

    if (!GetTempPathA(sizeof(dump_path) - 16, dump_path))
    {
        fprintf(stderr, "GetTempPathA failed: %lu\n", GetLastError());
        return 1;
    }
    lstrcatA(dump_path, "probe.dmp");
    file = CreateFileA(dump_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE)
    {
        fprintf(stderr, "CreateFileA failed: %lu\n", GetLastError());
        return 1;
    }

    ok = MiniDumpWriteDump(proc, GetCurrentProcessId(), file, MiniDumpNormal,
                           NULL, NULL, NULL);
    CloseHandle(file);
    DeleteFileA(dump_path);
    if (!ok)
    {
        fprintf(stderr, "MiniDumpWriteDump failed: %lu\n", GetLastError());
        return 1;
    }

    puts("dbghelp long DWARF name passed");
    return 0;
}
C

"$wine" "$tmp/dbghelp-dwarf.exe"
