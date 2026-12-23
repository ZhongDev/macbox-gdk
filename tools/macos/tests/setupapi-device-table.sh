#!/bin/sh
# Regression probe for tools/macos/patches/setupapi-devinst-lock.patch.
# Usage: tools/macos/tests/setupapi-device-table.sh [PROCESSES]   (24 by default)
#
# setupapi keeps the ids of all devices it has handed out in one table for the
# process. Each process here starts 24 threads that list every device at the
# same moment, as a title and its XInput DLLs may when a controller is
# connected, and then add devices of their own, so that the table is made,
# filled and grown under its readers. The device node of each must then still
# give that device's id. Without the patch some processes end with an access
# violation, and in about one of three some devices share a node.
#
# The devices exist only while the probe runs, in a prefix of its own.
set -eu
cd "$(dirname "$0")/../../.."
runs=${1:-24}
wine=${WINE:-$PWD/target/wine-cx/bin/wine}
[ -x "$wine" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-setupapi.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
export WINEDEBUG="${WINEDEBUG:--all}"
trap '[ ! -d "$WINEPREFIX" ] || "$server" -k 2> /dev/null || true; rm -rf "$tmp"' EXIT

tools/macos/gnullvm-cc.sh -O2 -Wall -Wextra -x c - -lsetupapi -o "$tmp/device-table.exe" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#include <setupapi.h>
#include <cfgmgr32.h>

#define THREADS 24
#define DEVICES 32 /* a thread: the table starts with 256 slots */

static const GUID class_guid =
    {0x6ea27d11, 0x8f0c, 0x4c57, {0x9a, 0x1b, 0x52, 0x7e, 0x10, 0xc4, 0x3d, 0x68}};
static HANDLE start;
static volatile LONG ready, wrong;
static unsigned run; /* a process that ends early leaves its devices in the registry */

static DWORD WINAPI worker(void *arg)
{
    unsigned n = (unsigned)(ULONG_PTR)arg;
    SP_DEVINFO_DATA device = {.cbSize = sizeof(device)}, added[DEVICES];
    WCHAR id[DEVICES][64], got[MAX_DEVICE_ID_LEN];
    HDEVINFO all, mine = SetupDiCreateDeviceInfoList(&class_guid, NULL);
    DEVINST node;

    InterlockedIncrement(&ready);
    WaitForSingleObject(start, INFINITE);

    all = SetupDiGetClassDevsW(NULL, NULL, NULL, DIGCF_ALLCLASSES);
    for (DWORD i = 0; SetupDiEnumDeviceInfo(all, i, &device); i++)
        if (CM_Get_Device_IDW(device.DevInst, got, MAX_DEVICE_ID_LEN, 0)) InterlockedIncrement(&wrong);
    SetupDiDestroyDeviceInfoList(all);

    for (unsigned i = 0; i < DEVICES; i++)
    {
        swprintf(id[i], 64, L"ROOT\\MACBOX_%02X_%02X\\%04u", n, i, run);
        added[i].cbSize = sizeof(added[i]);
        if (!SetupDiCreateDeviceInfoW(mine, id[i], &class_guid, NULL, NULL, 0, &added[i]))
        {
            fprintf(stderr, "cannot add a device: error %lx\n", (unsigned long)GetLastError());
            ExitProcess(3);
        }
    }
    for (unsigned i = 0; i < DEVICES; i++)
        if (CM_Get_Device_IDW(added[i].DevInst, got, MAX_DEVICE_ID_LEN, 0) || lstrcmpiW(got, id[i]) ||
            CM_Locate_DevNodeW(&node, id[i], 0) || node != added[i].DevInst)
            InterlockedIncrement(&wrong);
    SetupDiDestroyDeviceInfoList(mine);
    return 0;
}

int main(int argc, char **argv)
{
    HANDLE threads[THREADS];

    run = argc > 1 ? atoi(argv[1]) : 0;
    start = CreateEventW(NULL, TRUE, FALSE, NULL);
    for (int i = 0; i < THREADS; i++) threads[i] = CreateThread(NULL, 0, worker, (void *)(ULONG_PTR)i, 0, NULL);
    while (ready < THREADS) Sleep(1);
    SetEvent(start);
    if (WaitForMultipleObjects(THREADS, threads, TRUE, 60000)) return 4;
    if (wrong) printf("%ld of %d devices do not have a node of their own\n", (long)wrong, THREADS * DEVICES);
    return wrong ? 2 : 0;
}
C

# The first start makes the prefix and its devices.
"$wine" wineboot -u > /dev/null 2>&1
crashed=0 mixed=0 other=0 i=0
while [ "$i" -lt "$runs" ]; do
    i=$((i + 1))
    code=0
    "$wine" "$tmp/device-table.exe" "$i" > "$tmp/out" 2>&1 || code=$?
    case $code in
        0) ;;
        2) mixed=$((mixed + 1)) ;;
        3 | 4) other=$((other + 1)); cat "$tmp/out" >&2 ;;
        *) crashed=$((crashed + 1)) ;;
    esac
done
echo "setupapi device table: of $runs processes $crashed ended early, $mixed mixed devices up, $other failed otherwise"
[ "$((crashed + mixed + other))" = 0 ]
