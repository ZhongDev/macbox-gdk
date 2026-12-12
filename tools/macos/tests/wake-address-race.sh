#!/bin/sh
# Regression probe for tools/macos/patches/ntdll-wake-address-race.patch.
# Usage: tools/macos/tests/wake-address-race.sh [SECONDS]   (20 by default)
#
# RtlWakeAddressAll alerts the waiters it removes in batches of 256, so at
# the 257th waiter it makes a system call in the middle of its walk. Without
# the patch that waiter's entry is already marked as removed: a waiter woken
# spuriously then returns and reuses its stack, the waker reads a garbage
# thread id from it, and the alert for the rest of the batch fails, so the
# waiters queued after it are never woken. Each round here queues 256
# waiters, then 8 that another thread wakes spuriously during the wake, then
# 64 more, and checks that all but the 8 come back. A Wine without the patch
# loses them within a few rounds; a patched one runs to the end.
# The stack overwrite follows the wake-race stress of another GDK runtime
# (GPL-3.0 or later, as MacBox is).
set -eu
cd "$(dirname "$0")/../../.."
secs=${1:-20}
wine=${WINE:-$PWD/target/wine-cx/bin/wine}
[ -x "$wine" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-wake-race.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
export WINEDEBUG="${WINEDEBUG:--all}"
trap '[ ! -d "$WINEPREFIX" ] || "$server" -k 2> /dev/null || true; rm -rf "$tmp"' EXIT

tools/macos/gnullvm-cc.sh -O2 -Wall -Wextra -x c - -lntdll -o "$tmp/wake-race.exe" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

NTSYSAPI NTSTATUS NTAPI RtlWaitOnAddress(const void *, const void *, SIZE_T, const LARGE_INTEGER *);
NTSYSAPI void NTAPI RtlWakeAddressAll(const void *);

/* Queue order: FIRST waiters fill RtlWakeAddressAll's first batch of 256,
 * the first victim is the 257th, and the LATER waiters come after it. */
#define FIRST 256
#define VICTIMS 8
#define LATER 64
#define WAITERS (FIRST + VICTIMS + LATER)

static volatile LONG generation;
static volatile LONG gate;
static volatile LONG acks;
static volatile LONG hammering;
static volatile DWORD victim_tids[VICTIMS];
static NTSTATUS (NTAPI *alert_thread)(HANDLE);

/* Write over the stack the waiter's queue entry lay on, with values that are
 * neither a valid thread id nor a valid pointer. */
static __attribute__((noinline)) void scribble(unsigned seed)
{
    volatile ULONG_PTR junk[64];
    for (int i = 0; i < 64; i++) junk[i] = (ULONG_PTR)-2;
    (void)junk[seed % 64];
}

static DWORD WINAPI waiter(void *arg)
{
    unsigned n = (unsigned)(ULONG_PTR)arg;
    LONG group = n < FIRST ? 0 : n < FIRST + VICTIMS ? 1 : 2, seen = 0;
    if (group == 1) victim_tids[n - FIRST] = GetCurrentThreadId();
    for (LONG round = 1;; round++)
    {
        /* Queue in this group's turn. A spurious wake leaves the loop only
         * once the generation has changed. */
        while (gate < round * 3 + group) Sleep(1);
        while (generation == seen) RtlWaitOnAddress((const void *)&generation, &seen, sizeof(seen), NULL);
        seen = generation;
        scribble(n);
        if (group != 1) InterlockedIncrement(&acks);
    }
    return 0;
}

/* Wake the victims spuriously while the main thread wakes everyone. */
static DWORD WINAPI hammer(void *arg)
{
    unsigned n = 0;
    (void)arg;
    for (;;)
    {
        if (hammering) alert_thread((HANDLE)(ULONG_PTR)victim_tids[n++ % VICTIMS]);
        else Sleep(1);
    }
    return 0;
}

int main(int argc, char **argv)
{
    int secs = argc > 1 ? atoi(argv[1]) : 20;
    DWORD start = GetTickCount();
    LONG round = 0;

    alert_thread = (void *)GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtAlertThreadByThreadId");
    if (!alert_thread)
    {
        fprintf(stderr, "ntdll has no NtAlertThreadByThreadId\n");
        return 1;
    }
    for (int i = 0; i < WAITERS; i++)
        CloseHandle(CreateThread(NULL, 64 * 1024, waiter, (void *)(ULONG_PTR)i,
                                 STACK_SIZE_PARAM_IS_A_RESERVATION, NULL));
    for (int i = 0; i < VICTIMS; i++)
        while (!victim_tids[i]) Sleep(1);
    CloseHandle(CreateThread(NULL, 0, hammer, NULL, 0, NULL));
    while (GetTickCount() - start < (DWORD)secs * 1000)
    {
        LONG want = (FIRST + LATER) * ++round;
        DWORD woken;
        for (LONG group = 0; group < 3; group++)
        {
            InterlockedExchange(&gate, round * 3 + group);
            Sleep(10);
        }
        InterlockedExchange(&hammering, 1);
        InterlockedIncrement(&generation);
        RtlWakeAddressAll((const void *)&generation);
        Sleep(2);
        InterlockedExchange(&hammering, 0);
        woken = GetTickCount();
        while (acks < want && GetTickCount() - woken < 5000) Sleep(1);
        if (acks < want)
        {
            printf("wake-address race: in round %ld, %ld of %d waiters were never woken\n", (long)round,
                   (long)(want - acks), FIRST + LATER);
            fflush(stdout);
            TerminateProcess(GetCurrentProcess(), 2);
        }
    }
    printf("wake-address race: none in %ld rounds\n", (long)round);
    fflush(stdout);
    /* The waiters never return, so end without waiting for them. */
    TerminateProcess(GetCurrentProcess(), 0);
    return 0;
}
C

# macOS has no timeout(1). A damaged queue can also leave a thread spinning
# forever, so a watchdog kills a run that outlives its time by two minutes
# (Wine creates the prefix within that).
"$wine" "$tmp/wake-race.exe" "$secs" &
pid=$!
(
    left=$((secs + 120))
    while [ "$left" -gt 0 ] && kill -0 "$pid" 2> /dev/null; do sleep 1; left=$((left - 1)); done
    kill -9 "$pid" 2> /dev/null || true
) &
watchdog=$!
code=0
wait "$pid" || code=$?
wait "$watchdog" || true
[ "$code" = 0 ] || { echo "wake-address race: the probe ended with code $code" >&2; exit 1; }
