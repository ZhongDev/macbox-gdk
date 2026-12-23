#!/bin/sh
# Stress test and benchmark for tools/macos/patches/ntdll-wake-lock-sleep.patch.
# Usage: tools/macos/tests/wake-lock-sleep.sh [ROUNDS]   (5 by default, 1 minute)
#
# What it models: threads that share one of the 256 queues behind Wine's
# RtlWaitOnAddress, and so its lock. Each takes one of eight mutexes built on
# RtlWaitOnAddress, counts, lets go, and wakes an address nobody waits on.
# The table goes from fewer threads than cores to three times as many, then
# adds what a freeze seen elsewhere had: two threads of idle priority among
# busy ones, and 100 waiters in the queue, so that the lock is held for longer.
# Every case runs the old way (MACBOX_WAKE_LOCK_SLEEP=0, which only spins) and
# the new way in turn, in the order A B B A.
#
# What it does not model: a title. No title takes this lock all the time, so
# the ratios are for the worst case and say nothing about frame times. The
# case with 2 threads is the nearest to normal use, and should not change.
#
# How to read it: Mops/s is mutex rounds in all threads, longest is the
# longest any one round took, and both are medians with the range over the
# rounds. It fails when a count is wrong, a thread is never woken, or the new
# way is not at least four times as fast with three times as many threads as
# cores: a Wine without the patch does not know the switch and gives the same
# twice. It uses every core. For timings that count, close everything else.
set -eu
cd "$(dirname "$0")/../../.."
rounds=${1:-5}
wine=${WINE:-$PWD/target/wine-cx/bin/wine}
[ -x "$wine" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-wake-lock.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
export WINEDEBUG="${WINEDEBUG:--all}"
trap '[ ! -d "$WINEPREFIX" ] || "$server" -k 2> /dev/null || true; rm -rf "$tmp"' EXIT

tools/macos/gnullvm-cc.sh -O2 -Wall -Wextra -x c - -lntdll -o "$tmp/wake-lock.exe" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

NTSYSAPI NTSTATUS NTAPI RtlWaitOnAddress(const void *, const void *, SIZE_T, const LARGE_INTEGER *);
NTSYSAPI void NTAPI RtlWakeAddressSingle(const void *);
NTSYSAPI void NTAPI RtlWakeAddressAll(const void *);

/* ntdll picks the queue by bits 4 to 11 of the address, so words a page
 * apart share one. */
#define MUTEXES 8
#define MAX_THREADS 256
#define MAX_ROUNDS 50
struct page
{
    volatile LONG word;
    LONG64 count;
    char pad[4096 - 16];
};
static struct page __attribute__((aligned(4096))) mutexes[MUTEXES], parked, nobody;
static struct { LONG64 ops; double longest; char pad[112]; } stats[MAX_THREADS];
static volatile LONG go, stop, ready;
static LARGE_INTEGER freq;

struct result { double mops, longest; int wrong; };

/* 0 free, 1 taken, 2 taken and somebody may be waiting. */
static void lock(volatile LONG *word)
{
    LONG waiting = 2;
    if (!InterlockedCompareExchange(word, 1, 0)) return;
    while (InterlockedExchange(word, 2)) RtlWaitOnAddress((const void *)word, &waiting, sizeof(waiting), NULL);
}

static void unlock(volatile LONG *word)
{
    if (InterlockedExchange(word, 0) == 2) RtlWakeAddressSingle((const void *)word);
}

static DWORD WINAPI park(void *arg)
{
    LONG zero = 0;
    (void)arg;
    InterlockedIncrement(&ready);
    while (!parked.word) RtlWaitOnAddress((const void *)&parked.word, &zero, sizeof(zero), NULL);
    return 0;
}

static DWORD WINAPI worker(void *arg)
{
    unsigned n = (unsigned)(ULONG_PTR)arg;
    LARGE_INTEGER before, now;

    InterlockedIncrement(&ready);
    while (!go) Sleep(1);
    QueryPerformanceCounter(&before);
    while (!stop)
    {
        struct page *mutex = &mutexes[(n + stats[n].ops) % MUTEXES];
        double ms;

        lock(&mutex->word);
        mutex->count++;
        unlock(&mutex->word);
        RtlWakeAddressSingle((const void *)&nobody.word);
        QueryPerformanceCounter(&now);
        ms = (now.QuadPart - before.QuadPart) * 1e3 / freq.QuadPart;
        if (ms > stats[n].longest) stats[n].longest = ms;
        before = now;
        stats[n].ops++;
    }
    return 0;
}

/* One case in a process of its own, as the switch is read at its start. */
static int child(struct result *result, char **argv)
{
    int threads = atoi(argv[0]), idle = atoi(argv[1]), sleepers = atoi(argv[2]), ms = atoi(argv[3]);
    HANDLE work[MAX_THREADS], wait[MAX_THREADS];
    LONG64 ops = 0, counted = 0;
    LARGE_INTEGER start, end;

    QueryPerformanceFrequency(&freq);
    for (int i = 0; i < sleepers; i++)
        wait[i] = CreateThread(NULL, 65536, park, NULL, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    for (int i = 0; i < threads + idle; i++)
    {
        work[i] = CreateThread(NULL, 65536, worker, (void *)(ULONG_PTR)i, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
        SetThreadPriority(work[i], i < threads ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_IDLE);
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    while (ready < threads + idle + sleepers) Sleep(1);
    Sleep(20);
    QueryPerformanceCounter(&start);
    go = 1;
    Sleep(ms);
    stop = 1;
    for (int i = 0; i < threads + idle; i++)
        if (WaitForSingleObject(work[i], 30000)) result->wrong = 2;
    QueryPerformanceCounter(&end);
    InterlockedExchange(&parked.word, 1);
    RtlWakeAddressAll((const void *)&parked.word);
    for (int i = 0; i < sleepers; i++)
        if (WaitForSingleObject(wait[i], 30000)) result->wrong = 2;
    for (int i = 0; i < threads + idle; i++)
    {
        ops += stats[i].ops;
        if (stats[i].longest > result->longest) result->longest = stats[i].longest;
    }
    for (int i = 0; i < MUTEXES; i++) counted += mutexes[i].count;
    if (counted != ops && !result->wrong) result->wrong = 1;
    result->mops = ops * (double)freq.QuadPart / (end.QuadPart - start.QuadPart) / 1e6;
    TerminateProcess(GetCurrentProcess(), 0);
    return 0;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    HANDLE mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(struct result), "macbox-wake-lock");
    struct result *shared = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, 0);
    int rounds = argc > 1 ? atoi(argv[1]) : 5, failed = 0;
    SYSTEM_INFO info;

    if (argc > 5) return child(shared, argv + 2);
    if (rounds < 1 || rounds > MAX_ROUNDS) rounds = 5;
    GetSystemInfo(&info);
    int cores = info.dwNumberOfProcessors, many = min(cores * 3, 200);
    struct { int threads, idle, parked, ms; } cases[] = {
        {2, 0, 0, 500}, {max(cores / 2, 3), 0, 0, 500}, {cores, 0, 0, 500}, {many, 0, 0, 500}, {many, 2, 100, 1500}};
    printf("%d cores, %d rounds       old: Mops/s        longest ms       new: Mops/s        longest ms\n", cores, rounds);
    for (int c = 0; c < 5; c++)
    {
        double mops[2][MAX_ROUNDS], longest[2][MAX_ROUNDS];
        for (int r = 0; r < rounds * 2; r++)
        {
            int new_way = (r % 4 == 1 || r % 4 == 2);
            char line[256];
            STARTUPINFOA startup = {.cb = sizeof(startup)};
            PROCESS_INFORMATION process;

            memset(shared, 0, sizeof(*shared));
            SetEnvironmentVariableA("MACBOX_WAKE_LOCK_SLEEP", new_way ? NULL : "0");
            snprintf(line, sizeof(line), "\"%s\" child %d %d %d %d", argv[0], cases[c].threads, cases[c].idle, cases[c].parked, cases[c].ms);
            if (!CreateProcessA(NULL, line, NULL, NULL, FALSE, 0, NULL, NULL, &startup, &process)) return 3;
            if (WaitForSingleObject(process.hProcess, 90000))
            {
                TerminateProcess(process.hProcess, 1);
                shared->wrong = 3;
            }
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            if (shared->wrong || !shared->mops)
            {
                printf("%s way: %s\n", new_way ? "new" : "old", shared->wrong == 1 ? "a count is wrong" : shared->wrong == 2 ? "a thread was never woken" : "the process hung or ended early");
                failed = 1;
            }
            mops[new_way][r / 2] = shared->mops;
            longest[new_way][r / 2] = shared->longest;
        }
        printf("%3d threads%s", cases[c].threads, cases[c].idle ? " + 2 idle  " : "           ");
        for (int way = 0; way < 2; way++)
        {
            qsort(mops[way], rounds, sizeof(double), by_value);
            qsort(longest[way], rounds, sizeof(double), by_value);
            printf("  %6.2f (%5.2f-%5.2f)  %6.1f (%5.1f-%6.1f)", mops[way][rounds / 2], mops[way][0], mops[way][rounds - 1],
                   longest[way][rounds / 2], longest[way][0], longest[way][rounds - 1]);
        }
        printf("\n");
        fflush(stdout);
        if (c == 3 && mops[1][rounds / 2] < 4 * mops[0][rounds / 2])
        {
            printf("with %d threads the new way is not four times as fast: does this Wine have the patch?\n", cases[c].threads);
            failed = 1;
        }
    }
    return failed;
}
C

"$wine" "$tmp/wake-lock.exe" "$rounds"
