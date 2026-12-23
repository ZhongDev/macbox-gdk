#!/bin/sh
# Check that a Windows program does not wait for explorer.exe when its window
# comes to the front (tools/macos/patches/winemac-display-change-no-wait.patch).
#
# First the driver's own function that decides whether an activation has a
# display change to tell of runs against made-up displays. Then a small window
# comes to the front, is left for another program's, and comes back, for about
# four seconds on the screen. The thread of the desktop window is paused for
# two seconds: the program's calls for events must not wait for it. On coming
# back nothing may be read or sent, as the displays are the same.
#
# It wants the source archive build-crossover-wine.sh leaves in
# target/crossover, and a Wine with the patch. Set CROSSOVER and WINE to use
# others. The window needs a logged-in desktop.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
target="$here/../../../target"
[ -d "$target/crossover" ] || target="$HOME/Library/Caches/macbox-gdk/target"
crossover=${CROSSOVER:-"$target/crossover"}
wine=${WINE:-"$target/wine-cx/bin/wine"}
archive="$crossover/crossover-sources-${CROSSOVER_VERSION:-26.3.0}.tar.gz"
[ -f "$archive" ] || { echo "Set CROSSOVER to the folder CrossOver Wine was built in." >&2; exit 1; }
[ -x "$wine" ] || { echo "Set WINE to the CrossOver wine executable." >&2; exit 1; }
server="$(dirname "$wine")/wineserver"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-display-change.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d'
trap '[ ! -d "$WINEPREFIX" ] || "$server" -k 2> /dev/null || true; rm -rf "$tmp"' EXIT

tar -xzf "$archive" -C "$tmp" sources/wine/dlls/winemac.drv/display.c sources/wine/dlls/win32u/sysparams.c
patch -d "$tmp/sources/wine" -p1 -f -s < "$here/../patches/winemac-display-change-no-wait.patch"
sed -n '/^typedef double display_rows/,/^ \*              macdrv_displays_changed$/p' "$tmp/sources/wine/dlls/winemac.drv/display.c" |
    sed '$d' | sed '$d' > "$tmp/telling.inc"

cat > "$tmp/telling.c" <<'C'
#include <CoreGraphics/CoreGraphics.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int BOOL;
#define TRUE 1
#define FALSE 0
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))

/* The Mac's displays, made up. */
static struct { CGRect place; size_t width, height; double hz; } displays[2];
static uint32_t count = 1;
static CGError listed = kCGErrorSuccess;

static CGError fake_list(uint32_t max, CGDirectDisplayID *ids, uint32_t *n)
{
    for (*n = 0; *n < count && *n < max; ++*n) ids[*n] = *n + 1;
    return listed;
}
#define CGGetActiveDisplayList fake_list
#define CGDisplayBounds(id) displays[(id) - 1].place
#define CGDisplayCopyDisplayMode(id) ((CGDisplayModeRef)&displays[(id) - 1])
#define MODE(mode) ((__typeof__(&displays[0]))(mode))
#define CGDisplayModeGetPixelWidth(mode) MODE(mode)->width
#define CGDisplayModeGetPixelHeight(mode) MODE(mode)->height
#define CGDisplayModeGetRefreshRate(mode) MODE(mode)->hz
#define CGDisplayModeRelease(mode) (void)(mode)
#include "telling.inc"

static int bad;
static void check(const char *what, BOOL want)
{
    BOOL got = displays_need_telling(TRUE);
    if (got != want) printf("%s: %s\n", what, got ? "told" : "not told"), bad = 1;
}

int main(void)
{
    displays[0].place = CGRectMake(0, 0, 1728, 1117);
    displays[0].width = 3456, displays[0].height = 2234, displays[0].hz = 120;
    displays[1].place = CGRectMake(-2560, 0, 2560, 1440);
    displays[1].width = 5120, displays[1].height = 2880, displays[1].hz = 60;
    check("the first activation", TRUE);
    check("the same displays", FALSE);
    check("the same displays again", FALSE);
    count = 2;
    check("a display added", TRUE);
    check("both the same", FALSE);
    displays[1].place.origin.x = 1728;
    check("a display moved", TRUE);
    displays[0].hz = 60;
    check("another refresh rate", TRUE);
    displays[0].width = 1728;
    check("other pixels", TRUE);
    check("nothing since", FALSE);
    displays_need_telling(FALSE);
    check("a change macOS reported and undid", TRUE);
    check("nothing after it", FALSE);
    listed = kCGErrorFailure;
    check("displays that cannot be read", TRUE);
    listed = kCGErrorSuccess;
    check("the first that can be again", TRUE);
    check("and the same", FALSE);
    setenv("MACBOX_DISPLAY_CHANGE_WAIT", "1", 1);
    check("the old way", TRUE);
    check("the old way again", TRUE);
    printf("display change: %s\n", bad ? "the choice to tell is wrong" : "told only when there is a change");
    return bad;
}
C
clang -Wall -I"$tmp" -framework CoreGraphics "$tmp/telling.c" -o "$tmp/telling"
env -u MACBOX_DISPLAY_CHANGE_WAIT "$tmp/telling"

"$here/../gnullvm-cc.sh" -O2 -Wall -Wextra -x c - -luser32 -o "$tmp/front.exe" <<'C'
#include <stdio.h>
#include <windows.h>

static LARGE_INTEGER freq;
static LONG came, left;
static double longest;
static HANDLE desktop;

static LRESULT CALLBACK proc(HWND window, UINT msg, WPARAM wparam, LPARAM lparam)
{
    if (msg == WM_ACTIVATEAPP) InterlockedIncrement(wparam ? &came : &left);
    return DefWindowProcA(window, msg, wparam, lparam);
}

/* Look for events as a title's input poll does, until *count is want. */
static BOOL look(LONG *count, LONG want, DWORD ms)
{
    DWORD start = GetTickCount();
    LARGE_INTEGER before, after;
    MSG msg;

    while (GetTickCount() - start < ms)
    {
        QueryPerformanceCounter(&before);
        GetAsyncKeyState(VK_F13);
        while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) DispatchMessageA(&msg);
        QueryPerformanceCounter(&after);
        longest = max(longest, (after.QuadPart - before.QuadPart) * 1e3 / freq.QuadPart);
        if (count && *count >= want) return TRUE;
        Sleep(5);
    }
    return !count;
}

static DWORD WINAPI resume(void *arg)
{
    (void)arg;
    Sleep(2000);
    ResumeThread(desktop);
    return 0;
}

/* Bring the window to the front, once `other` has ended if it is given: macOS
 * may do it by itself then. */
static double front(HWND window, LONG times, HANDLE other)
{
    HANDLE helper;

    longest = 0;
    SuspendThread(desktop);
    helper = CreateThread(NULL, 0, resume, NULL, 0, NULL);
    while (other && WaitForSingleObject(other, 0)) look(NULL, 0, 20);
    ShowWindow(window, SW_SHOW);
    SetForegroundWindow(window);
    if (!look(&came, times, 3000)) longest = -1;
    look(NULL, 0, 300);
    ResumeThread(desktop);
    WaitForSingleObject(helper, INFINITE);
    return longest;
}

int main(int argc, char **argv)
{
    WNDCLASSA cls = {.lpfnWndProc = proc, .lpszClassName = "macbox-front"};
    STARTUPINFOA startup = {.cb = sizeof(startup)};
    PROCESS_INFORMATION other;
    double first, again;
    char line[300];
    HWND window;

    QueryPerformanceFrequency(&freq);
    RegisterClassA(&cls);
    window = CreateWindowExA(0, "macbox-front", "MacBox display-change test", WS_OVERLAPPEDWINDOW,
                             200, argc > 1 ? 400 : 200, 320, 120, NULL, NULL, NULL, NULL);
    if (argc > 1)
    {
        ShowWindow(window, SW_SHOW);
        SetForegroundWindow(window);
        look(&came, 1, 2000);
        look(NULL, 0, 500);
        return 0;
    }
    desktop = OpenThread(THREAD_SUSPEND_RESUME, FALSE, GetWindowThreadProcessId(GetDesktopWindow(), NULL));
    first = front(window, 1, NULL);
    snprintf(line, sizeof(line), "\"%s\" other", argv[0]);
    if (!CreateProcessA(NULL, line, NULL, NULL, FALSE, 0, NULL, NULL, &startup, &other)) return 3;
    look(&left, 1, 3000);
    fprintf(stderr, "coming back\n");
    fflush(stderr);
    again = front(window, 2, other.hProcess);
    if (first < 0 || again < 0)
    {
        printf("display change: the window did not come to the front, not checked\n");
        return 3;
    }
    printf("display change: longest wait for events %.0f ms on coming to the front, %.0f ms on coming back\n", first, again);
    return first > 1000 || again > 1000;
}
C
WINEDEBUG=-all "$wine" wineboot -u > /dev/null 2>&1
bad=0
WINEDEBUG=-all,+event,+system "$wine" "$tmp/front.exe" 2> "$tmp/trace" || bad=1
# What the first program's thread does with the event of its second activation.
# Reading the displays starts with the graphics cards.
thread=$(sed -n 's/^\([0-9a-f]*\):.*DISPLAYS_CHANGED.*/\1/p' "$tmp/trace" | head -1)
sed '1,/^coming back/d' "$tmp/trace" | grep "^$thread:" | sed -n '/DISPLAYS_CHANGED/,$p' > "$tmp/again" || true
if [ ! -s "$tmp/again" ]; then
    echo "display change: no event on coming back, not checked"
    bad=1
elif grep -q 'add_gpu' "$tmp/again"; then
    echo "display change: the same displays were read and told of again"
    bad=1
fi
exit "$bad"
