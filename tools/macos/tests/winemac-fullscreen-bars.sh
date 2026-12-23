#!/bin/sh
# Check where Wine's patched Mac driver puts the black bars of a full-screen
# window (tools/macos/patches/winemac-fullscreen-bars-origin.patch) on
# displays that are not at the virtual screen's origin. The driver's own lines
# that choose the opening and the ones that draw the bars are compiled into a
# probe with made-up displays, so it opens no window and needs neither a
# second display nor Wine.
#
# It wants the source archive build-crossover-wine.sh leaves in
# target/crossover. Set CROSSOVER to use another folder.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
target="$here/../../../target"
[ -d "$target/crossover" ] || target="$HOME/Library/Caches/macbox-gdk/target"
crossover=${CROSSOVER:-"$target/crossover"}
archive="$crossover/crossover-sources-${CROSSOVER_VERSION:-26.3.0}.tar.gz"
[ -f "$archive" ] || { echo "Set CROSSOVER to the folder CrossOver Wine was built in." >&2; exit 1; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-bars.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

driver=sources/wine/dlls/winemac.drv
tar -xzf "$archive" -C "$tmp" "$driver/window.c" "$driver/cocoa_window.m"
[ -n "${UNPATCHED:-}" ] || patch -d "$tmp/sources/wine" -p1 -f -s < "$here/../patches/winemac-fullscreen-bars-origin.patch"
sed -n '/^    if (fullscreen || fullscreen != data->fullscreen)$/,/^    }$/p' "$tmp/$driver/window.c" > "$tmp/opening.inc"
sed -n '/^    - (void) setMask:(CGRect)rect$/,/^    }$/p' "$tmp/$driver/cocoa_window.m" > "$tmp/bars.inc"
[ -s "$tmp/opening.inc" ] && [ -s "$tmp/bars.inc" ] || { echo "the driver's source is not as expected" >&2; exit 1; }

cat > "$tmp/probe.m" <<'PROBE'
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

typedef struct { int left, top, right, bottom; } RECT;
struct window_rects { RECT window, client, visible; };
struct macdrv_win_data { struct window_rects rects; void *cocoa_window; BOOL fullscreen; };

static BOOL EqualRect(const RECT *a, const RECT *b) { return !memcmp(a, b, sizeof(*a)); }
static CGRect cgrect_from_rect(RECT r) { return CGRectMake(r.left, r.top, r.right - r.left, r.bottom - r.top); }

/* The window's view, which starts at the visible rect. */
@interface View : NSObject
@property (retain) CALayer *layer;
@end
@implementation View
@end
@interface Window : NSObject
@property (retain) View *contentView;
@property (retain) CAShapeLayer *contentViewMaskLayer;
@end
@implementation Window
#include "bars.inc"
@end

static void macdrv_set_window_mask(void *window, CGRect rect) { [(Window *)window setMask:rect]; }

/* The lines of macdrv_WindowPosChanged. */
static void place_bars(struct macdrv_win_data *data, BOOL fullscreen)
{
#include "opening.inc"
}

/* Every 10th point of the view is black where the window is not, and only there. */
static int check(const char *what, RECT visible, RECT window)
{
    struct macdrv_win_data data = {{window, window, visible}};
    Window *w = [Window new];
    int covered = 0, wrong = 0, points = 0;

    w.contentView = [View new];
    w.contentView.layer = [CALayer layer];
    w.contentView.layer.bounds = CGRectMake(0, 0, visible.right - visible.left, visible.bottom - visible.top);
    data.cocoa_window = w;
    place_bars(&data, YES);
    for (int y = visible.top + 5; y < visible.bottom; y += 10)
        for (int x = visible.left + 5; x < visible.right; x += 10, points++)
        {
            CGPoint p = CGPointMake(x - visible.left, y - visible.top);
            BOOL inside = x >= window.left && x < window.right && y >= window.top && y < window.bottom;
            BOOL black = w.contentViewMaskLayer && CGPathContainsPoint(w.contentViewMaskLayer.path, NULL, p, false);
            covered += black;
            wrong += black == inside;
        }
    printf("%-52s %3d%% black, %3d%% wrong\n", what, covered * 100 / points, (wrong * 100 + points - 1) / points);
    return wrong != 0;
}

int main(void)
{
    int bad = 0;
    @autoreleasepool
    {
        /* A captioned window that covers its display hangs over it on every side. */
        bad += check("covering, on the main display", (RECT){0, 0, 2560, 1440}, (RECT){-4, -30, 2564, 1444});
        bad += check("covering, on a display to the left", (RECT){-2560, 0, 0, 1440}, (RECT){-2564, -30, 4, 1444});
        bad += check("covering, on a display above", (RECT){300, -1440, 2860, 0}, (RECT){296, -1470, 2864, 4});
        /* A display mode smaller than the display leaves the window in its middle. */
        bad += check("a smaller mode, on the main display", (RECT){0, 0, 2560, 1440}, (RECT){320, 180, 2240, 1260});
        bad += check("a smaller mode, on a display to the left", (RECT){-2560, 0, 0, 1440}, (RECT){-2240, 180, -320, 1260});
    }
    printf("full-screen bars: %d of 5 cases wrong\n", bad);
    return bad != 0;
}
PROBE
clang -fno-objc-arc -Wall -I"$tmp" -framework Cocoa -framework QuartzCore "$tmp/probe.m" -o "$tmp/probe"
"$tmp/probe"
