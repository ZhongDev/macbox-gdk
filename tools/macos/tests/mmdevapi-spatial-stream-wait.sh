#!/bin/sh
# Check how Wine's patched spatial audio stream waits for a full buffer
# (MACBOX_AUDIO_SPATIAL_WAIT) against a made-up audio client. The stream's
# source is compiled into a probe that stands in for the device, so it plays
# nothing and needs neither the patch installed nor an audio output.
#
# It wants the source and build folders build-crossover-wine.sh leaves in
# target/crossover. The stream's source itself comes fresh from the source
# archive, with the mmdevapi patches applied. Set CROSSOVER to use another
# folder, and WINE to run the probe with another wine.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
target="$here/../../../target"
[ -d "$target/crossover" ] || target="$HOME/Library/Caches/macbox-gdk/target"
crossover=${CROSSOVER:-"$target/crossover"}
wine=${WINE:-"$target/wine-cx/bin/wine"}
archive="$crossover/crossover-sources-${CROSSOVER_VERSION:-26.3.0}.tar.gz"
headers="$crossover/sources/wine/include"
generated="$crossover/build/include"
if [ ! -f "$archive" ] || [ ! -d "$headers" ] || [ ! -f "$generated/spatialaudioclient.h" ]; then
    echo "Set CROSSOVER to the folder CrossOver Wine was built in." >&2
    exit 1
fi
[ -x "$wine" ] || { echo "Set WINE to the CrossOver wine executable." >&2; exit 1; }
wineserver="$(dirname -- "$wine")/wineserver"
[ -x "$wineserver" ] || { echo "Cannot find wineserver next to wine." >&2; exit 1; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-spatial.XXXXXX")
export WINEPREFIX="$tmp/prefix"
export WINESERVER="$wineserver"
cleanup() {
    if [ -d "$WINEPREFIX" ]; then
        "$wineserver" -w
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT

tar -xzf "$archive" -C "$tmp" sources/wine/dlls/mmdevapi
for patch in "$here"/../patches/mmdevapi-*.patch; do
    patch -d "$tmp/sources/wine" -p1 -f -s < "$patch"
done

cat > "$tmp/probe.c" <<'PROBE'
// The stream's own functions run against this device instead of the Mac's.
#define INITGUID /* main.c has the interfaces' names in Wine */
#include "spatialaudio.c"

#include <stdio.h>

#define CHECK(expr) do { if (!(expr)) { \
    printf("%s:%d: %s failed\n", __func__, __LINE__, #expr); fflush(stdout); ExitProcess(1); } } while (0)

static UINT64 clock_us(void)
{
    LARGE_INTEGER count, freq;
    QueryPerformanceCounter(&count);
    QueryPerformanceFrequency(&freq);
    return count.QuadPart * 1000000.0 / freq.QuadPart;
}

static char logged[4096];
static HRESULT full = AUDCLNT_E_BUFFER_TOO_LARGE; /* what a full buffer answers */
static LONG calls, client_refs, render_refs;
static UINT64 room_at; /* the buffer has room from then on, 0 never */
static float samples[480 * 2];

/* Wine's debug output, kept for the checks. */
unsigned char __cdecl __wine_dbg_get_channel_flags(struct __wine_debug_channel *channel) { return 0; }
const char * __cdecl __wine_dbg_strdup(const char *str) { return str; }
int __cdecl __wine_dbg_header(enum __wine_debug_class cls, struct __wine_debug_channel *channel, const char *func) { return -1; }
int __cdecl __wine_dbg_output(const char *str)
{
    strncat(logged, str, sizeof(logged) - strlen(logged) - 1);
    return strlen(str);
}

static ULONG WINAPI render_Release(IAudioRenderClient *iface) { return InterlockedDecrement(&render_refs); }
static HRESULT WINAPI render_GetBuffer(IAudioRenderClient *iface, UINT32 frames, BYTE **data)
{
    CHECK(render_refs == 1 && frames == 480);
    InterlockedIncrement(&calls);
    if (!room_at || clock_us() < room_at) return full;
    *data = (BYTE *)samples;
    return S_OK;
}
static HRESULT WINAPI render_ReleaseBuffer(IAudioRenderClient *iface, UINT32 frames, DWORD flags) { return S_OK; }
static IAudioRenderClientVtbl render_vtbl = {
    .Release = render_Release, .GetBuffer = render_GetBuffer, .ReleaseBuffer = render_ReleaseBuffer,
};
static IAudioRenderClient render = {&render_vtbl};

static ULONG WINAPI client_Release(IAudioClient *iface) { return InterlockedDecrement(&client_refs); }
static HRESULT WINAPI client_Initialize(IAudioClient *iface, AUDCLNT_SHAREMODE mode, DWORD flags, REFERENCE_TIME duration,
                                        REFERENCE_TIME period, const WAVEFORMATEX *fmt, const GUID *session) { return S_OK; }
static HRESULT WINAPI client_IsFormatSupported(IAudioClient *iface, AUDCLNT_SHAREMODE mode, const WAVEFORMATEX *fmt,
                                               WAVEFORMATEX **closest) { return S_OK; }
static HRESULT WINAPI client_GetDevicePeriod(IAudioClient *iface, REFERENCE_TIME *def, REFERENCE_TIME *min)
{
    if (def) *def = 100000;
    if (min) *min = 100000;
    return S_OK;
}
static HRESULT WINAPI client_Start(IAudioClient *iface) { return S_OK; }
static HRESULT WINAPI client_Stop(IAudioClient *iface) { return S_OK; }
static HRESULT WINAPI client_SetEventHandle(IAudioClient *iface, HANDLE event) { return S_OK; }
static HRESULT WINAPI client_GetService(IAudioClient *iface, REFIID riid, void **service)
{
    InterlockedIncrement(&render_refs);
    *service = &render;
    return S_OK;
}
static IAudioClientVtbl client_vtbl = {
    .Release = client_Release, .Initialize = client_Initialize, .IsFormatSupported = client_IsFormatSupported,
    .GetDevicePeriod = client_GetDevicePeriod, .Start = client_Start, .Stop = client_Stop,
    .SetEventHandle = client_SetEventHandle, .GetService = client_GetService,
};
static IAudioClient audio_client = {&client_vtbl};

static ULONG WINAPI device_AddRef(IMMDevice *iface) { return 2; }
static ULONG WINAPI device_Release(IMMDevice *iface) { return 1; }
static HRESULT WINAPI device_Activate(IMMDevice *iface, REFIID riid, DWORD context, PROPVARIANT *params, void **out)
{
    InterlockedIncrement(&client_refs);
    *out = &audio_client;
    return S_OK;
}
static IMMDeviceVtbl device_vtbl = {.AddRef = device_AddRef, .Release = device_Release, .Activate = device_Activate};
static IMMDevice device = {&device_vtbl};

static ISpatialAudioObjectRenderStream *stream;
static ISpatialAudioObject *object;

static void open_stream(const WCHAR *wait, BOOL start)
{
    static HANDLE event;
    SpatialAudioObjectRenderStreamActivationParams params = {0};
    IAudioFormatEnumerator *formats;
    ISpatialAudioClient *client;
    WAVEFORMATEX *format;
    PROPVARIANT blob;

    if (!event) event = CreateEventW(NULL, FALSE, FALSE, NULL);
    SetEnvironmentVariableW(L"MACBOX_AUDIO_SPATIAL_WAIT", wait);
    CHECK(SpatialAudioClient_Create(&device, &client) == S_OK);
    CHECK(ISpatialAudioClient_GetSupportedAudioObjectFormatEnumerator(client, &formats) == S_OK);
    CHECK(IAudioFormatEnumerator_GetFormat(formats, 0, &format) == S_OK);
    params.ObjectFormat = format;
    params.StaticObjectTypeMask = AudioObjectType_FrontLeft | AudioObjectType_FrontRight;
    params.EventHandle = event;
    blob.vt = VT_BLOB;
    blob.blob.cbSize = sizeof(params);
    blob.blob.pBlobData = (BYTE *)&params;
    CHECK(ISpatialAudioClient_ActivateSpatialAudioStream(client, &blob, &IID_ISpatialAudioObjectRenderStream,
                                                         (void **)&stream) == S_OK);
    CHECK(ISpatialAudioObjectRenderStream_ActivateSpatialAudioObject(stream, AudioObjectType_FrontLeft, &object) == S_OK);
    if (start) CHECK(ISpatialAudioObjectRenderStream_Start(stream) == S_OK);
    ISpatialAudioClient_Release(client);
    full = AUDCLNT_E_BUFFER_TOO_LARGE;
    room_at = 0;
    calls = 0;
    logged[0] = 0;
}

static void close_stream(void)
{
    if (stream) ISpatialAudioObjectRenderStream_Release(stream);
    ISpatialAudioObject_Release(object);
    CHECK(!client_refs && !render_refs);
}

/* One update; how long Begin took, in ms. */
static HRESULT update(double *took)
{
    UINT32 dynamic = ~0, frames = 0;
    UINT64 start = clock_us();
    HRESULT hr = ISpatialAudioObjectRenderStream_BeginUpdatingAudioObjects(stream, &dynamic, &frames);

    *took = (clock_us() - start) / 1000.0;
    if (hr == S_OK) {
        CHECK(frames == 480 && !dynamic);
        CHECK(ISpatialAudioObjectRenderStream_EndUpdatingAudioObjects(stream) == S_OK);
    }
    return hr;
}

/* What another thread does to a stream 30 ms into a wait. */
static enum { NOTHING, OTHER_CALLS, OPEN_UPDATE, STOP, RELEASE, LOSE_DEVICE } act;
static DWORD WINAPI other_thread(void *arg)
{
    ISpatialAudioObjectRenderStream *s = stream;
    ISpatialAudioObject *other;
    UINT32 dynamic, frames;
    UINT64 start;

    Sleep(30);
    start = clock_us();
    switch (act) {
    case NOTHING:
        break;
    case OTHER_CALLS: /* None of them waits for the waiting one. */
        CHECK(ISpatialAudioObjectRenderStream_EndUpdatingAudioObjects(s) == SPTLAUDCLNT_E_OUT_OF_ORDER);
        CHECK(ISpatialAudioObjectRenderStream_ActivateSpatialAudioObject(s, AudioObjectType_FrontRight, &other) == S_OK);
        ISpatialAudioObject_Release(other);
        CHECK(clock_us() - start < 200000);
        room_at = clock_us();
        break;
    case OPEN_UPDATE: /* The lock keeps the waiting one out until this one is open. */
        EnterCriticalSection(&impl_from_ISpatialAudioObjectRenderStream(s)->lock);
        room_at = clock_us();
        CHECK(ISpatialAudioObjectRenderStream_BeginUpdatingAudioObjects(s, &dynamic, &frames) == S_OK);
        LeaveCriticalSection(&impl_from_ISpatialAudioObjectRenderStream(s)->lock);
        break;
    case STOP:
        CHECK(ISpatialAudioObjectRenderStream_Stop(s) == S_OK);
        break;
    case RELEASE:
        stream = NULL;
        CHECK(!ISpatialAudioObjectRenderStream_Release(s));
        break;
    case LOSE_DEVICE:
        full = AUDCLNT_E_DEVICE_INVALIDATED;
        break;
    }
    return 0;
}

static HRESULT update_while(int what, double *took)
{
    HANDLE thread;
    HRESULT hr;

    act = what;
    thread = CreateThread(NULL, 0, other_thread, NULL, 0, NULL);
    hr = update(took);
    CHECK(!WaitForSingleObject(thread, 10000));
    CloseHandle(thread);
    return hr;
}

int main(void)
{
    static const WCHAR *const off[] = {NULL, L"", L"0", L"-5", L"on"};
    double took;
    UINT32 i;

    /* Off: the error comes at once, after one try, and nothing is logged. */
    for (i = 0; i < ARRAY_SIZE(off); ++i) {
        open_stream(off[i], TRUE);
        CHECK(update(&took) == AUDCLNT_E_BUFFER_TOO_LARGE && calls == 1);
        room_at = clock_us();
        CHECK(update(&took) == S_OK && calls == 2);
        close_stream();
        CHECK(!logged[0]);
    }

    /* Room comes during the wait: the update goes on as if it had been there,
     * and the next one, which finds room, is not counted. */
    open_stream(L"1000", TRUE);
    room_at = clock_us() + 30000;
    CHECK(update(&took) == S_OK && took >= 29 && took < 900 && calls > 2);
    printf("room after 30 ms: waited %.1f ms, %ld tries\n", took, calls);
    CHECK(strstr(logged, ": 1 updates found the buffer full, 0 still failed"));
    CHECK(update(&took) == S_OK);
    /* Full again within 20 s of that line: the stream's end logs it. */
    logged[0] = 0;
    room_at = clock_us() + 5000;
    CHECK(update(&took) == S_OK && !logged[0]);
    close_stream();
    CHECK(strstr(logged, ": 2 updates found the buffer full, 0 still failed"));

    /* It never comes: the error, after the time asked for and not before. */
    open_stream(L"40", TRUE);
    CHECK(update(&took) == AUDCLNT_E_BUFFER_TOO_LARGE && took >= 39);
    printf("no room, 40 ms asked for: waited %.1f ms, %ld tries\n", took, calls);
    CHECK(took < 400);
    CHECK(strstr(logged, ": 1 updates found the buffer full, 1 still failed"));
    room_at = clock_us();
    CHECK(update(&took) == S_OK);
    close_stream();

    /* Nothing empties the buffer of a stream that does not play. */
    open_stream(L"1000", FALSE);
    CHECK(update(&took) == AUDCLNT_E_BUFFER_TOO_LARGE && calls == 1);
    CHECK(ISpatialAudioObjectRenderStream_Start(stream) == S_OK);
    CHECK(ISpatialAudioObjectRenderStream_Stop(stream) == S_OK);
    CHECK(update(&took) == AUDCLNT_E_BUFFER_TOO_LARGE && calls == 2);
    close_stream();
    CHECK(!logged[0]);

    /* What other threads do meanwhile. */
    open_stream(L"1000", TRUE);
    CHECK(update_while(OTHER_CALLS, &took) == S_OK && took < 900);
    room_at = 0;
    CHECK(update_while(OPEN_UPDATE, &took) == SPTLAUDCLNT_E_OUT_OF_ORDER && took < 900);
    CHECK(ISpatialAudioObjectRenderStream_EndUpdatingAudioObjects(stream) == S_OK); /* theirs is still open */
    room_at = 0;
    CHECK(update_while(LOSE_DEVICE, &took) == AUDCLNT_E_DEVICE_INVALIDATED && took < 900);
    full = AUDCLNT_E_BUFFER_TOO_LARGE;
    CHECK(update_while(STOP, &took) == AUDCLNT_E_BUFFER_TOO_LARGE && took < 900);
    printf("stopped after 30 ms: waited %.1f ms\n", took);
    close_stream();
    open_stream(L"1000", TRUE);
    CHECK(update_while(RELEASE, &took) == SPTLAUDCLNT_E_RESOURCES_INVALIDATED && took < 900);
    printf("released after 30 ms: waited %.1f ms\n", took);
    close_stream();

    puts("PASS: a spatial audio update waits for room in a full buffer only when asked to");
    return 0;
}
PROBE

"${MINGW_CC:-x86_64-w64-mingw32-gcc}" -std=gnu11 -Wall -Werror -Wno-format-overflow -O2 -fno-strict-aliasing \
    -D__WINESRC__ -D__WINE_PE_BUILD -D_UCRT -isystem "$generated" -isystem "$headers" -isystem "$headers/msvcrt" \
    -I "$tmp/sources/wine/dlls/mmdevapi" -o "$tmp/probe.exe" "$tmp/probe.c" -lole32

# An isolated prefix leaves the installed runtime and user prefixes alone.
WINEDEBUG=-all WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d;winemenubuilder.exe=d' \
    "$wine" "$tmp/probe.exe"
