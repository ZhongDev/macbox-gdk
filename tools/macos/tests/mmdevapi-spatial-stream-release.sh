#!/bin/sh
# Check that Wine stops a spatial audio stream, its timer thread included, when
# a program releases the stream before the stream's objects. Plays silence on
# the default output device.
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
wine=${WINE:-"$root/target/wine-cx/bin/wine"}
if [ ! -x "$wine" ] && [ -z "${WINE:-}" ]; then
    wine="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
fi
[ -x "$wine" ] || { echo "Set WINE to the CrossOver wine executable." >&2; exit 1; }
wineserver="$(dirname -- "$wine")/wineserver"
[ -x "$wineserver" ] || { echo "Cannot find wineserver next to wine." >&2; exit 1; }
cc=${MINGW_CC:-x86_64-w64-mingw32-gcc}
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

"$cc" -std=gnu11 -Wall -Wextra -Werror -O2 -x c - -lole32 -luuid -o "$tmp/probe.exe" <<'PROBE'
#define COBJMACROS
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0a00
#include <windows.h>
#include <initguid.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <spatialaudioclient.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <wchar.h>

#define STREAMS 4
#define WAIT_MS 5000

static void require(const char *what, HRESULT result)
{
    if (SUCCEEDED(result)) return;
    fprintf(stderr, "%s failed: HRESULT 0x%08lx\n", what, (unsigned long)result);
    ExitProcess(1);
}

static int count_audio_timers(void)
{
    THREADENTRY32 entry = {.dwSize = sizeof(entry)};
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    int count = 0;

    if (snapshot == INVALID_HANDLE_VALUE) return -1;
    for (BOOL more = Thread32First(snapshot, &entry); more; more = Thread32Next(snapshot, &entry)) {
        PWSTR name = NULL;
        if (entry.th32OwnerProcessID != GetCurrentProcessId()) continue;
        HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
        if (!thread) continue;
        if (SUCCEEDED(GetThreadDescription(thread, &name)) && name) {
            if (!wcscmp(name, L"audio_client_timer")) ++count;
            LocalFree(name);
        }
        CloseHandle(thread);
    }
    CloseHandle(snapshot);
    return count;
}

static void expect_timers(const char *stage, int expected)
{
    ULONGLONG deadline = GetTickCount64() + WAIT_MS;
    int count;

    while ((count = count_audio_timers()) != expected && GetTickCount64() < deadline) Sleep(20);
    printf("%s: %d audio_client_timer threads (expected %d)\n", stage, count, expected);
    if (count != expected) ExitProcess(1);
}

/* One update of the stream, as a program makes each time the event is set. */
static void play_silence(ISpatialAudioObjectRenderStream *stream, HANDLE event, ISpatialAudioObject **objects)
{
    UINT32 dynamic, frames, bytes;
    BYTE *buffer;

    if (WaitForSingleObject(event, WAIT_MS) != WAIT_OBJECT_0) {
        fprintf(stderr, "The stream never asked for samples\n");
        ExitProcess(1);
    }
    require("BeginUpdatingAudioObjects",
            ISpatialAudioObjectRenderStream_BeginUpdatingAudioObjects(stream, &dynamic, &frames));
    for (int i = 0; i < 2; ++i) {
        require("GetBuffer", ISpatialAudioObject_GetBuffer(objects[i], &buffer, &bytes));
        memset(buffer, 0, bytes);
    }
    require("EndUpdatingAudioObjects", ISpatialAudioObjectRenderStream_EndUpdatingAudioObjects(stream));
}

int main(void)
{
    static const AudioObjectType sides[2] = {AudioObjectType_FrontLeft, AudioObjectType_FrontRight};
    ISpatialAudioObject *objects[STREAMS][2];
    IMMDeviceEnumerator *enumerator;
    IMMDevice *device;
    ISpatialAudioClient *client;
    IAudioFormatEnumerator *formats;
    WAVEFORMATEX *format;
    HANDLE event = CreateEventW(NULL, FALSE, FALSE, NULL);

    require("CoInitializeEx", CoInitializeEx(NULL, COINIT_MULTITHREADED));
    require("CoCreateInstance", CoCreateInstance(&CLSID_MMDeviceEnumerator, NULL, CLSCTX_INPROC_SERVER,
                                                 &IID_IMMDeviceEnumerator, (void **)&enumerator));
    require("GetDefaultAudioEndpoint",
            IMMDeviceEnumerator_GetDefaultAudioEndpoint(enumerator, eRender, eConsole, &device));
    require("Activate", IMMDevice_Activate(device, &IID_ISpatialAudioClient, CLSCTX_INPROC_SERVER, NULL,
                                           (void **)&client));
    require("GetSupportedAudioObjectFormatEnumerator",
            ISpatialAudioClient_GetSupportedAudioObjectFormatEnumerator(client, &formats));
    require("GetFormat", IAudioFormatEnumerator_GetFormat(formats, 0, &format));

    /* Open one stream after another and keep every stream's objects. */
    for (int i = 0; i < STREAMS; ++i) {
        ISpatialAudioObjectRenderStream *stream;
        SpatialAudioObjectRenderStreamActivationParams params = {
            .ObjectFormat = format, .StaticObjectTypeMask = sides[0] | sides[1],
            .Category = AudioCategory_GameEffects, .EventHandle = event,
        };
        PROPVARIANT blob = {.vt = VT_BLOB};

        blob.blob.cbSize = sizeof(params);
        blob.blob.pBlobData = (BYTE *)&params;
        require("ActivateSpatialAudioStream",
                ISpatialAudioClient_ActivateSpatialAudioStream(client, &blob, &IID_ISpatialAudioObjectRenderStream,
                                                               (void **)&stream));
        for (int side = 0; side < 2; ++side)
            require("ActivateSpatialAudioObject",
                    ISpatialAudioObjectRenderStream_ActivateSpatialAudioObject(stream, sides[side],
                                                                               &objects[i][side]));
        require("Start", ISpatialAudioObjectRenderStream_Start(stream));
        expect_timers("Playing", 1);
        play_silence(stream, event, objects[i]);
        if (i % 2) require("Stop", ISpatialAudioObjectRenderStream_Stop(stream));
        ISpatialAudioObjectRenderStream_Release(stream);
        expect_timers("Stream released, its objects kept", 0);
    }

    for (int i = 0; i < STREAMS; ++i) {
        AudioObjectType type = AudioObjectType_None;
        BYTE *buffer;
        UINT32 bytes;
        HRESULT result = ISpatialAudioObject_GetBuffer(objects[i][0], &buffer, &bytes);

        if (result != SPTLAUDCLNT_E_RESOURCES_INVALIDATED) {
            fprintf(stderr, "GetBuffer on an object left behind returned 0x%08lx\n", (unsigned long)result);
            return 1;
        }
        require("GetAudioObjectType", ISpatialAudioObject_GetAudioObjectType(objects[i][1], &type));
        for (int side = 0; side < 2; ++side) {
            if (ISpatialAudioObject_Release(objects[i][side])) {
                fprintf(stderr, "An object left behind was not freed\n");
                return 1;
            }
        }
        if (type != sides[1]) return 1;
    }
    puts("PASS: a released spatial audio stream stops, whatever objects are left");
    return 0;
}
PROBE

# An isolated prefix leaves the installed runtime and user prefixes alone.
WINEDEBUG=-all WINEMSYNC=1 \
    WINEDLLOVERRIDES='mscoree,mshtml=;winedbg.exe=d;winemenubuilder.exe=d' \
    "$wine" "$tmp/probe.exe"
