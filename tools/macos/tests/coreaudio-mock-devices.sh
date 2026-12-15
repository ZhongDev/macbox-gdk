#!/bin/sh
# Check Wine's patched CoreAudio driver against made-up output devices. The
# driver's Unix side is compiled into a probe that stands in for CoreAudio, so
# it needs no Wine runtime, plays nothing and never touches the Mac's devices.
#
# It wants the source and build folders build-crossover-wine.sh leaves in
# target/crossover. The driver itself comes fresh from the source archive,
# with the coreaudio patches applied. Set CROSSOVER to use another folder.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
crossover=${CROSSOVER:-"$here/../../../target/crossover"}
if [ ! -d "$crossover" ] && [ -z "${CROSSOVER:-}" ]; then
    crossover="$HOME/Library/Caches/macbox-gdk/target/crossover"
fi
archive="$crossover/crossover-sources-${CROSSOVER_VERSION:-26.3.0}.tar.gz"
wine="$crossover/sources/wine"
generated="$crossover/build/include"
if [ ! -f "$archive" ] || [ ! -d "$wine" ] || [ ! -f "$generated/mmdeviceapi.h" ]; then
    echo "Set CROSSOVER to the folder CrossOver Wine was built in." >&2
    exit 1
fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-coreaudio.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

tar -xzf "$archive" -C "$tmp" sources/wine/dlls/winecoreaudio.drv sources/wine/dlls/mmdevapi
for patch in "$here"/../patches/coreaudio-*.patch; do
    patch -d "$tmp/sources/wine" -p1 -f -s < "$patch"
done

cat > "$tmp/probe.c" <<'PROBE'
// The driver's own functions run against these devices instead of the Mac's.
#include "coreaudio.c"

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s failed\n", __func__, __LINE__, #expr); exit(1); } } while (0)

enum { SPEAKERS = 41, HEADPHONES = 42, MONITOR = 43 };
static const struct { AudioDeviceID id; const char *uid; } devices[] = {
    {SPEAKERS, "speakers"}, {HEADPHONES, "headphones"}, {MONITOR, "monitor"},
};
static AudioDeviceID system_default, unplugged;
static unsigned device_writes;

struct OpaqueAudioComponent { OSType sub_type; };
struct ComponentInstanceRecord { OSType sub_type; AudioDeviceID device; };

static CFStringRef device_uid(AudioDeviceID id)
{
    for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i)
        if (devices[i].id == id)
            return CFStringCreateWithCString(NULL, devices[i].uid, kCFStringEncodingUTF8);
    return NULL;
}

OSStatus AudioObjectGetPropertyDataSize(AudioObjectID id, const AudioObjectPropertyAddress *addr,
                                        UInt32 qualifier_size, const void *qualifier, UInt32 *size)
{
    switch (addr->mSelector) {
    case kAudioHardwarePropertyDevices:
        *size = (ARRAY_SIZE(devices) - !!unplugged) * sizeof(AudioDeviceID);
        return noErr;
    case kAudioDevicePropertyStreamConfiguration:
        *size = sizeof(AudioBufferList);
        return id == kAudioObjectUnknown ? kAudioHardwareBadObjectError : noErr;
    }
    return kAudioHardwareUnknownPropertyError;
}

OSStatus AudioObjectGetPropertyData(AudioObjectID id, const AudioObjectPropertyAddress *addr,
                                    UInt32 qualifier_size, const void *qualifier, UInt32 *size, void *data)
{
    AudioDeviceID *ids = data;

    switch (addr->mSelector) {
    case kAudioHardwarePropertyDefaultOutputDevice:
        *ids = system_default;
        return noErr;
    case kAudioHardwarePropertyDevices:
        for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i)
            if (devices[i].id != unplugged) *ids++ = devices[i].id;
        return noErr;
    case kAudioHardwarePropertyTranslateUIDToDevice:
        *ids = kAudioObjectUnknown; /* Not an error: that is how macOS says it is gone. */
        for (unsigned i = 0; i < ARRAY_SIZE(devices); ++i) {
            CFStringRef uid = device_uid(devices[i].id);
            if (devices[i].id != unplugged && CFEqual(uid, *(const CFStringRef *)qualifier))
                *ids = devices[i].id;
            CFRelease(uid);
        }
        return noErr;
    }
    if (id == kAudioObjectUnknown || id == unplugged) return kAudioHardwareBadObjectError;
    switch (addr->mSelector) {
    case kAudioObjectPropertyName:
    case kAudioDevicePropertyDeviceUID:
        *(CFStringRef *)data = device_uid(id);
        return noErr;
    case kAudioDevicePropertyStreamConfiguration:
        *(AudioBufferList *)data = (AudioBufferList){1, {{2, 0, NULL}}};
        return noErr;
    case kAudioDevicePropertyNominalSampleRate:
        *(Float64 *)data = 48000;
        return noErr;
    }
    return kAudioHardwareUnknownPropertyError;
}

OSStatus AudioObjectSetPropertyData(AudioObjectID id, const AudioObjectPropertyAddress *addr,
                                    UInt32 qualifier_size, const void *qualifier, UInt32 size,
                                    const void *data)
{
    CHECK(addr->mSelector == kAudioDevicePropertyVolumeScalar);
    ++device_writes;
    return noErr;
}

AudioComponent AudioComponentFindNext(AudioComponent after, const AudioComponentDescription *desc)
{
    static struct OpaqueAudioComponent component;
    component.sub_type = desc->componentSubType;
    return &component;
}

OSStatus AudioComponentInstanceNew(AudioComponent component, AudioComponentInstance *unit)
{
    *unit = calloc(1, sizeof(**unit));
    (*unit)->sub_type = component->sub_type;
    return noErr;
}

OSStatus AudioComponentInstanceDispose(AudioComponentInstance unit)
{
    free(unit);
    return noErr;
}

OSStatus AudioUnitSetProperty(AudioUnit unit, AudioUnitPropertyID id, AudioUnitScope scope,
                              AudioUnitElement element, const void *data, UInt32 size)
{
    if (id == kAudioOutputUnitProperty_CurrentDevice) {
        unit->device = *(const AudioDeviceID *)data;
        if (unit->device == kAudioObjectUnknown) return kAudioHardwareBadDeviceError;
    }
    return noErr;
}

/* A default output unit plays on whatever macOS has as its output now. */
OSStatus AudioUnitGetProperty(AudioUnit unit, AudioUnitPropertyID id, AudioUnitScope scope,
                              AudioUnitElement element, void *data, UInt32 *size)
{
    if (id == kAudioUnitProperty_StreamFormat) { /* asked by capture streams */
        ((AudioStreamBasicDescription *)data)->mSampleRate = 48000;
        return noErr;
    }
    CHECK(id == kAudioOutputUnitProperty_CurrentDevice);
    *(AudioDeviceID *)data = unit->sub_type == kAudioUnitSubType_DefaultOutput ? system_default : unit->device;
    return noErr;
}

/* The rest of what the driver links to. None of it is under test. */
OSStatus AudioUnitInitialize(AudioUnit unit) { return noErr; }
OSStatus AudioUnitRender(AudioUnit unit, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts,
                         UInt32 bus, UInt32 frames, AudioBufferList *data) { return noErr; }
OSStatus AudioOutputUnitStart(AudioUnit unit) { return noErr; }
OSStatus AudioOutputUnitStop(AudioUnit unit) { return noErr; }
OSStatus AudioConverterNew(const AudioStreamBasicDescription *from, const AudioStreamBasicDescription *to,
                           AudioConverterRef *converter) { return noErr; }
OSStatus AudioConverterDispose(AudioConverterRef converter) { return noErr; }
OSStatus AudioConverterFillComplexBuffer(AudioConverterRef converter, AudioConverterComplexInputDataProc proc,
                                         void *user, UInt32 *packets, AudioBufferList *data,
                                         AudioStreamPacketDescription *desc) { return noErr; }
int CoreAudio_get_capture_authorization_status(void) { return 3; }
int CoreAudio_request_capture_authorization(void) { return 3; }
NTSTATUS unix_midi_init(void *args) { return 0; }
NTSTATUS unix_midi_release(void *args) { return 0; }
NTSTATUS unix_midi_out_message(void *args) { return 0; }
NTSTATUS unix_midi_in_message(void *args) { return 0; }
NTSTATUS unix_midi_notify_wait(void *args) { return 0; }
NTSTATUS unix_wow64_midi_init(void *args) { return 0; }
NTSTATUS unix_wow64_midi_out_message(void *args) { return 0; }
NTSTATUS unix_wow64_midi_in_message(void *args) { return 0; }
NTSTATUS unix_wow64_midi_notify_wait(void *args) { return 0; }
int __cdecl __wine_dbg_output(const char *str) { return 0; }
int __cdecl __wine_dbg_header(enum __wine_debug_class cls, struct __wine_debug_channel *channel,
                              const char *function) { return -1; }
struct _TEB *WINAPI NtCurrentTeb(void) { abort(); }
NTSTATUS WINAPI NtClose(HANDLE handle) { return 0; }
NTSTATUS WINAPI NtDelayExecution(BOOLEAN alertable, const LARGE_INTEGER *delay) { return 0; }
NTSTATUS WINAPI NtSetEvent(HANDLE event, LONG *state) { return 0; }
NTSTATUS WINAPI NtWaitForSingleObject(HANDLE handle, BOOLEAN alertable, const LARGE_INTEGER *timeout) { return 0; }
NTSTATUS WINAPI NtQueryPerformanceCounter(LARGE_INTEGER *counter, LARGE_INTEGER *frequency) { return 0; }
NTSTATUS WINAPI NtQuerySystemInformation(SYSTEM_INFORMATION_CLASS what, void *data, ULONG size,
                                         ULONG *needed) { return STATUS_NOT_IMPLEMENTED; }
NTSTATUS WINAPI NtAllocateVirtualMemory(HANDLE process, PVOID *base, ULONG_PTR zero_bits, SIZE_T *size,
                                        ULONG type, ULONG protect)
{
    *base = calloc(1, *size);
    return *base ? 0 : STATUS_NO_MEMORY;
}
NTSTATUS WINAPI NtFreeVirtualMemory(HANDLE process, PVOID *base, SIZE_T *size, ULONG type)
{
    free(*base);
    return 0;
}

/* What mmdevapi does when a program first asks for audio. */
static void list_devices(void)
{
    char buffer[1024];
    struct get_endpoint_ids_params params = {.flow = eRender, .endpoints = (struct endpoint *)buffer,
                                             .size = sizeof(buffer)};
    unix_get_endpoint_ids(&params);
    CHECK(params.result == S_OK && params.num == ARRAY_SIZE(devices) - !!unplugged);
}

static struct coreaudio_stream *open_stream(const char *device, EDataFlow flow, const WAVEFORMATEX *fmt)
{
    UINT32 channels = 0;
    stream_handle stream = 0;
    struct create_stream_params params = {
        .device = device, .flow = flow, .share = AUDCLNT_SHAREMODE_SHARED, .duration = 1000000,
        .period = 100000, .fmt = fmt, .channel_count = &channels, .stream = &stream,
    };
    unix_create_stream(&params);
    if (FAILED(params.result)) return NULL;
    CHECK(channels == fmt->nChannels);
    return handle_get_stream(stream);
}

static void close_stream(struct coreaudio_stream *stream)
{
    struct release_stream_params params = {.stream = (stream_handle)(UINT_PTR)stream};
    unix_release_stream(&params);
    CHECK(params.result == S_OK);
}

static const WAVEFORMATEX stereo_float = {WAVE_FORMAT_IEEE_FLOAT, 2, 48000, 384000, 8, 32, 0};

/* The device a stream opened now plays on, then the one it plays on once
 * macOS has moved to the monitor. 0 when the stream does not open. */
static void expect_output(const char *device, AudioDeviceID now, AudioDeviceID after_switch)
{
    AudioDeviceID before = system_default;
    struct coreaudio_stream *stream = open_stream(device, eRender, &stereo_float);
    AudioDeviceID plays = 0, moved = 0;

    if (stream) {
        plays = current_stream_dev_id(stream);
        system_default = MONITOR;
        moved = current_stream_dev_id(stream);
        system_default = before;
        close_stream(stream);
    }
    if (plays == now && moved == after_switch) return;
    fprintf(stderr, "with %u as the output, a stream on \"%s\" plays on %u, then %u: expected %u, then %u\n",
            before, device, plays, moved, now, after_switch);
    exit(1);
}

static void check_default_following(void)
{
    WAVEFORMATEXTENSIBLE mix;
    struct get_mix_format_params mix_params = {.device = "headphones", .flow = eRender, .fmt = &mix};

    system_default = HEADPHONES;
    list_devices();
    expect_output("headphones", HEADPHONES, MONITOR);
    expect_output("speakers", SPEAKERS, SPEAKERS);

    /* The user picks the speakers. mmdevapi still calls the headphones the
     * default, and a stream reopened there belongs on the speakers. */
    system_default = SPEAKERS;
    expect_output("headphones", SPEAKERS, MONITOR);
    expect_output("speakers", SPEAKERS, MONITOR);
    expect_output("monitor", MONITOR, MONITOR);

    /* The headphones are gone, so their name leads to no device. */
    unplugged = HEADPHONES;
    expect_output("headphones", SPEAKERS, MONITOR);
    unix_get_mix_format(&mix_params);
    CHECK(mix_params.result == S_OK && mix.Format.nChannels == 2 && mix.Format.nSamplesPerSec == 48000);
    unplugged = MONITOR;
    expect_output("monitor", 0, 0);
    unplugged = 0;

    setenv("MACBOX_AUDIO_FOLLOW_DEFAULT", "0", 1);
    expect_output("headphones", HEADPHONES, HEADPHONES);
    unplugged = HEADPHONES;
    expect_output("headphones", 0, 0);
    unplugged = 0;
    unsetenv("MACBOX_AUDIO_FOLLOW_DEFAULT");
    puts("PASS: streams reopened on the default endpoint follow macOS");
}

static void set_levels(struct coreaudio_stream *stream, float master, const float *session,
                        const float *channels)
{
    struct set_volumes_params params = {(stream_handle)(UINT_PTR)stream, master, channels, session};
    unix_set_volumes(&params);
}

/* Write frames to the stream the way a client does, let CoreAudio pull them,
 * and compare what it was given. */
static void expect_render(struct coreaudio_stream *stream, UINT32 frames, const void *samples,
                          const void *expected)
{
    const UINT32 bytes = frames * stream->fmt->nBlockAlign;
    BYTE *buffer = NULL, output[256];
    AudioBufferList list = {1, {{stream->fmt->nChannels, sizeof(output), output}}};
    struct get_render_buffer_params get = {.stream = (stream_handle)(UINT_PTR)stream, .frames = frames,
                                           .data = &buffer};
    struct release_render_buffer_params release = {.stream = get.stream, .written_frames = frames};
    struct start_params start = {.stream = get.stream};
    struct stop_params stop = {.stream = get.stream};

    CHECK(bytes <= sizeof(output));
    unix_get_render_buffer(&get);
    CHECK(get.result == S_OK);
    memcpy(buffer, samples, bytes);
    unix_release_render_buffer(&release);
    CHECK(release.result == S_OK);
    unix_start(&start);
    memset(output, 0xa5, sizeof(output));
    CHECK(ca_render_cb(stream, NULL, NULL, 0, frames, &list) == noErr);
    unix_stop(&stop);
    for (UINT32 i = 0; i < sizeof(output); ++i) {
        BYTE want = i < bytes ? ((const BYTE *)expected)[i] : 0xa5;
        if (output[i] == want) continue;
        fprintf(stderr, "format %u, %u bits, %u channels, byte %u: played %02x, expected %02x\n",
                stream->fmt->wFormatTag, stream->fmt->wBitsPerSample, stream->fmt->nChannels, i, output[i],
                want);
        exit(1);
    }
}

/* Two stereo frames at 0.5 on the left and 0.125 on the right, then muted,
 * then back at full volume. */
static void check_format(WORD tag, WORD bits, const void *samples, const void *quieter, BYTE silence)
{
    const WAVEFORMATEX fmt = {tag, 2, 48000, 48000 * 2 * bits / 8, 2 * bits / 8, bits, 0};
    const float full[] = {1, 1}, half_right[] = {1, 0.5f};
    struct coreaudio_stream *stream = open_stream("speakers", eRender, &fmt);
    BYTE silent[16];

    CHECK(stream);
    memset(silent, silence, sizeof(silent));
    expect_render(stream, 1, samples, samples); /* No volume was ever set. */
    set_levels(stream, 0.5f, half_right, half_right);
    /* Until a pair of frames has straddled the end of the ring of 4800. */
    for (unsigned i = 0; i < 2401; ++i) expect_render(stream, 2, samples, quieter);
    expect_render(stream, 2, silent, silent);
    set_levels(stream, 0, full, full);
    expect_render(stream, 2, samples, silent);
    set_levels(stream, 1, full, full);
    expect_render(stream, 2, samples, samples);
    close_stream(stream);
}

static void check_volumes(void)
{
    static const WAVEFORMATEXTENSIBLE surround = {
        {WAVE_FORMAT_EXTENSIBLE, 6, 48000, 1152000, 24, 32, sizeof(surround) - sizeof(surround.Format)},
        {32}, KSAUDIO_SPEAKER_5POINT1,
        {3, 0, 0x10, {0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71}}}; /* KSDATAFORMAT_SUBTYPE_IEEE_FLOAT */
    const float full[] = {1, 1, 1, 1, 1, 1}, samples[] = {-0.0f, 1, -1, 2, NAN, INFINITY};
    struct coreaudio_stream *stream, *other;

    system_default = SPEAKERS;
    check_format(WAVE_FORMAT_PCM, 8, (BYTE[]){0, 255, 255, 0}, (BYTE[]){64, 143, 191, 112}, 128);
    check_format(WAVE_FORMAT_PCM, 16, (INT16[]){-32768, 32767, -3, -9}, (INT16[]){-16384, 4095, -1, -1}, 0);
    check_format(WAVE_FORMAT_PCM, 24, (BYTE[]){0, 0, 0x80, 0xff, 0xff, 0x7f, 0xfd, 0xff, 0xff, 0, 0, 0x80},
                 (BYTE[]){0, 0, 0xc0, 0xff, 0xff, 0x0f, 0xff, 0xff, 0xff, 0, 0, 0xf0}, 0);
    check_format(WAVE_FORMAT_PCM, 32, (INT32[]){INT32_MIN, INT32_MAX, INT32_MAX, INT32_MIN},
                 (INT32[]){-1073741824, 268435455, 1073741823, -268435456}, 0);
    check_format(WAVE_FORMAT_IEEE_FLOAT, 32, (float[]){-1, 1, 0.5f, -0.5f},
                 (float[]){-0.5f, 0.125f, 0.25f, -0.0625f}, 0);
    check_format(WAVE_FORMAT_ALAW, 8, (BYTE[]){1, 2, 3, 4}, (BYTE[]){1, 2, 3, 4}, 0xd5);
    check_format(WAVE_FORMAT_MULAW, 8, (BYTE[]){1, 2, 3, 4}, (BYTE[]){1, 2, 3, 4}, 0xff);

    /* Each channel and each stream has its own volume, and one at 1 keeps
     * every bit. No volume makes a sample louder. */
    stream = open_stream("speakers", eRender, &surround.Format);
    other = open_stream("speakers", eRender, &surround.Format);
    set_levels(other, 0, full, full);
    set_levels(stream, 1, (float[]){1, 0.5f, 1, 0.5f, 0, 1}, (float[]){1, 1, 0.25f, 0.25f, 1, 0});
    expect_render(stream, 1, samples, (float[]){-0.0f, 0.5f, -0.25f, 0.25f, 0, 0});
    expect_render(other, 1, samples, (float[6]){0});
    set_levels(stream, 0.5f, (float[]){4, -1, NAN, INFINITY, 1, 2}, full);
    expect_render(stream, 1, full, (float[]){1, 0, 0, 1, 0.5f, 1});
    close_stream(other);
    CHECK(!device_writes);

    /* As before: one write for the device and one for each channel. */
    setenv("MACBOX_AUDIO_LOCAL_GAIN", "0", 1);
    set_levels(stream, 1, full, full);
    CHECK(device_writes == 7);
    close_stream(stream);
    stream = open_stream("speakers", eRender, &surround.Format);
    set_levels(stream, 0.5f, full, full);
    CHECK(device_writes == 14);
    expect_render(stream, 1, samples, samples);
    close_stream(stream);
    unsetenv("MACBOX_AUDIO_LOCAL_GAIN");

    /* A microphone's level is still the device's. */
    device_writes = 0;
    stream = open_stream("speakers", eCapture, &stereo_float);
    set_levels(stream, 0.5f, full, full);
    CHECK(device_writes == 3);
    close_stream(stream);
    puts("PASS: volumes change the stream's samples, not the output device");
}

int main(void)
{
    check_default_following();
    check_volumes();
    return 0;
}
PROBE

clang -arch x86_64 -O2 -Wall -Werror -Wno-unused-function -fno-strict-aliasing -D__WINESRC__ \
    -DWINE_UNIX_LIB -I"$tmp/sources/wine/dlls/winecoreaudio.drv" -I"$generated" \
    -I"$wine/include" "$tmp/probe.c" -framework CoreFoundation -o "$tmp/probe"
"$tmp/probe"
