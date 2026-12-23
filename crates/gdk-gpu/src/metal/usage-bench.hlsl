// Programs for crates/gdk-gpu/src/usage_bench.rs: instanced triangles spread
// over the target, their colour smooth or noise, and a compute pass that reads
// a texture through the view heap, four places a pixel. Built with no root
// signature: the benchmark gives them theirs.
cbuffer UserData : register(b0, space0) {
    uint first;    // the first triangle's number
    float reach;   // how far its corners lie from its middle, in clip space
    float noise;   // how much of the colour is noise
    uint slot;     // the texture's heap slot
    uint2 size;    // and its size
    uint2 unused;
};
RWByteAddressBuffer sums : register(u0, space0);

uint hash(uint x)
{
    x = (x ^ (x >> 16)) * 0x45d9f3b;
    x = (x ^ (x >> 16)) * 0x45d9f3b;
    return x ^ (x >> 16);
}

float unit(uint x)
{
    return (hash(x) & 0xffff) / 65535.0;
}

struct V { float4 position : SV_Position; nointerpolation float4 colour : COLOUR; };

V vs_main(uint id : SV_VertexID, uint instance : SV_InstanceID)
{
    uint n = first + instance, seed = n * 16;
    float2 middle = float2(unit(seed), unit(seed + 1)) * 2 - 1;
    float2 corner = float2(unit(seed + 2 + id), unit(seed + 5 + id)) * 2 - 1;
    float z = unit(seed + 8) * 0.8 + 0.1 + (unit(seed + 9 + id) - 0.5) * 0.1;
    V v;
    v.position = float4(middle + corner * reach, z, 1);
    if (n == 0) // the ground: all of the target
        v.position = float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0.95, 1);
    v.colour = float4(unit(seed + 12), unit(seed + 13), unit(seed + 14), 0.7);
    return v;
}

float4 ps_main(V v) : SV_Target0
{
    uint2 p = (uint2)v.position.xy;
    float3 smooth = v.colour.rgb * (0.6 + 0.4 * sin(v.position.x * 0.01) * cos(v.position.y * 0.013));
    uint seed = p.x + p.y * 8192;
    float3 grain = float3(unit(seed), unit(seed + 0x4000000), unit(seed + 0x8000000));
    return float4(lerp(smooth, grain, noise), v.colour.a);
}

[numthreads(8, 8, 1)]
void cs_main(uint2 p : SV_DispatchThreadID, uint2 group : SV_GroupID)
{
    Texture2D<float4> from = ResourceDescriptorHeap[slot];
    static const int2 at[4] = { int2(0, 0), int2(5, 3), int2(-7, 11), int2(13, -9) };
    // The bits, so that the sum is the same in whatever order it is made.
    uint sum = 0;
    for (uint k = 0; k < 4; k++) {
        uint4 texel = asuint(from.Load(int3(clamp((int2)p + at[k], 0, (int2)size - 1), 0)));
        sum += (texel.x + texel.y * 3 + texel.z * 5) * (2 * k + 1);
    }
    uint all = WaveActiveSum(sum), was;
    if (WaveIsFirstLane())
        sums.InterlockedAdd((group.x + group.y * 1024) % 4096 * 4, all, was);
}
