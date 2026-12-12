// Heap samplers (src/descriptor/metal.rs tests): thread i samples the R32 float texture in
// heap slot ud.x at its centre, through sampler heap slot ud.y + i / 4 at LOD lods[i % 4],
// and stores the value to the raw UAV in heap slot ud.z at 4i.
cbuffer U : register(b0) { uint4 ud; float4 lods; };
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID)
{
    Texture2D<float> tex = ResourceDescriptorHeap[ud.x];
    SamplerState s = SamplerDescriptorHeap[ud.y + i / 4];
    RWByteAddressBuffer out_buf = ResourceDescriptorHeap[ud.z];
    out_buf.Store(i * 4, asuint(tex.SampleLevel(s, float2(0.5, 0.5), lods[i % 4])));
}
