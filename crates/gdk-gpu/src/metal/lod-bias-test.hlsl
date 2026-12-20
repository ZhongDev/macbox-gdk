// Samplers with a mip LOD bias (src/descriptor/metal.rs tests): the R32 float texture in heap slot
// ud.x, whose level n holds n, read four ways at p.x texture widths a pixel: by the pixel's own
// derivatives, with p.y added to them, with gradients of p.z, and at level p.w. ps_heap takes the
// sampler in sampler heap slot ud.y, ps_static the root signature's static one.
cbuffer U : register(b0) { uint4 ud; float4 p; };
SamplerState fixed_sampler : register(s0);

float4 reads(SamplerState s, float2 position)
{
    Texture2D<float> tex = ResourceDescriptorHeap[ud.x];
    float2 uv = position * p.x;
    return float4(tex.Sample(s, uv), tex.SampleBias(s, uv, p.y),
                  tex.SampleGrad(s, uv, float2(p.z, 0), float2(0, p.z)), tex.SampleLevel(s, uv, p.w));
}

float4 ps_heap(float4 position : SV_Position) : SV_Target0
{
    SamplerState s = SamplerDescriptorHeap[ud.y];
    return reads(s, position.xy);
}

float4 ps_static(float4 position : SV_Position) : SV_Target0
{
    return reads(fixed_sampler, position.xy);
}
