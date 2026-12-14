// Image atomics through the heap (src/metal/tests/image_atomics.rs), as
// translated shaders run them (native Metal texture atomics): 4096 threads
// on a 16x5 RWTexture2D<uint> (heap slot ud.x), thread id on texel x = id % 16
// of each row: row 0 InterlockedAdd 1 (256 each), row 1 InterlockedMax id
// (4080 + x), row 2 InterlockedMin id from 0xffffffff (x), row 3
// InterlockedCompareExchange 0 -> id + 1 (one thread of the texel's wins),
// row 4 InterlockedOr 1 << (id / 16 % 32) (every bit).
cbuffer U : register(b0) { uint4 ud; };
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID)
{
    RWTexture2D<uint> t = ResourceDescriptorHeap[ud.x];
    uint x = id % 16;
    uint was;
    InterlockedAdd(t[uint2(x, 0)], 1);
    InterlockedMax(t[uint2(x, 1)], id);
    InterlockedMin(t[uint2(x, 2)], id);
    InterlockedCompareExchange(t[uint2(x, 3)], 0, id + 1, was);
    InterlockedOr(t[uint2(x, 4)], 1u << (id / 16 % 32));
}
