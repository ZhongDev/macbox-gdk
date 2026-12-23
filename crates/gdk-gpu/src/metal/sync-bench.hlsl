// Work of a chosen length for crates/gdk-gpu/src/sync_bench.rs, reading and
// writing title memory through the page table as translated shaders do (see
// pages-test.hlsl): thread i reads a dword at (ud.y:ud.x) + 4i, turns it
// `iters` times (`slow` in the first group), and writes it at
// (ud.w:ud.z) + 4i. VARIANT makes the programs differ, so that each is a
// pipeline of its own. Built with no root signature: the test gives it ours.
#ifndef VARIANT
#define VARIANT 0
#endif
cbuffer UserData : register(b0, space0) { uint4 ud; uint iters; uint slow; uint2 unused; };
ByteAddressBuffer page_table : register(t0, space2);

uint2 entry_of(uint lo, uint hi)
{
    bool inside = hi < 256;
    uint l1 = inside ? (hi << 4) | (lo >> 28) : 0;
    uint block = inside ? page_table.Load(l1 * 4) : 0;
    uint entry = (block << 12) | ((lo >> 16) & 0xfff);
    return page_table.Load2(4096 * 4 + entry * 8);
}

[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID, uint g : SV_GroupID)
{
    uint lo = ud.x + (i & 0x3fff) * 4;
    uint2 from = entry_of(lo, ud.y);
    ByteAddressBuffer source = ResourceDescriptorHeap[from.x];
    uint v = source.Load(lo - from.y) + VARIANT * 77;
    uint n = g == 0 ? slow : iters;
    for (uint k = 0; k < n; k++)
        v = v * (1664525 + 2 * VARIANT) + (v >> 7) + 1013904223;
    uint out_lo = ud.z + (i & 0x3fff) * 4;
    uint2 to = entry_of(out_lo, ud.w);
    RWByteAddressBuffer target = ResourceDescriptorHeap[to.x + 1];
    target.Store(out_lo - to.y, v);
}
