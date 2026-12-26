// Programs for crates/gdk-gpu/src/conservative_bench.rs: triangles from a
// buffer of corners, and a pixel program without targets that notes which
// pixels (the cells of a grid) each of them got. Built with no root signature:
// the tests give them theirs. The registers are those of a translated program
// whose root constants are the title's root parameter 0 and whose root views
// are 1 and 2.
cbuffer UserData : register(b0, space0) {
    uint width;    // cells in a row
    uint words;    // dwords of marks a triangle has
    uint shapes;   // triangles in an instance
    uint unused;
};
ByteAddressBuffer corners : register(t1, space1);
RWByteAddressBuffer marks : register(u2, space1);

struct V { float4 position : SV_Position; nointerpolation uint shape : SHAPE; };

V vs_main(uint id : SV_VertexID, uint instance : SV_InstanceID)
{
    V v;
    id += instance * shapes * 3;
    v.position = asfloat(corners.Load4(id * 16));
    v.shape = id / 3;
    return v;
}

// Translated programs are given barycentrics they do not read.
void ps_main(V v, float3 unread : SV_Barycentrics)
{
    uint2 p = (uint2)v.position.xy;
    uint cell = p.x + p.y * width;
    marks.InterlockedOr((v.shape * words + cell / 32) * 4, 1u << (cell % 32));
}

// As ps_main, after some thirty operations on the pixel, whose result is
// never the one value that would change the mark.
void ps_heavy(V v, float3 unread : SV_Barycentrics)
{
    uint2 p = (uint2)v.position.xy;
    float4 x = float4(v.position.xy, v.shape, 1);
    for (uint i = 0; i < 10; i++)
        x = sqrt(x * x.yzwx + 1) - 0.5 * x.wxyz;
    uint cell = p.x + p.y * width;
    marks.InterlockedOr((v.shape * words + cell / 32) * 4, asuint(x.x) == 0x7f812345 ? 0 : 1u << (cell % 32));
}

// One the stand-in cannot take: its depth is the triangle's own.
void ps_depth(V v)
{
    marks.InterlockedAdd(0, (uint)(v.position.z * 8) + v.shape);
}
