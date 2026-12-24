//! Conservative rasterization on hosts without it (Apple GPUs): a pixel is
//! drawn when the triangle touches any of it, not only its centre. A
//! geometry shader made for the vertex shader ([`conservative_gs`]) emits,
//! in place of each triangle, the shape whose inside is the centres of the
//! pixels the triangle touches: the triangle's edges moved outwards by half
//! a pixel (as far as a pixel's corner reaches in the edge's direction), cut
//! at the triangle's bounds grown by half a pixel. It is a rectangle over
//! the bounds, with the three edges as clip distances, and the exact answer
//! unless the near or far plane cuts the triangle: then the bounds are those
//! of the part that is left, and hold some pixels past the cut.
//!
//! The rectangle has neither the triangle's depth nor its interpolated
//! attributes, so it stands in for it only where the pixel shader reads
//! none ([`same_over_a_box`]) and nothing tests depth. The size of a pixel
//! comes with each draw ([`conservative_constants`]).

use super::bitcode::{Attr, Bin, Term, V, pred};
use super::container::SigElement;
use super::shader::Shader;
use crate::ShaderError;
use crate::dxbc::{Container, FourCC, u32_at};

/// Which triangles the rasterizer leaves out. The geometry shader does it,
/// as the shapes it emits all turn the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cull {
    None,
    Front,
    Back,
}

/// How much further than half a pixel the shape reaches, in half pixels:
/// 1/128 of a pixel, more than the rasterizer's grid (1/256) can take away.
const SLACK: f32 = 1.0 / 64.0;
/// What a coordinate may be off by in 32-bit floats, in parts of it.
const ROUNDING: f32 = 1.0 / (1 << 21) as f32;

/// The root constants of [`conservative_gs`] (`b0` in
/// [`super::USER_DATA_SPACE`]) for a viewport of this size: half a pixel in
/// clip space, along x and y.
pub fn conservative_constants(width: f32, height: f32) -> [u32; 4] {
    let half = |size: f32| ((1.0 + SLACK) / size.max(1.0)).to_bits();
    [half(width), half(height), 0, 0]
}

/// Arithmetic on 32-bit floats in the entry block.
struct Floats {
    s: Shader,
    b: usize,
}

impl Floats {
    fn k(&mut self, v: f32) -> V {
        self.s.m.f32(v.to_bits())
    }
    fn add(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::Add, x, y)
    }
    fn sub(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::Sub, x, y)
    }
    fn mul(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::Mul, x, y)
    }
    fn div(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::SDiv, x, y)
    }
    fn max(&mut self, x: V, y: V) -> V {
        self.s.op(self.b, "binary.f32", Attr::ReadNone, self.s.t.f32, 35, &[x, y])
    }
    fn min(&mut self, x: V, y: V) -> V {
        self.s.op(self.b, "binary.f32", Attr::ReadNone, self.s.t.f32, 36, &[x, y])
    }
    fn abs(&mut self, x: V) -> V {
        self.s.op(self.b, "unary.f32", Attr::ReadNone, self.s.t.f32, 6, &[x])
    }
    fn is(&mut self, x: V, pred: u8, y: V) -> V {
        self.s.m.cmp(self.b, pred, x, y)
    }
    fn and(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::And, x, y)
    }
    fn or(&mut self, x: V, y: V) -> V {
        self.s.m.bin(self.b, Bin::Or, x, y)
    }
    fn pick(&mut self, when: V, x: V, y: V) -> V {
        self.s.m.select(self.b, when, x, y)
    }
    fn picks<const N: usize>(&mut self, when: V, x: [V; N], y: [V; N]) -> [V; N] {
        std::array::from_fn(|i| self.pick(when, x[i], y[i]))
    }
    /// x + (y - x) * t
    fn between(&mut self, x: V, y: V, t: V) -> V {
        let d = self.sub(y, x);
        let d = self.mul(d, t);
        self.add(x, d)
    }
}

/// A corner: x, y, z, w before the division.
type Corner = [V; 4];

/// A side of the triangle on the screen: a point of it, its direction, and
/// whether the camera sees any of it.
struct Side {
    at: [V; 2],
    along: [V; 2],
    seen: Option<V>,
}

/// The geometry shader that draws the triangles of the vertex shader
/// container `vs` conservatively. `cull` with `ccw` (counter-clockwise
/// triangles are front faces) and `depth_clip` are the rasterizer state's;
/// it draws with culling off. Its other outputs keep the first corner's
/// value.
pub fn conservative_gs(vs: &[u8], cull: Cull, ccw: bool, depth_clip: bool) -> Result<Vec<u8>, ShaderError> {
    let c = Container::parse(vs)?;
    let part = c.part(FourCC::OSG1).ok_or(ShaderError::Malformed("a vertex shader without outputs"))?;
    let mut elements = super::signature(part.data)?;
    elements.retain(|e| e.row.is_some());
    for e in &mut elements {
        e.usage = (1 << e.cols) - 1;
    }
    let refuse = |what| ShaderError::Unsupported { offset: 0, what };
    // Clip and cull distances are not flat, and another viewport has pixels
    // of another size.
    if elements.iter().any(|e| matches!(e.kind, 5..=7)) {
        return Err(refuse("clip distances or a viewport index under conservative rasterization"));
    }
    let position = elements
        .iter()
        .position(|e| e.kind == 3 && e.cols == 4 && e.comp == 9)
        .ok_or(ShaderError::Malformed("a vertex shader without a whole position"))?;
    let row = elements.iter().filter_map(|e| e.row).max().map_or(0, |r| r + 1);
    if row > 31 {
        return Err(refuse("no output row left for conservative rasterization's clip distances"));
    }

    let mut s = Shader::new(false);
    s.gs = Some(4);
    s.user_data = 2;
    let b = s.entry;
    let h = s.user_data_handle();
    let row0 = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row0]);
    let half = [0, 1].map(|i| {
        let v = s.m.extract(b, r, i);
        s.m.cast(b, super::bitcode::Cast::Bitcast, v, s.t.f32)
    });
    let load = |s: &mut Shader, id: usize, float: bool, col: u8, k: u32| {
        let (ty, suffix) = if float { (s.t.f32, ".f32") } else { (s.t.i32, ".i32") };
        let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), s.m.i32(k)];
        s.op(b, &format!("loadInput{suffix}"), Attr::ReadNone, ty, 4, &args)
    };
    let corners: [Corner; 3] = [0, 1, 2].map(|k| [0, 1, 2, 3].map(|col| load(&mut s, position, true, col, k)));
    let flat: Vec<Vec<V>> = (elements.iter().enumerate())
        .map(|(id, e)| if id == position { Vec::new() } else { (0..e.cols).map(|col| load(&mut s, id, e.comp == 9, col, 0)).collect() })
        .collect();

    let mut f = Floats { s, b };
    let (zero, one, tiny, rounding) = (f.k(0.0), f.k(1.0), f.k(1e-30), f.k(ROUNDING));
    // The corner furthest in front of the camera first (`a`), the turning
    // kept: what is drawn is seen from there, so no corner behind the
    // camera is ever divided by.
    let [w0, w1, w2] = corners.map(|c| c[3]);
    let (x, y) = (f.is(w1, pred::OGT, w0), f.is(w1, pred::OGE, w2));
    let first1 = f.and(x, y);
    let (x, y) = (f.is(w2, pred::OGT, w0), f.is(w2, pred::OGT, w1));
    let first2 = f.and(x, y);
    let turned = |f: &mut Floats, [k0, k1, k2]: [usize; 3]| {
        let other = f.picks(first2, corners[k2], corners[k0]);
        f.picks(first1, corners[k1], other)
    };
    let (a, p, q) = (turned(&mut f, [0, 1, 2]), turned(&mut f, [1, 2, 0]), turned(&mut f, [2, 0, 1]));
    // As good as in the camera's plane: nearer than this is not drawn.
    let k = f.k(1.0 / (1 << 20) as f32);
    let nearest = f.mul(a[3], k);
    let nearest = f.max(nearest, tiny);

    // Where a corner is on the screen, and the way from it to another one,
    // which holds for one behind the camera too.
    let on_screen = |f: &mut Floats, c: Corner| {
        let w = f.max(c[3], tiny);
        [f.div(c[0], w), f.div(c[1], w)]
    };
    let to = |f: &mut Floats, at: [V; 2], c: Corner| {
        [0, 1].map(|i| {
            let x = f.mul(at[i], c[3]);
            f.sub(c[i], x)
        })
    };
    let back = |f: &mut Floats, d: [V; 2]| d.map(|x| f.sub(zero, x));
    let at = on_screen(&mut f, a);
    let (to_p, to_q) = (to(&mut f, at, p), to(&mut f, at, q));
    let p_first = f.is(p[3], pred::OGE, q[3]);
    let (n, o) = (f.picks(p_first, p, q), f.picks(p_first, q, p));
    let n_at = on_screen(&mut f, n);
    let n_to = to(&mut f, n_at, o);
    let n_back = back(&mut f, n_to);
    let sides = [
        Side { at, along: to_p, seen: None },
        Side { at: n_at, along: f.picks(p_first, n_to, n_back), seen: Some(f.is(n[3], pred::OGT, nearest)) },
        Side { at, along: back(&mut f, to_q), seen: None },
    ];
    // Above zero counter-clockwise, y up.
    let (x, y) = (f.mul(to_p[0], to_q[1]), f.mul(to_p[1], to_q[0]));
    let turning = f.sub(x, y);

    // The bounds of what the planes leave of the triangle: all its corners
    // lie on the triangle's sides.
    let (far, near) = (f.k(1e9), f.k(-1e9));
    let (mut low, mut high) = ([far; 2], [near; 2]);
    for (i, j) in [(a, p), (p, q), (q, a)] {
        let mut planes = vec![[i, j].map(|c| f.sub(c[3], nearest))];
        if depth_clip {
            planes.push([i[2], j[2]]);
            planes.push([i, j].map(|c| f.sub(c[3], c[2])));
        }
        // The part of the side from `from` to `until` is inside them all.
        let (mut from, mut until, mut inside) = (zero, one, None);
        for [di, dj] in planes {
            let d = f.sub(di, dj);
            let t = f.div(di, d);
            let (x, y) = (f.max(from, t), f.min(until, t));
            let (i_out, j_out) = (f.is(di, pred::OLT, zero), f.is(dj, pred::OLT, zero));
            from = f.pick(i_out, x, from);
            until = f.pick(j_out, y, until);
            let (x, y) = (f.is(di, pred::OGE, zero), f.is(dj, pred::OGE, zero));
            let x = f.or(x, y);
            inside = Some(inside.map_or(x, |y| f.and(x, y)));
        }
        let x = f.is(from, pred::OLE, until);
        let inside = f.and(x, inside.expect("a plane"));
        let whole = f.is(until, pred::OGE, one);
        for (t, end) in [(from, None), (until, Some(j))] {
            let w = f.between(i[3], j[3], t);
            let w = end.map_or(w, |j| f.pick(whole, j[3], w));
            let w = f.max(w, nearest);
            for axis in 0..2 {
                let x = f.between(i[axis], j[axis], t);
                let x = end.map_or(x, |j| f.pick(whole, j[axis], x));
                let x = f.div(x, w);
                let (y, z) = (f.abs(i[axis]), f.abs(j[axis]));
                let y = f.max(y, z);
                let y = f.div(y, w);
                let off = f.mul(y, rounding);
                let (lo, hi) = (f.sub(x, off), f.add(x, off));
                let (lo, hi) = (f.pick(inside, lo, far), f.pick(inside, hi, near));
                low[axis] = f.min(low[axis], lo);
                high[axis] = f.max(high[axis], hi);
            }
        }
    }
    let mut drawn = f.is(low[0], pred::OLE, high[0]);
    // A triangle without an area counts as a back face.
    let shown = match (cull, ccw) {
        (Cull::None, _) => None,
        (Cull::Back, true) => Some(pred::OGT),
        (Cull::Back, false) => Some(pred::OLT),
        (Cull::Front, true) => Some(pred::OLE),
        (Cull::Front, false) => Some(pred::OGE),
    };
    if let Some(shown) = shown {
        let x = f.is(turning, shown, zero);
        drawn = f.and(drawn, x);
    }
    // Half a pixel wider, and not far past the target's edges, where the
    // clip distances would lose precision.
    for axis in 0..2 {
        let (lo, hi) = (f.sub(low[axis], half[axis]), f.add(high[axis], half[axis]));
        let x = f.add(half[axis], half[axis]);
        let most = f.add(one, x);
        let least = f.sub(zero, most);
        low[axis] = f.max(lo, least);
        high[axis] = f.min(hi, most);
    }
    let left = f.is(turning, pred::OGE, zero);
    let minus = f.k(-1.0);
    let inwards = f.pick(left, one, minus);
    // How far inside each moved side the rectangle's corners are, in parts
    // of the way it was moved.
    let places = [[low[0], low[1]], [high[0], low[1]], [low[0], high[1]], [high[0], high[1]]];
    let mut distances = [[one; 3]; 4];
    for (n, side) in sides.iter().enumerate() {
        let moved = [0, 1].map(|axis| {
            let x = f.abs(side.at[axis]);
            let x = f.mul(x, rounding);
            let x = f.add(half[axis], x);
            let y = f.abs(side.along[1 - axis]);
            f.mul(x, y)
        });
        let moved = f.add(moved[0], moved[1]);
        // A side of no length bounds nothing.
        let mut counts = f.is(moved, pred::OGT, zero);
        if let Some(seen) = side.seen {
            counts = f.and(counts, seen);
        }
        for (place, distance) in places.iter().zip(&mut distances) {
            let (x, y) = (f.sub(place[0], side.at[0]), f.sub(place[1], side.at[1]));
            let (x, y) = (f.mul(side.along[1], x), f.mul(side.along[0], y));
            let x = f.sub(y, x);
            let x = f.mul(x, inwards);
            let x = f.div(x, moved);
            let x = f.add(x, one);
            distance[n] = f.pick(counts, x, one);
        }
    }
    let middle = f.k(0.5);
    let mut s = f.s;
    let (emit, end) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(b, Term::CondBr(drawn, emit, end));
    for (place, distance) in places.iter().zip(&distances) {
        let store = |s: &mut Shader, id: usize, float: bool, values: &[V]| {
            let suffix = if float { ".f32" } else { ".i32" };
            for (col, &v) in values.iter().enumerate() {
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col as u8), v];
                s.op(emit, &format!("storeOutput{suffix}"), Attr::NoUnwind, s.t.void, 5, &args);
            }
        };
        for (id, e) in elements.iter().enumerate() {
            if id == position {
                store(&mut s, id, true, &[place[0], place[1], middle, one]);
            } else {
                store(&mut s, id, e.comp == 9, &flat[id]);
            }
        }
        store(&mut s, elements.len(), true, distance);
        let stream = [s.m.i8(0)];
        s.op(emit, "emitStream", Attr::NoUnwind, s.t.void, 97, &stream);
    }
    let stream = [s.m.i8(0)];
    s.op(emit, "cutStream", Attr::NoUnwind, s.t.void, 98, &stream);
    s.m.terminate(emit, Term::Br(end));
    s.m.terminate(end, Term::Ret);
    s.inputs = elements.clone();
    s.outputs = elements;
    s.outputs.push(SigElement {
        name: "SV_ClipDistance".into(),
        index: 0,
        kind: 6,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 3,
        usage: 7,
        half: false,
    });
    Ok(s.finish())
}

/// Why the pixel shader container `ps` could give another result over
/// [`conservative_gs`]'s rectangles than over the triangles; `None` if it
/// cannot: all it reads is flat (`nointerpolation`) attributes and where
/// its pixel is.
pub fn same_over_a_box(ps: &[u8]) -> Option<&'static str> {
    const UNREADABLE: &str = "pixel inputs that cannot be read";
    let Ok(c) = Container::parse(ps) else { return Some(UNREADABLE) };
    let Some(part) = c.part(FourCC::ISG1) else { return Some(UNREADABLE) };
    let (Ok(inputs), Some(modes)) = (super::signature(part.data), c.part(FourCC::PSV0).and_then(|p| modes(p.data))) else {
        return Some(UNREADABLE);
    };
    let first = u32_at(part.data, 4).unwrap_or(0) as usize;
    for (i, e) in inputs.iter().enumerate() {
        // The channels it reads.
        let Some(&read) = part.data.get(first + 32 * i + 25) else { return Some(UNREADABLE) };
        let mode = || modes.iter().find(|m| m.at == (e.kind, e.row, e.col)).map(|m| m.mode);
        match e.kind {
            _ if read == 0 => {}
            3 if read & 0b1100 == 0 => {}
            3 => return Some("a pixel program that reads its depth"),
            0 if mode() == Some(1) => {}
            0 => return Some("interpolated pixel inputs"),
            _ => return Some("pixel inputs of the triangle itself"),
        }
    }
    None
}

/// An input a `PSV0` part lists: where it is, and its interpolation mode.
struct Mode {
    /// DXIL semantic kind, row, first column.
    at: (u8, Option<u32>, u8),
    mode: u8,
}

/// The inputs `d`, a `PSV0` part, lists.
fn modes(d: &[u8]) -> Option<Vec<Mode>> {
    let word = |at: usize| u32_at(d, at).ok().map(|w| w as usize);
    let inputs = usize::from(*d.get(4 + 28)?);
    // The runtime info, the resources, the names and the semantic indices,
    // each after its size.
    let mut at = 4 + word(0)?;
    let resources = word(at)?;
    at += 4;
    if resources > 0 {
        at += 4 + resources.checked_mul(word(at)?)?;
    }
    at += 4 + word(at)?;
    at += 4 + word(at)?.checked_mul(4)?;
    if inputs == 0 {
        return Some(Vec::new());
    }
    let size = word(at)?;
    at += 4;
    (0..inputs)
        .map(|i| {
            let e = d.get(at + i * size..)?.get(..14)?;
            // Columns in bits 0-3, the first in 4-5, 6: it has a register.
            let row = (e[10] & 0x40 != 0).then_some(u32::from(e[9]));
            Some(Mode { at: (e[11], row, e[10] >> 4 & 3), mode: e[13] })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::quad_mask_ps;
    use super::*;

    fn element(name: &str, kind: u8, comp: u8, interp: u8, row: u32, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col: 0,
            cols: 4,
            usage,
            half: false,
        }
    }

    /// A shader that only declares these inputs and outputs.
    fn declares(pixel: bool, inputs: Vec<SigElement>, outputs: Vec<SigElement>) -> Vec<u8> {
        let mut s = Shader::new(pixel);
        s.inputs = inputs;
        s.outputs = outputs;
        let entry = s.entry;
        s.m.terminate(entry, Term::Ret);
        s.finish()
    }

    fn position() -> SigElement {
        element("SV_Position", 3, 9, 4, 0, 0b1111)
    }

    #[test]
    fn the_geometry_shader_adds_three_clip_distances_after_the_outputs() {
        let vs = declares(false, Vec::new(), vec![position(), element("SHAPE", 0, 5, 1, 1, 0b1111)]);
        for (cull, ccw, clip) in [(Cull::None, false, true), (Cull::Front, true, true), (Cull::Back, false, false)] {
            let gs = conservative_gs(&vs, cull, ccw, clip).unwrap();
            let c = Container::parse(&gs).unwrap();
            let inputs = super::super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
            let outputs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            let of = |e: &[SigElement]| e.iter().map(|e| (e.kind, e.row, e.cols)).collect::<Vec<_>>();
            assert_eq!(of(&inputs), [(3, Some(0), 4), (0, Some(1), 4)]);
            assert_eq!(of(&outputs), [(3, Some(0), 4), (0, Some(1), 4), (6, Some(2), 3)]);
            // dxil.dll, where there is one, checks the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::super::validator::Validator::load(super::super::validator::Validator::default_path().as_deref()) {
                v.validate(&mut gs.clone()).unwrap();
            }
        }
    }

    #[test]
    fn vertex_shaders_it_cannot_stand_in_for_are_refused() {
        for (name, kind, comp) in [("SV_ViewportArrayIndex", 5, 5), ("SV_ClipDistance", 6, 9), ("SV_CullDistance", 7, 9)] {
            let vs = declares(false, Vec::new(), vec![position(), element(name, kind, comp, 1, 1, 0b1111)]);
            assert!(conservative_gs(&vs, Cull::None, false, true).is_err(), "{name}");
        }
        let vs = declares(false, Vec::new(), vec![element("SHAPE", 0, 5, 1, 0, 0b1111)]);
        assert!(conservative_gs(&vs, Cull::None, false, true).is_err(), "no position");
        let vs = declares(false, Vec::new(), vec![position(), element("SHAPE", 0, 5, 1, 31, 0b1111)]);
        assert!(conservative_gs(&vs, Cull::None, false, true).is_err(), "no row left");
        assert!(conservative_gs(b"", Cull::None, false, true).is_err());
    }

    #[test]
    fn pixel_shaders_of_flat_inputs_and_their_pixel_run_the_same_over_a_box() {
        let of = |e: SigElement| same_over_a_box(&declares(true, vec![position_read(0b11), e], Vec::new()));
        fn position_read(usage: u8) -> SigElement {
            SigElement { usage, ..position() }
        }
        assert_eq!(same_over_a_box(&quad_mask_ps().dxil), None, "where the pixel is alone");
        assert_eq!(same_over_a_box(&declares(true, Vec::new(), Vec::new())), None, "nothing");
        assert_eq!(of(element("SHAPE", 0, 5, 1, 1, 0b0001)), None, "a whole number");
        assert_eq!(of(element("COLOUR", 0, 9, 1, 1, 0b1111)), None, "a flat fraction");
        assert_eq!(of(element("COLOUR", 0, 9, 2, 1, 0)), None, "an interpolated one left unread");
        for mode in 2..=7 {
            assert!(of(element("COLOUR", 0, 9, mode, 1, 0b0001)).is_some(), "interpolated, mode {mode}");
        }
        for (name, kind, comp) in [("SV_IsFrontFace", 13, 1), ("SV_PrimitiveID", 10, 5), ("SV_Coverage", 14, 5)] {
            assert!(of(element(name, kind, comp, 1, 1, 0b0001)).is_some(), "{name}");
        }
        for usage in [0b0100, 0b1000, 0b1111] {
            assert!(same_over_a_box(&declares(true, vec![position_read(usage)], Vec::new())).is_some(), "position {usage:#b}");
        }
        assert!(same_over_a_box(b"").is_some());
    }

    /// A program is given barycentrics whether or not it uses them: only one
    /// whose code still loads them when it is written reads them.
    #[test]
    fn barycentrics_count_where_the_code_reads_them() {
        for read in [false, true] {
            let mut s = Shader::new(true);
            s.inputs = vec![SigElement { usage: 0b0011, ..position() }, SigElement { row: None, cols: 3, ..element("SV_Barycentrics", 28, 9, 2, 0, 0b010) }];
            let b = s.entry;
            let load = [s.m.i32(1), s.m.i32(0), s.m.i8(1), s.m.undef(s.t.i32)];
            let i = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &load);
            let half = s.m.f32(0.5f32.to_bits());
            let below = s.m.cmp(b, pred::OLT, i, half);
            let kill = if read { below } else { s.m.bool(false) };
            s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[kill]);
            s.m.terminate(b, Term::Ret);
            let ps = s.finish();
            let part = Container::parse(&ps).unwrap().part(FourCC::ISG1).unwrap().data.to_vec();
            assert_eq!(part[8 + 32 + 25], if read { 0b010 } else { 0 }, "ISG1's mask, read: {read}");
            assert_eq!(same_over_a_box(&ps), read.then_some("pixel inputs of the triangle itself"));
        }
    }

    #[test]
    fn half_a_pixel_of_the_viewport_is_in_the_constants() {
        let [x, y, ..] = conservative_constants(40.0, 23.0).map(f32::from_bits);
        assert!(x > 1.0 / 40.0 && x < 1.02 / 40.0 && y > 1.0 / 23.0 && y < 1.02 / 23.0);
    }
}
