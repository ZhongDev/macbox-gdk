//! Image atomics on the GPU this runs on, through the converter's native
//! Metal texture atomics, with and without `MTLTextureUsageShaderAtomic`
//! (`super::super::texture::atomic_usage`, `MACBOX_METAL_ATOMIC_USAGE`):
//! the results the default (without it) gives, and the views Metal makes
//! of textures with it.

use super::{Duration, Entry, Memory, Stream, bridge};
use crate::metal::format::mtl;
use crate::metal::texture::SHADER_ATOMIC;
use crate::metal::{Metal, TextureArgs, ViewArgs};
use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};

const ATOMIC: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-atomic.dxil"));

/// atomic-test.hlsl's texture: 16 x 5 texels.
const SIZE: [u32; 3] = [16, 5, 1];
const ROW: u64 = 16 * 4;

/// Each texel as atomic-test.hlsl leaves it, or why not.
fn check(texels: &[u32]) -> Result<(), String> {
    for x in 0..16u32 {
        let at = |row: u32| texels[(row * 16 + x) as usize];
        let won = at(3);
        let want = [(at(0), 256), (at(1), 4080 + x), (at(2), x), (at(4), u32::MAX)];
        for (row, (got, want)) in want.into_iter().enumerate() {
            if got != want {
                return Err(format!("texel ({x}, {row}): {got:#x}, not {want:#x}"));
            }
        }
        if won == 0 || (won - 1) % 16 != x || won > 4096 {
            return Err(format!("texel ({x}, 3): {won:#x} is no thread's of its texel"));
        }
    }
    Ok(())
}

/// Runs atomic-test.hlsl on a 16x5 private texture of `format` and
/// `usage`, through a view in `view` (0: the texture itself); its texels.
fn run(m: &Metal, pipeline: &crate::metal::ComputePipeline, format: u64, usage: u64, view: u64) -> Vec<u32> {
    let [w, h, _] = SIZE;
    let texture = m
        .texture(TextureArgs { kind: 2, format, width: w.into(), height: h.into(), usage, storage: 2, ..Default::default() })
        .expect("texture");
    let bound = if view == 0 {
        texture
    } else {
        m.texture_view(ViewArgs { texture: texture.handle, format: view, kind: 2, level: 0, levels: 1, slice: 0, slices: 1, ..Default::default() })
            .expect("view")
    };
    // Rows 0, 1, 3 and 4 from 0, row 2 from all ones (its minimum).
    let staging = Memory::new(1 << 16);
    for (i, word) in staging.words()[..(16 * 5)].iter_mut().enumerate() {
        *word = if i / 16 == 2 { u32::MAX } else { 0 };
    }
    let (heap, out) = (Memory::new(1 << 16), Memory::new(1 << 16));
    let (ws, wh, wo) = (
        m.wrap(staging.at, staging.len).expect("wrap"),
        m.wrap(heap.at, heap.len).expect("wrap"),
        m.wrap(out.at, out.len).expect("wrap"),
    );
    // SAFETY: the heap holds well over two entries.
    unsafe { heap.at.cast::<Entry>().add(1).write(Entry { gpu: 0, view: bound.resource_id, metadata: 0 }) };
    let arguments: Vec<u8> = [1u32, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut s = Stream::default();
    s.upload(ws.handle, 0, ROW, ROW * u64::from(h), texture.handle, 0, 0, [0; 3], SIZE);
    s.barrier();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &arguments, [64, 1, 1]);
    s.barrier();
    s.download(texture.handle, 0, 0, [0; 3], SIZE, wo.handle, 0, ROW, ROW * u64::from(h));
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let texels = out.words()[..(16 * 5)].to_vec();
    if view != 0 {
        m.release(bound.handle);
    }
    for handle in [texture.handle, ws.handle, wh.handle, wo.handle] {
        m.release(handle);
    }
    texels
}

/// Interlocked add, max, min, compare-exchange and or into texels of a
/// heap RWTexture2D<uint>, 256 threads on each: exact on R32Uint without
/// the atomic usage (as every texture is made by default), with it, on an
/// R32Sint texture with it through an R32Uint view, and on an R32Float
/// texture through an R32Uint view (R32_TYPELESS resources, which Metal
/// gives no atomic usage).
#[test]
fn image_atomics_are_exact_with_and_without_the_atomic_usage() {
    let name = "image_atomics_are_exact_with_and_without_the_atomic_usage";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(ATOMIC, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let plain = 1 | 2 | 0x10;
    for (format, usage, view, what) in [
        (mtl::R32_UINT, plain, 0, "R32Uint"),
        (mtl::R32_UINT, plain | SHADER_ATOMIC, 0, "R32Uint, atomic usage"),
        (mtl::R32_SINT, plain | SHADER_ATOMIC, mtl::R32_UINT, "R32Sint as R32Uint, atomic usage"),
        (mtl::R32_FLOAT, plain, mtl::R32_UINT, "R32Float as R32Uint"),
    ] {
        // Several rounds: a lost update shows as a wrong count only now and then.
        for round in 0..8 {
            let texels = run(m, &pipeline, format, usage, view);
            if let Err(e) = check(&texels) {
                panic!("{what}, round {round}: {e}");
            }
        }
    }
    m.release(pipeline.handle);
}

/// Views of R32Uint and R32Sint textures made with the atomic usage, in
/// every 32-bit format the backend views such a texture in (R32Float for
/// R32_TYPELESS, RGB9E5 for its R32Uint stand-in, colour formats), and from
/// Apple family 9 of RG32Uint ones in 64-bit formats; of one level, in 2D, 2D array and 3D textures, also render targets: Metal makes
/// them all, with the usage as without (a view it would not make stops the
/// process, `MetalTexture::view`).
#[test]
fn views_of_textures_with_the_atomic_usage_are_made() {
    let name = "views_of_textures_with_the_atomic_usage_are_made";
    let Some(m) = bridge(name) else { return };
    use crate::metal::texture::kind;
    let narrow = [mtl::R32_UINT, mtl::R32_SINT, mtl::R32_FLOAT, mtl::RG16_FLOAT, mtl::RGBA8_UNORM, mtl::RGB10A2_UNORM, mtl::RGB9E5_FLOAT];
    let wide = [mtl::RG32_UINT, mtl::RG32_SINT, mtl::RG32_FLOAT, mtl::RGBA16_FLOAT];
    let mut formats = vec![(mtl::R32_UINT, &narrow[..]), (mtl::R32_SINT, &narrow)];
    if m.gpu_family() >= 1009 {
        formats.push((mtl::RG32_UINT, &wide));
    }
    for usage in [1 | 2 | 0x10 | SHADER_ATOMIC, 1 | 2 | 4 | 0x10 | SHADER_ATOMIC] {
        for (kind, layers, depth) in [(kind::TWO, 1, 1), (kind::TWO_ARRAY, 4, 1), (kind::THREE, 1, 4)] {
            for &(format, views) in &formats {
                let t = m
                    .texture(TextureArgs { kind, format, width: 16, height: 16, depth, layers, levels: 3, usage, storage: 2, ..Default::default() })
                    .unwrap_or_else(|| panic!("kind {kind} format {format} with the atomic usage"));
                for &view in views {
                    let v = m.texture_view(ViewArgs { texture: t.handle, format: view, kind, level: 1, levels: 1, slice: 0, slices: 1, ..Default::default() });
                    let v = v.unwrap_or_else(|| panic!("kind {kind} format {format}: no view in {view}"));
                    m.release(v.handle);
                }
                m.release(t.handle);
            }
        }
    }
    assert_eq!(m.errors(), 0);
}

/// The bridge keeps the atomic usage to single-sample R32Uint and R32Sint
/// textures, and RG32Uint ones from Apple family 9: asked for another format
/// (R32Float, RG32Float and RG32Sint here, or a multisampled texture), it
/// makes the texture without it, where Metal would stop the process on a
/// failed assertion.
#[test]
fn the_bridge_drops_the_atomic_usage_a_texture_cannot_take() {
    let name = "the_bridge_drops_the_atomic_usage_a_texture_cannot_take";
    let Some(m) = bridge(name) else { return };
    let usage = 1 | 2 | 0x10 | SHADER_ATOMIC;
    for (kind, format, samples, usage) in [
        (crate::metal::texture::kind::TWO, mtl::R32_FLOAT, 1, usage),
        (crate::metal::texture::kind::TWO, mtl::RG32_FLOAT, 1, usage),
        (crate::metal::texture::kind::TWO, mtl::RG32_SINT, 1, usage),
        (crate::metal::texture::kind::TWO_MULTISAMPLE, mtl::R32_UINT, 4, usage & !2),
    ] {
        let t = m
            .texture(TextureArgs { kind, format, width: 16, height: 16, samples, usage, storage: 2, ..Default::default() })
            .unwrap_or_else(|| panic!("format {format}, {samples} samples: no texture"));
        m.release(t.handle);
    }
    assert_eq!(m.errors(), 0);
}
