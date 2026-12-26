//! Conservative rasterization's stand-in (`gdk_shader::emit::conservative_gs`)
//! on the GPU: every cell a triangle touches is drawn, against an exact
//! answer of the processor's. The scenes are `conservative_bench`'s, which
//! also times it; `list::metal::tests` has it drawn through a list.

use gdk_shader::emit::Cull;

use super::bridge;
use crate::conservative_bench::{Bench, GRIDS, PLAIN, PS, State, Triangle, scenes, tally};

fn bench(test: &str) -> Option<(&'static super::Metal, Bench)> {
    let m = bridge(test)?;
    match Bench::new(m, PS) {
        Ok(b) => Some((m, b)),
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {test}: {e}");
            None
        }
        Err(e) => panic!("pipeline: {e}"),
    }
}

/// No cell missed in any scene, and none too many but for triangles that the
/// near or far plane cuts, whose bounds are drawn. The plain rasterizer
/// misses cells of every scene.
#[test]
fn every_cell_a_triangle_touches_is_drawn() {
    let Some((m, b)) = bench("every_cell_a_triangle_touches_is_drawn") else { return };
    for clip in [true, false] {
        let state = State { clip, ..PLAIN };
        let stand_in = b.stand_in(state);
        for grid in GRIDS {
            for (what, scene) in scenes(96) {
                let of = |p| tally(&scene, &b.cells(p, &scene, grid, state), grid, clip);
                let (plain, ours) = (of(None), of(Some(&stand_in)));
                let what = format!("{what} on {grid:?}, depth clipping {clip}: {ours:?}, plainly {plain:?}");
                assert!(plain.missed > 0 && plain.extra == 0, "{what}");
                assert_eq!(ours.missed, 0, "{what}");
                let cut = clip && (what.starts_with("partly behind") || what.starts_with("through"));
                assert!(ours.extra == 0 || cut && ours.extra < ours.touched / 5, "{what}");
            }
        }
        m.release(stand_in.handle);
    }
}

/// It leaves out the faces the plain rasterizer culls, and draws triangles
/// of no area as back faces.
#[test]
fn the_faces_the_state_culls_are_left_out() {
    let Some((m, b)) = bench("the_faces_the_state_culls_are_left_out") else { return };
    let grid = GRIDS[0];
    let scenes = scenes(96);
    let scene = |name: &str| -> &[Triangle] { &scenes.iter().find(|s| s.0 == name).expect("a scene").1 };
    for cull in [Cull::None, Cull::Front, Cull::Back] {
        for ccw in [true, false] {
            let state = State { cull, ccw, clip: true };
            let stand_in = b.stand_in(state);
            for name in ["large", "partly behind the camera"] {
                let scene = scene(name);
                let drawn = |p, state| b.cells(p, scene, grid, state).iter().map(|c| c.iter().any(|&w| w != 0)).collect::<Vec<_>>();
                let (seen, plain, ours) = (drawn(None, PLAIN), drawn(None, state), drawn(Some(&stand_in), state));
                for n in (0..scene.len()).filter(|&n| seen[n]) {
                    assert_eq!(ours[n], plain[n], "{name} {n}, {state:?}");
                }
            }
            let flat = b.cells(Some(&stand_in), scene("of no area"), grid, state);
            let drawn = flat.iter().filter(|c| c.iter().any(|&w| w != 0)).count();
            // Rounding gives a few on a slope a side.
            let most = flat.len() * 3 / 4;
            assert!(if cull == Cull::Back { drawn < flat.len() - most } else { drawn > most }, "{drawn} of no area, {state:?}");
            m.release(stand_in.handle);
        }
    }
}
