//! How long walks take without a query and with one, in milliseconds of the
//! GPU's: `RAYS=20 cargo test --release -p gdk-shader --lib
//! rays_tests::metal::speed -- --ignored --nocapture`. Every variant of a
//! case runs in turn, `ROUNDS` times over, and the least time counts, but
//! for "auto": there the median of the later half, so that a score which
//! does not come to rest shows.
//!
//! `RAYS_KEEP` names a folder the programs are written to, `RAYS_BEFORE` one
//! of an earlier build's: those are run beside this build's.

use super::*;
use crate::native::StageIo;

/// Hits refused at random, or by instance ([`meshes`]).
#[derive(Clone, Copy)]
struct Mix {
    name: &'static str,
    flags: u32,
    by_mesh: bool,
    data: Data,
    live: bool,
}

#[test]
#[ignore = "this Mac's GPU, for its times"]
fn times() {
    let side = 120.0;
    let n = count();
    let s = town(side, 1500, Split::Some);
    let (any, eye) = (rays(n, side, 9), camera(n, side));
    let of = |name, flags| Mix { name, flags: EVERY | flags, by_mesh: false, data: Data::Whole, live: false };
    let mesh = |name, bits| Mix { by_mesh: true, ..of(name, refuse(bits)) };
    let masked = |name, flags| Mix { flags, ..of(name, 0) };
    let mixes = [
        of("all taken", 0),
        mesh("1 in 8 refused", FEWER),
        mesh("1 in 4 refused", FEW),
        of("1 in 2 refused", refuse(1)),
        of("3 in 4 refused", refuse(3)),
        of("7 in 8 refused", refuse(7)),
        of("all refused but 1 in 65536", refuse(0xFFFF)),
        mesh("whole meshes, 1 in 2 refused", MESHES_HALF),
        mesh("whole meshes, 7 in 8 refused", MESHES_MOST),
        mesh("loose triangles, 7 in 8 refused", LEAVES_MOST),
        of("any hit", ANY),
        of("any hit, 7 in 8 refused", ANY | refuse(7)),
        masked("half masked out", mask(1)),
        masked("half masked out, 1 in 2 refused", mask(1) | refuse(1)),
        masked("all but the ground masked out", mask(4)),
        of("extent stays", EXTENT_STAYS),
        Mix { live: true, ..of("values held", 0) },
        Mix { live: true, ..of("values held, 7 in 8 refused", refuse(7)) },
        Mix { data: Data::Empty, ..of("no ray data", 0) },
        Mix { data: Data::Empty, ..of("no ray data, 7 in 8 refused", refuse(7)) },
    ];
    let folder = |of: &str| std::env::var_os(of).map(PathBuf::from);
    let (keep, before) = (folder("RAYS_KEEP"), folder("RAYS_BEFORE"));
    let kinds = [HwRays::Off, HwRays::Auto, HwRays::First, HwRays::All];
    let names = ["off", "auto", "first", "all"];
    // Programs: the plain walk, by instance, with values held; each with
    // every option; then those of before.
    let mut programs = Vec::new();
    let mut paths = Vec::new();
    for old in [false, true] {
        if old && before.is_none() {
            break;
        }
        for (form, native) in [walk::walk(1, false), walk::by_mesh(&walk::walk(1, false)), walk::walk(1, true)].into_iter().enumerate() {
            for (h, name) in kinds.into_iter().zip(names) {
                programs.push((native.clone(), settings(h)));
                paths.push((old, format!("{form}-{name}.dxil")));
            }
        }
    }
    let variants = paths.len() / 12 * 4;
    let known = [0, 1];
    let rounds: usize = std::env::var("ROUNDS").map_or(4, |n| n.parse().expect("a number"));
    let only = std::env::var("ONLY").unwrap_or_default();
    let mut runs = Vec::new();
    let mut lines = Vec::new();
    for (rays, eye) in [(&any, false), (&eye, true)] {
        for m in mixes.iter().filter(|m| m.name.contains(&only)) {
            lines.push((*m, eye));
            for _ in 0..rounds {
                for v in 0..variants {
                    let form = if m.live { 2 } else { usize::from(m.by_mesh) };
                    let program = v / 4 * 12 + form * 4 + v % 4;
                    runs.push(Run { program, rays, tops: [0, 0], flags: m.flags, walks: 1, known: &known, data: m.data, times: 2, by_mesh: m.by_mesh });
                }
            }
        }
    }
    let ran = run_with("speed", &s, &programs, &runs, |n, dxil| {
        let (old, path) = &paths[n];
        if *old {
            return std::fs::read(before.as_ref().unwrap().join(path)).expect("a program of before");
        }
        if let Some(k) = &keep {
            std::fs::create_dir_all(k).expect("a folder");
            std::fs::write(k.join(path), &dxil).expect("a program kept");
        }
        dxil
    });
    print!("{:<44}", "");
    for v in 0..variants {
        print!("{:>10}", format!("{}{}", if v < 4 { "" } else { "was " }, names[v % 4]));
    }
    println!("  off/auto  off/first   off/all  steps");
    for ((m, eye), of) in lines.iter().zip(ran.chunks(rounds * variants)) {
        let mut least: Vec<f64> = (0..variants)
            .map(|v| (0..rounds).flat_map(|r| of[r * variants + v].ms.iter().copied()).fold(f64::INFINITY, f64::min))
            .collect();
        for v in (1..variants).step_by(4) {
            let mut ms: Vec<f64> = (rounds / 2..rounds).flat_map(|r| of[r * variants + v].ms.iter().copied()).collect();
            ms.sort_by(f64::total_cmp);
            least[v] = ms[ms.len() / 2];
        }
        let name = format!("{}{}", if *eye { "from one eye: " } else { "" }, m.name);
        print!("{name:<44}");
        least.iter().for_each(|ms| print!("{ms:>10.2}"));
        (1..4).for_each(|v| print!("{:>10.2}", least[0] / least[v]));
        print!("  ");
        for r in &of[..4] {
            let waves: f64 = r.out.chunks(32).map(|w| f64::from(w.iter().map(|o| o[3]).max().unwrap())).sum();
            print!(" {:.1}/{:.1}", r.out.iter().map(|o| f64::from(o[3])).sum::<f64>() / r.out.len() as f64, waves * 32.0 / r.out.len() as f64);
        }
        println!("  hits {:.1}", of[0].out.iter().map(|o| f64::from(o[5])).sum::<f64>() / of[0].out.len() as f64);
    }
}

/// Programs of many walks in a row, as a title's largest have (`WALKS`: how
/// many, `1,8,20`): how long each is translated, converted and made a
/// pipeline of, for groups of 1,024 threads, the most there are. A query
/// takes none of them away. Metal takes longer by the square of the walks
/// with one: with 41, 20 seconds in place of 2. (It keeps what it has made:
/// a second run's times are not those.)
#[test]
#[ignore = "this Mac's Metal compiler, for its times"]
fn long_programs() {
    let dir = std::env::temp_dir().join(format!("macbox-rays-{}-long", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let walks = std::env::var("WALKS").unwrap_or("1,8,20".into());
    let walks: Vec<u32> = walks.split(',').map(|n| n.parse().expect("a number")).collect();
    let (mut script, mut lines) = (String::new(), Vec::new());
    for (live, held) in [(false, ""), (true, ", values held")] {
        for &walks in &walks {
            for (h, name) in [(HwRays::Off, "off"), (HwRays::First, "first"), (HwRays::Auto, "auto")] {
                let mut native = walk::walk(walks, live);
                let StageIo::Cs(io) = &mut native.io else { unreachable!() };
                io.threads = [8, 8, 16];
                let since = std::time::Instant::now();
                let (_, dxil) = container(&native, settings(h));
                let ms = since.elapsed().as_secs_f64() * 1e3;
                assert_eq!(has_query(&dxil), h != HwRays::Off);
                lines.push(format!("{walks:>2} walks{held}, {name:<5} {ms:>5.0} ms translated, {:>5} KiB", dxil.len() >> 10));
                let path = dir.join(format!("{walks}-{live}-{name}.dxil"));
                std::fs::write(&path, dxil).expect("a container's file");
                writeln!(script, "pipeline {} 1024", path.display()).unwrap();
            }
        }
    }
    let text = harness("long", &dir, &script, &[]);
    let made: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("made ")).collect();
    assert_eq!(made.len(), lines.len());
    for (line, made) in lines.iter().zip(made) {
        let [convert, make, threads] = made.split(' ').collect::<Vec<_>>()[..] else { panic!("{made}") };
        println!("{line}, {convert} ms converted, {make} ms made");
        assert_eq!(threads, "1024");
    }
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}
