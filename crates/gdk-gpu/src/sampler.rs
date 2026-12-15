//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// Whether the host GPU filters anisotropically with point mips
/// (`D3D12_OPTIONS19`, optional): asked once. Older runtimes do not know
/// the query, which means no.
pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool()
    })
}

/// Maps a console address mode (`1..=5`) to host D3D12, falling back to `CLAMP`.
fn address_mode(mode: u32) -> D3D12_TEXTURE_ADDRESS_MODE {
    match mode {
        1..=5 => D3D12_TEXTURE_ADDRESS_MODE(mode as i32),
        _ => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
    }
}

/// Sanitizes an LOD bound for D3D12, substituting `fallback` for `NaN` and clamping infinities.
fn finite_lod(value: f32, fallback: f32) -> f32 {
    if value.is_nan() {
        fallback
    } else {
        value.clamp(-D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX)
    }
}

/// Whether samplers without a mip filter read the view's base level
/// (`MACBOX_MIP_NONE_BASE=0`: clamped to their minimum LOD, as before):
/// asked once.
fn mip_none_base() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_MIP_NONE_BASE").is_none_or(|v| v != "0"))
}

/// The LOD range a sampler with mip filter `mip` (none 0, point 1, linear
/// 2) clamps to, from the console's minimum and maximum LOD fields.
/// Without a mip filter the hardware reads the view's base level whatever
/// the minimum LOD says, as immediate samplers are decoded
/// (`gdk_shader::emit::sampler`), so the range is 0 to 0; `base` false
/// clamps to the minimum LOD instead. With a mip filter the range is the
/// fields', never inverted (D3D12 needs that).
fn lod_range(mip: u32, min: f32, max: f32, base: bool) -> (f32, f32) {
    if mip == 0 && base {
        return (0.0, 0.0);
    }
    let min_lod = finite_lod(min, 0.0);
    let max_lod = if mip == 0 { min_lod } else { finite_lod(max, min_lod).max(min_lod) };
    (min_lod, max_lod)
}

/// Counts descriptions without a mip filter whose minimum LOD is above 0,
/// the only ones [`lod_range`]'s base level changes, and logs the first
/// three and then one at each power of two, so a run shows whether a
/// title makes them.
fn note_mip_none_min_lod(min: f32) {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if min.is_nan() || min <= 0.0 {
        return;
    }
    let n = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 3 || n.is_power_of_two() {
        tracing::info!(n, min_lod = min, base = mip_none_base(), "sampler without a mip filter and a minimum LOD above 0");
    }
}

/// Whether a sampler's secondary LOD bias counts
/// (`MACBOX_SECONDARY_BIAS=0`: dropped, as before): asked once.
fn secondary_bias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_SECONDARY_BIAS").is_none_or(|v| v != "0"))
}

/// The LOD bias of a sampler with the console's two bias fields: their sum,
/// within the host's bounds. The second is the hardware's `LOD_BIAS_SEC`,
/// signed 1.4 fixed point, so it stays between -2 and 1.9375. What is not
/// a number counts as 0, and so does a second bias that is not finite.
fn level_bias(first: f32, second: f32) -> f32 {
    let first = if first.is_nan() { 0.0 } else { first };
    let second = if second.is_finite() { second.clamp(-2.0, 31.0 / 16.0) } else { 0.0 };
    (first + second).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

/// Counts descriptions with a secondary bias and logs the first three and
/// then one at each power of two, so a run shows whether a title uses it.
fn note_secondary_bias(first: f32, second: f32) {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if second == 0.0 {
        return;
    }
    let n = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 3 || n.is_power_of_two() {
        tracing::info!(n, first, second, used = secondary_bias_on(), "sampler with a secondary LOD bias");
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
/// `aniso_point_mip`: as [`aniso_point_mip`] says.
pub(crate) fn console(words: &[u32; 27], aniso_point_mip: bool) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    // Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    let (mag, min) = (words[1], words[2]);
    // Mip filter: none 0, point 1, linear 2. Mode: plain 0, minimum 1,
    // maximum 2.
    let (mip, mode) = (words[3], words[5]);
    let (anisotropy, compare) = (words[13], words[16]);
    note_secondary_bias(f(11), f(12));
    let bias = level_bias(f(11), if secondary_bias_on() { f(12) } else { 0.0 });
    let linear = |x: u32| u32::from(x == 1 || x == 3);
    let aniso = mag >= 2 || min >= 2;
    // The console compares when the instruction says so, with the
    // sampler's function; the host needs a comparison sampler for that.
    // A sampler given a real test (less ... greater-or-equal) is one;
    // never, always and none are plain samplers.
    const LESS: u32 = 2;
    const GREATER_EQUAL: u32 = 7;
    let compares = (LESS..=GREATER_EQUAL).contains(&compare);
    let reduction = match mode {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    let filter = if aniso {
        // Anisotropic with point mips where the host has it, as for
        // static samplers (`gdk_shader::emit::StaticSampler`);
        // else with linear mips, the nearest.
        0x54 | u32::from(mip == 2 || !aniso_point_mip)
    } else {
        linear(min) << 4 | linear(mag) << 2 | u32::from(mip == 2)
    };
    if mip == 0 {
        note_mip_none_min_lod(f(9));
    }
    let (min_lod, max_lod) = lod_range(mip, f(9), f(10), mip_none_base());
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
        AddressU: address_mode(words[6]),
        AddressV: address_mode(words[7]),
        AddressW: address_mode(words[8]),
        MipLODBias: bias,
        MaxAnisotropy: if aniso { anisotropy.clamp(1, 16) } else { 1 },
        ComparisonFunc: if reduction == 1 {
            D3D12_COMPARISON_FUNC(compare as i32)
        } else {
            D3D12_COMPARISON_FUNC_NEVER
        },
        BorderColor: [f(17), f(18), f(19), f(20)],
        MinLOD: min_lod,
        MaxLOD: max_lod,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_descriptions_decode() {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear magnification
        w[2] = 0; // point minification
        w[3] = 2; // linear mips
        w[6..9].copy_from_slice(&[3, 3, 3]);
        w[10] = 1000.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!(d.Filter.0, 0x5, "min point, mag and mip linear");
        assert_eq!(d.AddressW, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
        assert_eq!(d.MaxLOD, 1000.0);
        // A less-or-equal test makes a comparison sampler; never does not.
        w[16] = 4;
        assert_eq!(console(&w, true).Filter.0, 0x85);
        assert_eq!(
            console(&w, true).ComparisonFunc,
            D3D12_COMPARISON_FUNC_LESS_EQUAL
        );
        w[16] = 1;
        assert_eq!(console(&w, true).Filter.0, 0x5);
    }

    /// Anisotropic samplers keep their mip filter: point mips where the
    /// host has anisotropic point-mip filtering (as static samplers do),
    /// linear mips where it has not; comparison and min/max reduction
    /// stay.
    #[test]
    fn anisotropic_samplers_keep_point_mips_where_the_host_can() {
        let mut w = [0u32; 27];
        w[1] = 3; // anisotropic bilinear magnification
        w[2] = 3; // and minification
        w[13] = 8;
        for (mip, supported, filter) in [
            (1, true, 0x54),
            (1, false, 0x55),
            (2, true, 0x55),
            (2, false, 0x55),
            (0, true, 0x54),
        ] {
            w[3] = mip;
            let d = console(&w, supported);
            assert_eq!(
                d.Filter.0, filter,
                "mip filter {mip}, point-mip support {supported}"
            );
            assert_eq!(d.MaxAnisotropy, 8);
        }
        w[3] = 1;
        w[16] = 4; // less or equal: a comparison sampler
        assert_eq!(console(&w, true).Filter.0, 0xd4);
        assert_eq!(console(&w, false).Filter.0, 0xd5);
        w[16] = 0;
        w[5] = 2; // maximum reduction
        assert_eq!(console(&w, true).Filter.0, 0x1d4);
        assert_eq!(console(&w, false).Filter.0, 0x1d5);
        w[5] = 1; // minimum reduction
        assert_eq!(console(&w, true).Filter.0, 0x154);
        assert_eq!(console(&w, false).Filter.0, 0x155);
    }

    /// The host takes the anisotropic samplers it says it can filter: a
    /// point-mip one where it has the feature, made in a sampler heap of
    /// ours, leaves the device as it was. It says which it made (a run
    /// without a device says it was skipped).
    #[test]
    fn the_host_takes_its_anisotropic_samplers() {
        let Some(host) = crate::host::host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let supported = aniso_point_mip(&host.device);
        let mut w = [0u32; 27];
        (w[1], w[2], w[3], w[13]) = (3, 3, 1, 16);
        let desc = console(&w, supported);
        assert_eq!(desc.Filter.0, if supported { 0x54 } else { 0x55 });
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain creation; the slot is the heap's first.
        unsafe {
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap_desc).unwrap();
            host.device
                .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
            assert!(
                host.device.GetDeviceRemovedReason().is_ok(),
                "point-mip support {supported}"
            );
        }
        eprintln!("made an anisotropic sampler, filter {:#x}", desc.Filter.0);
    }

    #[test]
    fn mip_none_reads_the_base_level_and_inverted_lod_range_clamps() {
        let mut w = [0u32; 27];
        w[3] = 0; // mip none
        w[10] = 8.0f32.to_bits();
        // The base level, whatever the minimum LOD; switched off, clamped
        // to it.
        for (min, clamped) in [(3.0, (3.0, 3.0)), (f32::NAN, (0.0, 0.0)), (f32::INFINITY, (D3D12_FLOAT32_MAX, D3D12_FLOAT32_MAX))] {
            w[9] = min.to_bits();
            let d = console(&w, true);
            assert_eq!((d.MinLOD, d.MaxLOD), (0.0, 0.0), "minimum LOD {min}");
            assert_eq!(lod_range(0, min, 8.0, false), clamped, "minimum LOD {min}, switched off");
        }

        w[3] = 2; // linear mips
        w[9] = 4.0f32.to_bits();
        w[10] = 1.0f32.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (4.0, 4.0));

        w[9] = f32::NAN.to_bits();
        w[10] = f32::INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (0.0, D3D12_FLOAT32_MAX));

        w[9] = 2.5f32.to_bits();
        w[10] = f32::NAN.to_bits();
        let d = console(&w, true);
        assert_eq!((d.MinLOD, d.MaxLOD), (2.5, 2.5));

        w[9] = f32::NEG_INFINITY.to_bits();
        w[10] = f32::NEG_INFINITY.to_bits();
        let d = console(&w, true);
        assert_eq!(
            (d.MinLOD, d.MaxLOD),
            (-D3D12_FLOAT32_MAX, -D3D12_FLOAT32_MAX)
        );
    }

    /// The second bias field adds to the first, each within its range.
    #[test]
    fn the_secondary_bias_adds_to_the_first() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        for (first, second, bias) in [
            (0.0, -1.5, -1.5),
            (0.5, -1.5, -1.0),
            (-0.25, -2.0, -2.25),
            (0.0, -2.585, -2.0),
            (1.0, 3.0, 2.9375),
            (nan, -4.0, -2.0),
            (0.5, nan, 0.5),
            (0.5, inf, 0.5),
            (15.5, 1.0, D3D12_MIP_LOD_BIAS_MAX),
            (-15.0, -2.0, D3D12_MIP_LOD_BIAS_MIN),
            // As without the field.
            (0.3, 0.0, 0.3),
            (inf, 0.0, D3D12_MIP_LOD_BIAS_MAX),
            (-inf, 0.0, D3D12_MIP_LOD_BIAS_MIN),
            (nan, 0.0, 0.0),
        ] {
            let mut w = [0u32; 27];
            (w[11], w[12]) = (first.to_bits(), second.to_bits());
            assert_eq!(console(&w, true).MipLODBias, bias, "{first} and {second}");
        }
    }

    #[test]
    fn bias_address_and_comparison_stay_in_host_bounds() {
        let mut w = [0u32; 27];
        w[6..9].copy_from_slice(&[0, 6, 3]);
        w[11] = 24.0f32.to_bits();
        w[16] = 99;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [D3D12_TEXTURE_ADDRESS_MODE_CLAMP; 3]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = (-24.0f32).to_bits();
        w[5] = 1; // minimum reduction
        w[16] = 4; // less-or-equal, ignored when reduction != 1
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);

        w[11] = f32::NAN.to_bits();
        w[5] = 0; // plain mode, reduction == 1 from compare == 4
        w[6..9].copy_from_slice(&[1, 4, 5]);
        w[16] = 4;
        let d = console(&w, true);
        assert_eq!(d.MipLODBias, 0.0);
        assert_eq!(
            [d.AddressU, d.AddressV, d.AddressW],
            [
                D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
            ]
        );
        assert_eq!(d.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS_EQUAL);
    }
}
