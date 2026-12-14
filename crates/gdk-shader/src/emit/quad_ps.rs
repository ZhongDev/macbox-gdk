//! A pixel program for depth-only pipelines drawn under the console's
//! per-quad sample mask (mac; `Options::quad_mask` for the title's own pixel
//! programs, `lower::quad_mask`): such a pipeline has no pixel program to
//! discard in, so the host gives it this one. It reads the position, and
//! discards a pixel whose bit `(x & 1) | (y & 1) << 1` of user data
//! [`USER_QUAD_MASK`] is clear; it writes nothing, and has no early depth
//! flag, so a pixel it keeps is tested and written as without it.

use super::bitcode::{Attr, Bin, Cast, Term, pred};
use super::container::SigElement;
use super::shader::Shader;
use super::{HostShader, USER_QUAD_MASK, UserData};
use crate::native::{HwStage, RootType};

/// The depth-only pipelines' pixel program for the quad mask.
pub fn quad_mask_ps() -> HostShader {
    let mut s = Shader::new(true);
    let b = s.entry;
    s.inputs = vec![SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0b11,
        half: false,
    }];
    let one = s.m.i32(1);
    let mut parity = [one; 2];
    for (col, p) in parity.iter_mut().enumerate() {
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(col as u8), s.m.undef(s.t.i32)];
        let f = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
        let i = s.m.cast(b, Cast::FpToUi, f, s.t.i32);
        *p = s.m.bin(b, Bin::And, i, one);
    }
    let y2 = s.m.bin(b, Bin::Shl, parity[1], one);
    let pixel = s.m.bin(b, Bin::Or, parity[0], y2);
    let user = UserData {
        index: 0,
        slot: 0,
        root: RootType::Other(USER_QUAD_MASK),
        dword: 0,
    };
    s.user_data = 1;
    let h = s.user_data_handle();
    let row = s.m.i32(0);
    let r = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    let word = s.m.extract(b, r, 0);
    let bit = s.m.bin(b, Bin::LShr, word, pixel);
    let bit = s.m.bin(b, Bin::And, bit, one);
    let zero = s.m.i32(0);
    let kill = s.m.cmp(b, pred::EQ, bit, zero);
    s.op(b, "discard", Attr::NoUnwind, s.t.void, 82, &[kill]);
    s.m.terminate(b, Term::Ret);
    HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data: vec![user],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_srv_bytes: Vec::new(),
        memory: false,
        memory_writes: false,
        view_addresses: false,
        heap: false,
        heap_writes: false,
        view_marks: false,
        host_reads: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    #[test]
    fn the_depth_only_quad_mask_program_reads_the_position_and_the_mask() {
        let ps = quad_mask_ps();
        assert_eq!(ps.user_data_dwords(), 4);
        assert_eq!(ps.user_data[0].root, RootType::Other(USER_QUAD_MASK));
        let c = Container::parse(&ps.dxil).unwrap();
        let inputs = super::super::signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
        assert_eq!(inputs.len(), 1);
        assert_eq!((inputs[0].name.as_str(), inputs[0].kind), ("SV_Position", 3));
        let outputs = super::super::signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        assert!(outputs.is_empty(), "it writes nothing");
        // dxil.dll, where there is one, checks the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::super::validator::Validator::load(super::super::validator::Validator::default_path().as_deref()) {
            v.validate(&mut ps.dxil.clone()).unwrap();
        }
    }
}
