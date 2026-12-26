//! mac: what preparing a list's table entries again adds to the list.

use super::*;

/// A constant view and a texture's shader view, each prepared twice in one
/// list: the second time adds no steps. A title copy clears what the list
/// asked for, so the constant view's refresh and slot are asked for again.
#[test]
fn a_table_entry_prepared_again_adds_no_steps_until_a_title_copy() {
    let Some(host) = crate::host::host() else { return };
    let Ok(list) = host.new_list() else { return };
    let p = crate::watch::tests::pool(1);
    let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
    let tex_mem = crate::watch::tests::pool(1) as u64;
    let tex = texture_at_address(tex_mem, &texture_words(32, 32, 28, 0x100, 0));
    let (heap_raw, title_heap, _host) = view_heap(8);
    let (slot0, slot1) = (title_heap.start, title_heap.start + 32);
    let cbv: [u32; 4] = [p as u32, (p as u64 >> 32) as u32, 256, 0];
    crate::descriptor::create_cbv(std::ptr::null(), &cbv, slot0);
    crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), slot1);
    let mut state = State::default();
    state.set_heaps(&[heap_raw]);
    state.set_table(false, 0, title_heap.start);
    let u_cbv = used(ResourceType::Cbv);
    let u_srv = UsedResource { table_offset_dwords: 8, ..used(ResourceType::Srv) };
    for u in [&u_cbv, &u_srv] {
        let before = list.deferred_steps();
        state.table_entry(&list, u, false);
        let steps = list.deferred_steps();
        assert!(steps > before, "{:?}", u.kind);
        state.table_entry(&list, u, false);
        assert_eq!(list.deferred_steps(), steps, "{:?}", u.kind);
    }
    let src = [0x5au8; 16];
    list.defer_copy(p as *mut u8, src.as_ptr(), src.len());
    let steps = list.deferred_steps();
    state.table_entry(&list, &u_cbv, false);
    assert_eq!(list.deferred_steps(), steps + 2, "its refresh and its slot");
    list.close();
    crate::shadow::unregister(buf as usize, p as u64);
    let release = crate::object::slot::<extern "system" fn(This) -> u32>;
    assert_eq!(release(tex, 0x10)(tex), 0);
    assert_eq!(release(buf, 0x10)(buf), 0);
    assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
}
