//! A translator that panics over one shader: that shader is one that does
//! not translate, and nothing else notices.

use std::sync::atomic::Ordering;

use super::*;

/// The shader has no translation, is not tried again, and its container's
/// lock still works; the thread goes on to the next shader.
#[test]
fn a_panicking_translation_is_a_refused_shader_once() {
    let broken = Shader::new("compute", PANICS);
    let before = PANICKED.load(Ordering::Relaxed);
    assert!(broken.translated().is_none());
    assert!(broken.translated().is_none());
    assert_eq!(PANICKED.load(Ordering::Relaxed) - before, 1, "tried again");
    assert!(!broken.container.is_poisoned());

    let (next, _) = translation_or_panic("compute", "next", || (Ok::<_, String>(5), false));
    assert_eq!(next, Ok(5));
    let (failed, cached) = translation_or_panic::<u32>("compute", "broken", || panic!("over {}", 5));
    assert_eq!((failed, cached), (Err("the translator panicked: over 5".to_owned()), false));
}
