//! Shared plumbing for every MacBox crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`exceptions`]: which threads took an exception a moment ago.
//! * [`amd_traps`]: the instructions the loader emulated where they
//!   trapped, by kind, for the frame report.
//! * [`memory_trace`]: `MACBOX_MEMORY_TRACE`, a history of title memory
//!   written out at a crash.

pub mod amd_traps;
pub mod config;
pub mod exceptions;
pub mod logging;
pub mod memory_trace;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
