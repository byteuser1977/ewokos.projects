//! EwokOS backend: Desk Protocol FFI, libdui rendering and platform helpers.

pub mod desk;
pub mod ffi;

#[cfg(any(target_arch = "aarch64", feature = "target_check"))]
pub mod dui;
#[cfg(any(target_arch = "aarch64", feature = "target_check"))]
pub use dui::{DuiRenderer, DuiTextEngine};

#[cfg(not(any(target_arch = "aarch64", feature = "target_check")))]
pub mod stub_dui;
#[cfg(not(any(target_arch = "aarch64", feature = "target_check")))]
pub use stub_dui::{DuiRenderer, DuiTextEngine};

pub use desk::EwokBackend;
