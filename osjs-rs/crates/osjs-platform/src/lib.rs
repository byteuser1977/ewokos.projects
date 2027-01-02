//! Platform abstraction between the desktop shell and the display backend.

pub mod backend;
pub mod mock;

pub use backend::{
    DeskBackend, DeskEvent, DisplayInfo, KeyEvent, PointerButton, SurfaceBuffer, SurfaceFlags,
};
pub use mock::{MockBackend, MockSurface};
