//! Software rendering primitives shared by the host tests and EwokOS `libdui` backend.

pub mod canvas;
pub mod image;
pub mod text;

pub use canvas::{Canvas, DrawOp, RecordingCanvas, TextAlign};
pub use image::{ImageData, ImageStore};
pub use text::{MockTextEngine, TextEngine};
