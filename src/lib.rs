//! Synthera: sparse electrochemical state fabric research platform.
//! No attention backbone, task scripts, or external runtime dependencies.

pub mod corpus;
pub mod hash;
pub mod net;
pub mod format;
pub mod model;
pub mod substrate;
pub mod train;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub use model::{Config, LazyModel, Model, Session};
pub use train::{evaluate, generate, train, Metrics};
