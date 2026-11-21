pub mod bench;
mod dense;
pub mod engine;
mod math;
pub mod memory;
pub mod metrics;
pub mod model;
pub mod program;
mod sql;
pub mod storage_bench;
pub mod world;

pub type Result<T> = std::result::Result<T, String>;
