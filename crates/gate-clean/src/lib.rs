//! gate-clean: strips "agent process garbage" out of LLM requests.
//!
//! Design rules:
//! * **Deterministic & idempotent** – the same history always produces the
//!   same cleaned output, so provider prompt caches keep hitting.
//! * **Epoch-quantised** – decisions that depend on conversation length only
//!   move every `epoch` tool results, limiting cache breaks to once per epoch.
//! * **Errors are sacred** – tool results flagged as errors are only ever
//!   lossless-cleaned.

pub mod config;
pub mod request;
pub mod text;

pub use config::{CleanConfig, Level};
pub use request::{CleanReport, Format, clean_request};
