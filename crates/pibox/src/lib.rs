//! pibox: run the pi coding agent in a container sandbox.
//!
//! The `pibox` command is [`session::main`]. Spark embeds the same code for `spark pi`: it opens a
//! [`Session`], adds the model server as a [`Provider`], and runs the resulting [`Invocation`] itself.

#[cfg(not(any(unix, windows)))]
compile_error!("pibox supports macOS, Linux and Windows");

pub mod cli;
pub mod config;
pub mod error;
mod image;
pub mod runtime;
pub mod session;

pub use cli::Options;
pub use error::{Error, Result};
pub use runtime::{Invocation, Running};
pub use session::{Provider, Session, data_dir, host_env};
