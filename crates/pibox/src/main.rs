//!   pibox [options] [DIR] [pi arguments...]

use std::process::ExitCode;

fn main() -> ExitCode {
    match pibox::session::main(std::env::args_os().skip(1).collect()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("pibox: {err}");
            ExitCode::from(err.code())
        }
    }
}
