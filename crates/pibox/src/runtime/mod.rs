//! Container runtimes. A runtime turns what pibox wants (an image, a
//! sandbox to run) into the commands that do it; pibox runs them.
//!
//! Docker is the only container runtime so far; [`Native`] runs pi in a
//! sandbox on this machine instead. Another runtime (Podman, Apple's
//! `container`, ...) implements [`Runtime`] and is added to [`select`].

mod docker;
#[cfg(target_os = "linux")]
mod landlock;
pub mod native;
#[cfg(any(windows, test))]
mod relay;
#[cfg(windows)]
pub mod windows;

pub use docker::{DOCKER_ENV, Docker};
pub use native::{Native, Policy};

/// The first argument of the program that embeds pibox when it is to act as
/// the Windows sandbox's helper (`windows::helper`).
pub const HELPER: &str = "__pi-sandbox";

use std::collections::BTreeMap;
use std::io::{self, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, ExitStatus, Output, Stdio};

use crate::error::{Error, Result};
use crate::image::ImageSpec;

/// One container to run.
#[derive(Debug, Clone)]
pub struct RunSpec {
    /// Container name, unique per session.
    pub name: String,
    pub image: String,
    /// The project folder on the host, mounted read-write.
    pub project: String,
    /// Where the project is mounted in the container, and the working
    /// directory: the host path itself, or a Windows path's `/mnt/<drive>/`
    /// form.
    pub workdir: String,
    /// The host folder mounted as the container's home.
    pub home: String,
    /// Attach a terminal (stdin and stdout are terminals).
    pub tty: bool,
    /// Environment for the container. `None` passes the host's value, if any.
    pub env: BTreeMap<String, Option<String>>,
    /// Extra runtime arguments from the config.
    pub extra_args: Vec<String>,
    /// The command to run in the container.
    pub command: Vec<String>,
}

pub trait Runtime {
    fn name(&self) -> &'static str;

    /// The host name under which the container reaches the host.
    fn host_alias(&self) -> &'static str;

    /// Succeeds when the runtime is installed and answers.
    fn probe(&self) -> Invocation;

    /// Prints the addresses at which a container reaches the host when the
    /// runtime runs natively on Linux. One may not exist on this machine
    /// (Docker Desktop keeps its network in a VM).
    fn host_addresses(&self) -> Invocation;

    /// Succeeds when the image exists locally.
    fn image_exists(&self, tag: &str) -> Invocation;

    /// Build the image. `fresh` pulls the base image and skips the cache.
    fn build(&self, image: &ImageSpec, fresh: bool) -> Invocation;

    /// The built-in sandbox, when this is it: it has no image or container.
    fn native(&self) -> Option<&Native> {
        None
    }
    fn native_mut(&mut self) -> Option<&mut Native> {
        None
    }

    /// Run the sandbox in the foreground; the container is removed when it ends.
    fn run(&self, spec: &RunSpec) -> Invocation;
}

/// The runtime the config names.
pub fn select(name: &str, env: &impl Fn(&str) -> Option<String>) -> Result<Box<dyn Runtime>> {
    match name {
        "docker" => Ok(Box::new(Docker::from_env(env))),
        "podman" => Err(Error::new(
            "sandbox.runtime \"podman\" is not supported yet; use \"docker\"",
        )),
        other => Err(Error::new(format!(
            "sandbox.runtime {other:?} is not a known runtime; use \"docker\""
        ))),
    }
}

/// A command to run: program, arguments, and what to give it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Invocation {
    pub program: String,
    pub args: Vec<String>,
    /// Set in the command's environment rather than on its command line,
    /// which other users of the machine can read.
    pub env: Vec<(String, String)>,
    /// Written to the command's standard input.
    pub stdin: Option<String>,
    /// The folder to run in. None: the current one.
    pub dir: Option<String>,
    /// Pass only `env`, not this process's environment.
    pub clear_env: bool,
    /// Run in a new session, so this terminal is not its controlling one.
    /// The caller then forwards the terminal's signals.
    pub new_session: bool,
    /// Confine it: Landlock and seccomp on Linux, an AppContainer on Windows.
    pub confine: Option<Policy>,
}

impl Invocation {
    pub fn new<S: Into<String>>(program: &str, args: impl IntoIterator<Item = S>) -> Self {
        Self {
            program: program.to_string(),
            args: args.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    fn command(&self) -> io::Result<Command> {
        let mut command = Command::new(&self.program);
        command.args(&self.args);
        if self.clear_env {
            command.env_clear();
        }
        command.envs(self.env.iter().map(|(k, v)| (k, v)));
        if let Some(dir) = &self.dir {
            command.current_dir(dir);
        }
        #[cfg(unix)]
        if self.new_session {
            // SAFETY: setsid is async-signal-safe.
            unsafe {
                command.pre_exec(|| match libc::setsid() {
                    -1 => Err(io::Error::last_os_error()),
                    _ => Ok(()),
                });
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(policy) = &self.confine {
            let confinement = landlock::Confinement::new(policy)?;
            // SAFETY: `enter` only makes system calls.
            unsafe { command.pre_exec(move || confinement.enter()) };
        }
        #[cfg(not(target_os = "linux"))]
        if self.confine.is_some() {
            return Err(io::Error::other("this command runs only through spawn"));
        }
        Ok(command)
    }

    /// Run it and capture its output.
    pub fn output(&self) -> io::Result<Output> {
        self.command()?.stdin(Stdio::null()).output()
    }

    /// Run it with its output on stderr (stdout may be pi's, piped somewhere).
    pub fn status(&self) -> io::Result<ExitStatus> {
        let mut command = self.command()?;
        command.stdout(Stdio::from(io::stderr()));
        if self.stdin.is_some() {
            command.stdin(Stdio::piped());
        }
        let mut child = command.spawn()?;
        if let (Some(input), Some(mut pipe)) = (&self.stdin, child.stdin.take()) {
            // An error here means the command stopped reading; its exit
            // status says why.
            let _ = pipe.write_all(input.as_bytes());
        }
        child.wait()
    }

    /// Hand the terminal over to it. On Unix this process becomes the
    /// command, and the call returns only if that fails. Windows cannot
    /// replace a process, so there pibox runs the command, waits for it and
    /// exits with its code: still nothing runs or is cleaned up afterwards.
    pub fn exec(&self) -> io::Error {
        #[cfg(unix)]
        {
            match self.command() {
                Ok(mut command) => command.exec(),
                Err(e) => e,
            }
        }
        #[cfg(windows)]
        {
            match self.command().and_then(|mut c| {
                console::leave_ctrl_c_to_children();
                c.status()
            }) {
                Ok(status) => std::process::exit(status.code().unwrap_or(1)),
                Err(err) => err,
            }
        }
    }

    /// Start it on this terminal, for a caller that has something to do when
    /// it ends.
    pub fn spawn(&self) -> io::Result<Running> {
        #[cfg(windows)]
        {
            console::leave_ctrl_c_to_children();
            if let Some(policy) = &self.confine {
                return Ok(Running::Sandbox(windows::spawn(self, policy)?));
            }
        }
        Ok(Running::Child {
            child: self.command()?.spawn()?,
            #[cfg(unix)]
            session: self.new_session,
            #[cfg(unix)]
            size: terminal_size(),
        })
    }

    /// The command line, quoted for a POSIX shell. Values passed through the
    /// environment are not shown.
    pub fn display(&self) -> String {
        std::iter::once(&self.program)
            .chain(&self.args)
            .map(|a| shell_quote(a))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// What the user or the system asked this process for, as signals.
pub struct Signals {
    /// To end (SIGTERM, or SIGHUP when the terminal closes).
    pub stop: std::sync::atomic::AtomicBool,
    /// Ctrl-C.
    pub interrupt: std::sync::atomic::AtomicBool,
}

/// Takes these signals over, as ending at once would leave what runs in the
/// sandbox, and its server, behind. Nothing is set on Windows.
pub fn signals() -> &'static Signals {
    use std::sync::atomic::AtomicBool;
    static SIGNALS: Signals = Signals {
        stop: AtomicBool::new(false),
        interrupt: AtomicBool::new(false),
    };
    #[cfg(unix)]
    {
        use std::sync::atomic::Ordering::Relaxed;
        extern "C" fn handler(signal: i32) {
            let flag = if signal == libc::SIGINT {
                &SIGNALS.interrupt
            } else {
                &SIGNALS.stop
            };
            flag.store(true, Relaxed);
        }
        let handler: extern "C" fn(i32) = handler;
        for signal in [libc::SIGTERM, libc::SIGHUP, libc::SIGINT] {
            // SAFETY: the handler only stores to an atomic.
            unsafe { libc::signal(signal, handler as libc::sighandler_t) };
        }
    }
    &SIGNALS
}

/// A started [`Invocation`].
pub enum Running {
    Child {
        child: Child,
        /// It leads a session of its own.
        #[cfg(unix)]
        session: bool,
        /// The terminal's size it was last told of.
        #[cfg(unix)]
        size: Option<(u16, u16)>,
    },
    #[cfg(windows)]
    Sandbox(windows::Process),
}

impl Running {
    /// The exit code, once it has ended.
    pub fn try_wait(&mut self) -> io::Result<Option<i32>> {
        match self {
            Self::Child { child, .. } => Ok(child.try_wait()?.map(|s| s.code().unwrap_or(1))),
            #[cfg(windows)]
            Self::Sandbox(p) => p.wait(std::time::Duration::ZERO),
        }
    }

    /// Passes on what the terminal tells only its own session: that Ctrl-C was
    /// pressed (`interrupt`) or the size changed. To be called regularly.
    pub fn follow_terminal(&mut self, interrupt: bool) {
        #[cfg(unix)]
        if let Self::Child {
            child,
            session: true,
            size,
        } = self
        {
            let id = child.id() as i32;
            // SAFETY: plain system calls; the child has not been waited for,
            // so the id is still its own.
            unsafe {
                if interrupt {
                    libc::kill(-id, libc::SIGINT);
                }
                let now = terminal_size();
                if now != *size {
                    *size = now;
                    libc::kill(-id, libc::SIGWINCH);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = interrupt;
    }

    /// Asks it to end, and makes it after `wait`. On Windows it ends at once.
    pub fn stop(&mut self, wait: std::time::Duration) {
        match self {
            Self::Child { child, .. } => {
                #[cfg(unix)]
                {
                    // SAFETY: as above.
                    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
                    let end = std::time::Instant::now() + wait;
                    while std::time::Instant::now() < end {
                        if !matches!(child.try_wait(), Ok(None)) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
            }
            #[cfg(windows)]
            Self::Sandbox(p) => p.end(),
        }
        #[cfg(not(unix))]
        let _ = wait;
    }
}

#[cfg(unix)]
fn terminal_size() -> Option<(u16, u16)> {
    // SAFETY: the call fills in the structure it is given.
    unsafe {
        let mut size: libc::winsize = std::mem::zeroed();
        (libc::ioctl(1, libc::TIOCGWINSZ, &mut size) == 0).then_some((size.ws_col, size.ws_row))
    }
}

/// Ctrl-C in a Windows console goes to every program attached to it. Docker
/// decides what it does to the container; pibox, waiting for docker, ignores
/// it rather than exit from under it.
#[cfg(windows)]
mod console {
    type Handler = unsafe extern "system" fn(u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<Handler>, add: i32) -> i32;
    }

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;

    unsafe extern "system" fn ignore_interrupts(event: u32) -> i32 {
        i32::from(event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT)
    }

    pub fn leave_ctrl_c_to_children() {
        // SAFETY: the handler is a function that lives as long as the
        // process and only looks at its argument.
        unsafe { SetConsoleCtrlHandler(Some(ignore_interrupts), 1) };
    }
}

pub fn shell_quote(arg: &str) -> String {
    let safe = |c: char| c.is_ascii_alphanumeric() || "@%+=:,./_-".contains(c);
    if !arg.is_empty() && arg.chars().all(safe) {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        assert_eq!(shell_quote("--name"), "--name");
        assert_eq!(shell_quote("type=bind,source=/a"), "type=bind,source=/a");
        assert_eq!(shell_quote("fix the test"), "'fix the test'");
        assert_eq!(shell_quote("it's"), r"'it'\''s'");
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("{{.Id}}"), "'{{.Id}}'");
    }

    #[test]
    fn unknown_runtimes_are_errors() {
        let env = |_: &str| None;
        assert!(select("docker", &env).is_ok());
        assert!(select("podman", &env).is_err());
        assert!(select("lxc", &env).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn status_feeds_stdin_and_reports_the_exit_code() {
        let mut ok = Invocation::new("sh", ["-c", "test \"$(cat)\" = hello"]);
        ok.stdin = Some("hello".into());
        assert!(ok.status().unwrap().success());

        let mut env = Invocation::new("sh", ["-c", "test \"$PIBOX_T\" = 1"]);
        env.env.push(("PIBOX_T".into(), "1".into()));
        assert!(env.status().unwrap().success());

        assert!(
            !Invocation::new("sh", ["-c", "exit 3"])
                .status()
                .unwrap()
                .success()
        );
    }
}
