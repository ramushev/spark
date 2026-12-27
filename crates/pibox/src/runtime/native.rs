//! pi directly on this machine, in a sandbox made with what the system offers: Seatbelt on macOS, Landlock
//! and seccomp on Linux, an AppContainer on Windows. Nothing has to be installed.
//!
//! The agent can write the project and a home folder of its own. Of the user's files it can read those two and the
//! folders programs are installed in; the system's files are readable. It cannot reach local services through their
//! sockets or, on macOS, through Mach ports, which would run commands for it outside the sandbox (Docker, systemd,
//! launchd). The IP network is open, as in the container.

use std::path::{Path, PathBuf};

use super::{Invocation, RunSpec, Runtime};
use crate::error::{Error, Result};
use crate::image::ImageSpec;

/// Folders in the user's home that hold language toolchains and nothing private. The folders on `PATH` are added.
const TOOLS: &[&str] = &[
    ".asdf",
    ".local/share/fnm",
    ".local/share/mise/installs",
    ".local/share/uv/python",
    ".local/share/uv/tools",
    ".nvm/versions",
    ".pyenv/versions",
    ".rbenv/versions",
    ".rustup",
    ".sdkman/candidates",
    ".volta/tools",
];

/// Variables taken over from this shell. The others may hold secrets and stay out.
#[cfg(not(windows))]
const KEPT_ENV: &[&str] = &["LANG", "LC_ALL", "LC_CTYPE", "USER", "LOGNAME"];
#[cfg(windows)]
const KEPT_ENV: &[&str] = &[
    "SystemRoot",
    "SystemDrive",
    "windir",
    "ComSpec",
    "PATHEXT",
    "OS",
    "ProgramData",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramW6432",
    "CommonProgramFiles",
    "CommonProgramFiles(x86)",
    "CommonProgramW6432",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "USERNAME",
];

/// Code that Bun, and so pi, runs first in the Windows sandbox, and its place in the home folder.
pub const REALPATH: &str = include_str!("realpath.js");
pub const REALPATH_FILE: &str = ".realpath.cjs";

/// `BUN_OPTIONS` that loads `file`. Quoted as a whole, the only way Bun takes a path with spaces.
fn preload(file: &Path) -> String {
    let file = file.to_string_lossy().replace('\\', "/");
    format!("\"--preload={file}\"")
}

/// What a sandboxed command may do with files. Everything else is refused.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Policy {
    /// Readable, besides the system's folders.
    pub read: Vec<PathBuf>,
    /// Readable and writable.
    pub write: Vec<PathBuf>,
    /// The folder pibox keeps its data in, never readable as a whole.
    pub data: PathBuf,
}

pub struct Native {
    /// The unpacked release of pi.
    pi: PathBuf,
    /// Where pibox keeps its data.
    data: PathBuf,
    user_home: Option<PathBuf>,
    path: String,
    #[cfg(windows)]
    tunnel: Option<super::windows::Tunnel>,
}

impl Native {
    pub fn new(pi: PathBuf, data: PathBuf, env: &impl Fn(&str) -> Option<String>) -> Result<Self> {
        if !cfg!(any(target_os = "macos", target_os = "linux", windows)) {
            return Err(Error::new(
                "the built-in sandbox needs macOS, Linux or Windows; use --sandbox docker here",
            ));
        }
        Ok(Self {
            pi: real(&pi),
            data: real(&data),
            user_home: crate::config::home_dir(env).map(|h| real(&h)),
            path: env("PATH").unwrap_or_default(),
            #[cfg(windows)]
            tunnel: None,
        })
    }

    /// The address under which pi reaches the server at `base`. On Windows requests go through pibox, as the sandbox
    /// has no way to this machine's own addresses.
    #[cfg_attr(not(windows), allow(unused_variables))]
    pub fn route(&mut self, project: &str, base: &str) -> Result<String> {
        #[cfg(windows)]
        if let Some(host) = base.strip_prefix("http://") {
            let host = host.trim_end_matches('/');
            let host = match host.rsplit_once(':') {
                Some((_, p)) if p.parse::<u16>().is_ok() => host.to_string(),
                _ => format!("{host}:80"),
            };
            let t = super::windows::Tunnel::open(&real(Path::new(project)), host)
                .map_err(|e| Error::new(format!("cannot connect the sandbox: {e}")))?;
            let url = format!("http://127.0.0.1:{}", t.port);
            self.tunnel = Some(t);
            return Ok(url);
        }
        Ok(base.to_string())
    }

    fn policy(&self, project: &str, home: &str) -> Policy {
        let mut read = vec![self.pi.clone()];
        if let Some(home) = &self.user_home {
            read.extend(TOOLS.iter().map(|t| real(&home.join(t))));
            // A folder that holds the home folder is no folder of programs.
            read.extend(
                std::env::split_paths(&self.path)
                    .filter(|p| p.is_absolute())
                    .map(|p| real(&p))
                    .filter(|p| !home.starts_with(p) && !self.data.starts_with(p))
                    // Only links to Store apps, which the sandbox cannot start.
                    .filter(|p| !p.ends_with("Microsoft/WindowsApps")),
            );
        }
        read.retain(|p| p.is_dir());
        read.sort();
        read.dedup();
        Policy {
            read,
            write: vec![real(Path::new(project)), real(Path::new(home))],
            data: self.data.clone(),
        }
    }

    /// `command` under `policy`.
    fn confined(&self, policy: Policy, command: &[String]) -> Invocation {
        let mut run = if cfg!(target_os = "macos") {
            let mut args = vec![
                "-p".to_string(),
                profile(&policy, &terminals()),
                "--".into(),
            ];
            args.extend_from_slice(command);
            Invocation::new("/usr/bin/sandbox-exec", args)
        } else if cfg!(windows) {
            // This program again, as the helper in the sandbox (`windows::helper`).
            let exe = std::env::current_exe().map(|p| p.to_string_lossy().into_owned());
            let mut run = Invocation::new(
                &exe.unwrap_or_default(),
                std::iter::once(super::HELPER.to_string()).chain(command.iter().cloned()),
            );
            run.confine = Some(policy);
            run
        } else {
            let mut run = Invocation::new(&command[0], command[1..].iter().cloned());
            run.confine = Some(policy);
            run
        };
        run.clear_env = true;
        // Without the user's terminal as its controlling one, a command cannot type into it (TIOCSTI).
        run.new_session = true;
        run
    }

    /// Checks in a sandbox like the session's that the kernel refuses what it should. A sandbox that does not hold is
    /// an error: pi never runs without one.
    pub fn check(&self, project: &str, home: &str) -> Result<()> {
        let secret = self.data.join("sandbox-check");
        std::fs::write(&secret, "not for the sandbox\n")
            .map_err(|e| Error::new(format!("cannot write {}: {e}", secret.display())))?;
        #[cfg(windows)]
        {
            let secret = secret.to_string_lossy().into_owned();
            let command = ["check".into(), secret, project.into(), home.into()];
            let mut run = self.confined(self.policy(project, home), &command);
            run.env = self.env(home).into_iter().collect();
            run.dir = Some(project.into());
            let policy = run.confine.clone().unwrap_or_default();
            let code = super::windows::spawn(&run, &policy)
                .and_then(|mut p| p.wait(std::time::Duration::from_secs(60)));
            let why = match code {
                Ok(Some(0)) => return Ok(()),
                Ok(Some(code)) => super::windows::problem(code),
                Ok(None) => "the check did not end".into(),
                Err(e) => e.to_string(),
            };
            Err(broken(&why))
        }
        #[cfg(not(windows))]
        self.check_with_shell(&secret, project, home)
    }

    #[cfg(not(windows))]
    fn check_with_shell(&self, secret: &Path, project: &str, home: &str) -> Result<()> {
        let script = r#"PATH=/usr/bin:/bin
            ls "$2" >/dev/null || { echo "the project cannot be read" >&2; exit 1; }
            t="$3/.sandbox-check-$$"
            { : > "$t" && rm "$t"; } || { echo "the home folder cannot be written" >&2; exit 1; }
            if cat "$1" >/dev/null 2>&1; then echo "it can read files it should not" >&2; exit 1; fi
            if (echo x >> "$1") 2>/dev/null; then echo "it can write files it should not" >&2; exit 1; fi
            echo held"#;
        let secret = secret.to_string_lossy();
        let command = ["/bin/sh", "-c", script, "sh", &secret, project, home].map(String::from);
        let run = self.confined(self.policy(project, home), &command);
        let fail = |why: &str| Err(broken(why));
        match run.output() {
            Ok(o) if o.status.success() && o.stdout == b"held\n" => Ok(()),
            Ok(o) if !o.stderr.is_empty() => fail(&String::from_utf8_lossy(&o.stderr)),
            Ok(o) => fail(&o.status.to_string()),
            Err(e) => fail(&e.to_string()),
        }
    }

    /// The variables of every command in the sandbox.
    fn env(&self, home: &str) -> std::collections::BTreeMap<String, String> {
        let host = |name: &str| std::env::var(name).ok();
        let home = real(Path::new(home));
        let at = |p: &str| {
            let p = if cfg!(windows) {
                p.replace('/', "\\")
            } else {
                p.into()
            };
            let p = home.join(p).to_string_lossy().into_owned();
            p.trim_end_matches(['/', '\\']).to_string()
        };
        let mut env: std::collections::BTreeMap<String, String> = KEPT_ENV
            .iter()
            .filter_map(|n| Some((n.to_string(), host(n)?)))
            .collect();
        // Where npm -g, cargo install and the others put programs.
        let own: &[&str] = if cfg!(windows) {
            &[".npm-global", ".cargo/bin", "go/bin"]
        } else {
            &[".npm-global/bin", ".local/bin", ".cargo/bin", "go/bin"]
        };
        let path = std::env::join_paths(
            own.iter()
                .map(|p| PathBuf::from(at(p)))
                .chain(std::env::split_paths(&self.path).filter(|p| p.is_absolute())),
        );
        let mut set = |name: &str, value: String| {
            env.insert(name.into(), value);
        };
        set("HOME", at(""));
        set(
            "PATH",
            path.map_or_else(|_| self.path.clone(), |p| p.to_string_lossy().into_owned()),
        );
        set("NPM_CONFIG_PREFIX", at(".npm-global"));
        set("CARGO_HOME", at(".cargo"));
        set("PI_SKIP_VERSION_CHECK", "1".into());
        if cfg!(windows) {
            set("USERPROFILE", at(""));
            set("APPDATA", at("AppData/Roaming"));
            set("LOCALAPPDATA", at("AppData/Local"));
            set("TEMP", at("tmp"));
            set("TMP", at("tmp"));
            set("BUN_OPTIONS", preload(&home.join(REALPATH_FILE)));
        } else {
            set("TMPDIR", at("tmp"));
            set("SHELL", "/bin/bash".into());
        }
        // rustup finds its toolchains through HOME, which is another folder here.
        let rustup = host("RUSTUP_HOME")
            .map(PathBuf::from)
            .or_else(|| Some(self.user_home.as_ref()?.join(".rustup")));
        if let Some(dir) = rustup.filter(|d| d.is_dir()) {
            set("RUSTUP_HOME", dir.to_string_lossy().into_owned());
        }
        env
    }
}

fn broken(why: &str) -> Error {
    Error::new(format!(
        "the built-in sandbox does not work here ({}). pi was not started; --sandbox docker uses Docker instead.",
        why.trim()
    ))
}

impl Runtime for Native {
    fn name(&self) -> &'static str {
        "built-in sandbox"
    }

    fn host_alias(&self) -> &'static str {
        "127.0.0.1"
    }

    fn native(&self) -> Option<&Native> {
        Some(self)
    }

    fn native_mut(&mut self) -> Option<&mut Native> {
        Some(self)
    }

    // There is no container network and no image.
    fn probe(&self) -> Invocation {
        Invocation::new::<String>("true", [])
    }
    fn host_addresses(&self) -> Invocation {
        Invocation::new::<String>("true", [])
    }
    fn image_exists(&self, _: &str) -> Invocation {
        Invocation::new::<String>("true", [])
    }
    fn build(&self, _: &ImageSpec, _: bool) -> Invocation {
        Invocation::new::<String>("true", [])
    }

    fn run(&self, spec: &RunSpec) -> Invocation {
        let mut command = spec.command.clone();
        if command[0] == "pi" {
            let exe = if cfg!(windows) { "pi.exe" } else { "pi" };
            command[0] = self.pi.join(exe).to_string_lossy().into_owned();
        }
        #[cfg(windows)]
        {
            let (port, pipe) = match &self.tunnel {
                Some(t) => (t.port.to_string(), t.pipe.clone()),
                None => ("0".into(), "-".into()),
            };
            command.splice(0..0, ["run".to_string(), port, pipe]);
        }
        let mut run = self.confined(self.policy(&spec.project, &spec.home), &command);
        run.dir = Some(spec.workdir.clone());

        let host = |name: &str| std::env::var(name).ok();
        let mut env = self.env(&spec.home);
        for (name, value) in &spec.env {
            if let Some(v) = value.clone().or_else(|| host(name)) {
                env.insert(name.clone(), v);
            }
        }
        run.env = env.into_iter().collect();
        run
    }
}

/// `path` with its symlinks resolved, which is what the kernel compares.
fn real(path: &Path) -> PathBuf {
    crate::session::canonical(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The terminals this process was started on.
fn terminals() -> Vec<String> {
    let mut names = Vec::new();
    #[cfg(unix)]
    for fd in 0..3 {
        let mut b = [0 as libc::c_char; 128];
        // SAFETY: the buffer and its length belong together; on success it holds a NUL-terminated name.
        if unsafe { libc::ttyname_r(fd, b.as_mut_ptr(), b.len()) } == 0 {
            let name = unsafe { std::ffi::CStr::from_ptr(b.as_ptr()) };
            names.push(name.to_string_lossy().into_owned());
        }
    }
    names.sort();
    names.dedup();
    names
}

/// The Seatbelt profile. The last rule that matches decides.
fn profile(policy: &Policy, terminals: &[String]) -> String {
    let quote = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let paths = |kind: &str, list: &[PathBuf]| -> String {
        list.iter()
            .map(|p| format!(" ({kind} {})", quote(&p.to_string_lossy())))
            .collect()
    };
    let mut p = String::from(BASE_PROFILE);
    p += &format!(
        "(deny file-read* file-map-executable{})\n(allow file-read-metadata)\n",
        paths("subpath", std::slice::from_ref(&policy.data))
    );
    if !policy.read.is_empty() {
        p += &format!(
            "(allow file-read* file-map-executable{})\n",
            paths("subpath", &policy.read)
        );
    }
    let write = paths("subpath", &policy.write);
    p += &format!("(allow file-read* file-map-executable file-write*{write})\n");
    // Unix sockets of the agent's own programs.
    if let Some(home) = policy.write.last() {
        p += &format!(
            "(allow network*{})\n",
            paths("subpath", std::slice::from_ref(home))
        );
    }
    for t in terminals {
        p += &format!(
            "(allow file-read* file-write* file-ioctl (literal {}))\n",
            quote(t)
        );
    }
    p
}

const BASE_PROFILE: &str = r#"(version 1)
(deny default)
(allow process-exec process-fork)
(allow signal (target same-sandbox))
(allow process-info* (target same-sandbox))
(allow sysctl-read)
(allow ipc-posix-sem)
; Names, certificates and network settings. No launchd, Launch Services, Apple Events or keychain.
(allow mach-lookup
  (global-name "com.apple.system.opendirectoryd.libinfo")
  (global-name "com.apple.system.opendirectoryd.membership")
  (global-name "com.apple.system.notification_center")
  (global-name "com.apple.system.logger")
  (global-name "com.apple.logd")
  (global-name "com.apple.bsd.dirhelper")
  (global-name "com.apple.dnssd.service")
  (global-name "com.apple.networkd")
  (global-name "com.apple.trustd")
  (global-name "com.apple.trustd.agent")
  (global-name "com.apple.SystemConfiguration.DNSConfiguration")
  (global-name "com.apple.SystemConfiguration.configd"))
(allow ipc-posix-shm-read* (ipc-posix-name "apple.shm.notification_center"))
; IP only: a Unix socket may belong to Docker or an SSH agent.
(allow network-outbound (remote ip))
(allow network-inbound (local ip))
(allow network-bind (local ip))
(allow network-outbound (literal "/private/var/run/mDNSResponder"))
(allow system-socket (require-all (socket-domain AF_SYSTEM) (socket-protocol 2)))
; The system is readable; users' files, other disks and temporary files are not.
(allow file-read* file-map-executable)
(deny file-read* file-map-executable
  (subpath "/Users") (subpath "/Volumes") (subpath "/Library/Keychains")
  (subpath "/private/tmp") (subpath "/private/var/tmp") (subpath "/private/var/folders")
  (subpath "/private/var/root") (subpath "/dev"))
(allow file-read* (literal "/dev"))
(allow file-read* file-write-data file-ioctl
  (literal "/dev/null") (literal "/dev/zero") (literal "/dev/random") (literal "/dev/urandom")
  (literal "/dev/tty") (literal "/dev/dtracehelper") (subpath "/dev/fd"))
; Terminals the agent's programs open for themselves, not the user's others.
(allow pseudo-tty)
(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))
(allow file-read* file-write* file-ioctl
  (require-all (regex #"^/dev/ttys[0-9]+$") (extension "com.apple.sandbox.pty")))
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_is_one_quoted_flag() {
        assert_eq!(
            preload(Path::new(r"C:\Users\A B\.realpath.cjs")),
            r#""--preload=C:/Users/A B/.realpath.cjs""#
        );
    }

    #[cfg(unix)]
    fn native(home: &Path, path: &str) -> Native {
        let (home, path) = (home.to_string_lossy().into_owned(), path.to_string());
        let env = move |n: &str| match n {
            "HOME" => Some(home.clone()),
            "PATH" => Some(path.clone()),
            _ => None,
        };
        let data = Path::new(&env("HOME").unwrap()).join("data");
        Native::new(data.join("pi"), data, &env).unwrap()
    }

    #[test]
    #[cfg(unix)]
    fn only_program_folders_of_the_home_are_readable() {
        let home = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("pibox-native-{}", std::process::id()));
        for d in ["bin", ".rustup", ".ssh", "data/pi", "app", "data/home"] {
            std::fs::create_dir_all(home.join(d)).unwrap();
        }
        let h = home.to_str().unwrap();
        let parent = home.parent().unwrap().display();
        let n = native(&home, &format!("{h}/bin:{h}:{parent}:/:relative:{h}/none"));
        let p = n.policy(&format!("{h}/app"), &format!("{h}/data/home"));
        let want = [".rustup", "bin", "data/pi"].map(|d| home.join(d));
        assert_eq!(p.read, want);
        assert_eq!(p.write, [home.join("app"), home.join("data/home")]);
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    fn profile_paths_are_quoted() {
        let policy = Policy {
            read: vec![],
            write: vec!["/a\"b\\c".into()],
            data: "/d".into(),
        };
        let p = profile(&policy, &["/dev/ttys001".into()]);
        assert!(p.contains(r#"(subpath "/a\"b\\c")"#), "{p}");
        assert!(p.contains(r#"file-ioctl (literal "/dev/ttys001")"#));
        // What the user's data is refused by comes before what the project is allowed by.
        assert!(p.find("(subpath \"/d\")").unwrap() < p.find("file-write* (subpath").unwrap());
    }

    /// macOS compiles the profile (without applying it, which a sandboxed test run may not).
    #[test]
    #[cfg(target_os = "macos")]
    fn macos_accepts_the_profile() {
        use std::ffi::{CStr, CString, c_char, c_void};
        unsafe extern "C" {
            fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
            fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        type Compile =
            unsafe extern "C" fn(*const c_char, *const c_void, *mut *mut c_char) -> *mut c_void;
        let policy = Policy {
            read: vec!["/r".into()],
            write: vec!["/w \"x\"".into(), "/h".into()],
            data: "/d".into(),
        };
        let compile = |text: &str| {
            let text = CString::new(text).unwrap();
            let mut err = std::ptr::null_mut();
            // SAFETY: the function has this signature in every libsandbox; the strings outlive the call.
            unsafe {
                let lib = dlopen(c"/usr/lib/libsandbox.1.dylib".as_ptr(), 1);
                assert!(!lib.is_null());
                let f = dlsym(lib, c"sandbox_compile_string".as_ptr());
                assert!(!f.is_null());
                let f: Compile = std::mem::transmute(f);
                if f(text.as_ptr(), std::ptr::null(), &mut err).is_null() {
                    return Err(CStr::from_ptr(err).to_string_lossy().into_owned());
                }
            }
            Ok(())
        };
        assert_eq!(compile(&profile(&policy, &["/dev/ttys001".into()])), Ok(()));
        assert!(compile("(version 1)(allow no-such-operation)").is_err());
    }
}
