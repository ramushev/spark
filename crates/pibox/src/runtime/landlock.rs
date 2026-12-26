//! The Linux side of the built-in sandbox: Landlock for files, seccomp for what Landlock does not cover.

use std::ffi::CString;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use super::native::Policy;

/// Folders of the system that programs read. `/run`, `/var`, `/home`, `/tmp` and `/mnt` are not here: they hold
/// users' files and the sockets of services.
const SYSTEM: &[&str] = &[
    "/bin",
    "/etc",
    "/gnu",
    "/lib",
    "/lib32",
    "/lib64",
    "/nix/store",
    "/opt",
    "/proc",
    "/run/current-system",
    // Where /etc/resolv.conf may point.
    "/mnt/wsl/resolv.conf",
    "/run/NetworkManager/resolv.conf",
    "/run/resolvconf",
    "/run/systemd/resolve",
    "/sbin",
    "/sys",
    "/usr",
    "/var/lib/dpkg",
];
const DEVICES: &[&str] = &[
    "/dev/full",
    "/dev/null",
    "/dev/random",
    "/dev/tty",
    "/dev/urandom",
    "/dev/zero",
];

// linux/landlock.h
const EXECUTE: u64 = 1;
const WRITE_FILE: u64 = 1 << 1;
const READ_FILE: u64 = 1 << 2;
const READ_DIR: u64 = 1 << 3;
const TRUNCATE: u64 = 1 << 14;
/// Every file right of version 3.
const ALL: u64 = (1 << 15) - 1;
/// The rights a rule on a file, not a folder, may have.
const OF_FILES: u64 = EXECUTE | WRITE_FILE | READ_FILE | TRUNCATE;
const SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1;
const SCOPE_SIGNAL: u64 = 1 << 1;

#[repr(C)]
struct RulesetAttr {
    access_fs: u64,
    access_net: u64,
    scoped: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed: u64,
    parent: i32,
}

fn check(result: libc::c_long) -> io::Result<libc::c_long> {
    if result < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(result)
    }
}

/// A prepared sandbox. Built before the fork, as `enter` runs after it, where nothing may allocate.
pub struct Confinement {
    rules: OwnedFd,
    filter: Vec<libc::sock_filter>,
}

impl Confinement {
    pub fn new(policy: &Policy) -> io::Result<Self> {
        // SAFETY: with no attribute and flag 1 the call only returns the version.
        let version = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                std::ptr::null::<RulesetAttr>(),
                0usize,
                1u32,
            )
        };
        if version < 3 {
            // Before version 3 any file could be emptied.
            return Err(io::Error::other(
                "it needs Linux 6.2 or later with Landlock enabled",
            ));
        }
        let attr = RulesetAttr {
            access_fs: ALL,
            access_net: 0,
            scoped: if version >= 6 {
                SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL
            } else {
                0
            },
        };
        // Older kernels know only the first field.
        let size = if version >= 6 {
            size_of::<RulesetAttr>()
        } else {
            8
        };
        // SAFETY: `attr` is valid for `size` bytes, and the result is a new descriptor (close-on-exec).
        let rules = unsafe {
            let fd = check(libc::syscall(
                libc::SYS_landlock_create_ruleset,
                &attr as *const RulesetAttr,
                size,
                0u32,
            ))?;
            OwnedFd::from_raw_fd(fd as i32)
        };
        let c = Self {
            rules,
            filter: filter(),
        };
        let read = EXECUTE | READ_FILE | READ_DIR;
        for path in SYSTEM {
            c.allow(Path::new(path), read)?;
        }
        for path in DEVICES {
            c.allow(Path::new(path), READ_FILE | WRITE_FILE | TRUNCATE)?;
        }
        for path in &policy.read {
            c.allow(path, read)?;
        }
        for path in &policy.write {
            c.allow(path, ALL)?;
        }
        Ok(c)
    }

    /// Allows `rights` on `path` and below it. A path that does not exist or cannot be opened stays refused.
    fn allow(&self, path: &Path, rights: u64) -> io::Result<()> {
        let name = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: a NUL-terminated name; the descriptor is owned from here on.
        let file = unsafe {
            let fd = libc::open(name.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
            if fd < 0 {
                return Ok(());
            }
            std::fs::File::from_raw_fd(fd)
        };
        let is_dir = file.metadata()?.is_dir();
        let rule = PathBeneathAttr {
            allowed: if is_dir { rights } else { rights & OF_FILES },
            parent: file.as_raw_fd(),
        };
        // SAFETY: rule type 1 takes this structure, which the kernel copies.
        check(unsafe {
            libc::syscall(
                libc::SYS_landlock_add_rule,
                self.rules.as_raw_fd(),
                1u32,
                &rule as *const PathBeneathAttr,
                0u32,
            )
        })?;
        Ok(())
    }

    /// Confines the calling process and all it will start, for good.
    pub fn enter(&self) -> io::Result<()> {
        let program = libc::sock_fprog {
            len: self.filter.len() as u16,
            filter: self.filter.as_ptr() as *mut _,
        };
        // SAFETY: plain system calls; `program` points into `self`.
        unsafe {
            check(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) as _)?;
            check(libc::syscall(
                libc::SYS_landlock_restrict_self,
                self.rules.as_raw_fd(),
                0u32,
            ))?;
            check(libc::prctl(
                libc::PR_SET_SECCOMP,
                libc::SECCOMP_MODE_FILTER,
                &program as *const libc::sock_fprog,
            ) as _)?;
        }
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
const ARCH: u32 = 0xc000_003e;
#[cfg(target_arch = "aarch64")]
const ARCH: u32 = 0xc000_00b7;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("the built-in sandbox knows x86_64 and aarch64");

/// Landlock does not cover connecting to a Unix socket by its path, and Docker, systemd or an SSH agent behind one
/// would act outside the sandbox. So no Unix sockets (`socketpair` stays), and no io_uring, which opens sockets past
/// this filter. The keyrings are the user's.
fn filter() -> Vec<libc::sock_filter> {
    let op = |code: u32, k: u32, jt: u8, jf: u8| libc::sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    };
    let load = |offset: u32| op(libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, offset, 0, 0);
    let ret = |what: u32| op(libc::BPF_RET | libc::BPF_K, what, 0, 0);
    // Runs the next instruction if equal, else skips it.
    let equal = |k: u32| op(libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K, k, 0, 1);
    let refuse = ret(libc::SECCOMP_RET_ERRNO | libc::EPERM as u32);
    let allow = ret(libc::SECCOMP_RET_ALLOW);

    // struct seccomp_data: the call's number at 0, the architecture at 4, the first argument at 16.
    let mut f = vec![
        load(4),
        op(libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K, ARCH, 1, 0),
        // 32-bit programs have other call numbers.
        ret(libc::SECCOMP_RET_KILL_PROCESS),
        load(0),
    ];
    if cfg!(target_arch = "x86_64") {
        // The x32 numbers.
        f.push(op(
            libc::BPF_JMP | libc::BPF_JGE | libc::BPF_K,
            0x4000_0000,
            0,
            1,
        ));
        f.push(refuse);
    }
    for call in [
        libc::SYS_io_uring_setup,
        libc::SYS_keyctl,
        libc::SYS_add_key,
        libc::SYS_request_key,
    ] {
        f.extend([equal(call as u32), refuse]);
    }
    f.extend([
        op(
            libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K,
            libc::SYS_socket as u32,
            1,
            0,
        ),
        allow,
        load(16),
    ]);
    for family in [libc::AF_INET, libc::AF_INET6, libc::AF_NETLINK] {
        f.extend([equal(family as u32), allow]);
    }
    f.push(refuse);
    f
}
