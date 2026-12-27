//! The Windows side of the built-in sandbox: an AppContainer, which Windows 10 and later have built in.
//!
//! A process in an AppContainer opens only files that name the container (or all containers, as Windows and Program
//! Files do) in their permissions. So the project's folder gets an entry for the container of that project, and pi, its
//! home and the folders of programs one for a capability that every such container holds. The entries stay: they give
//! nothing to anyone else, and the next start finds them.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::net::{TcpListener, TcpStream};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::process::{Command, Stdio};
use std::ptr::{null, null_mut};
use std::time::Duration;

use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Security::Authorization::*;
use windows_sys::Win32::Security::Isolation::*;
use windows_sys::Win32::Security::*;
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::Console::*;
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Pipes::*;
use windows_sys::Win32::System::Threading::*;

use super::native::{Policy, REALPATH_FILE};
use super::{Invocation, relay};

const READ: u32 = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
const CHANGE: u32 = READ | FILE_GENERIC_WRITE | DELETE | FILE_DELETE_CHILD;

fn wide(s: impl AsRef<OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain([0]).collect()
}

fn ok(result: windows_sys::core::BOOL) -> io::Result<()> {
    if result == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// For the calls that return an error code.
fn code(result: u32) -> io::Result<()> {
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(result as i32))
    }
}

/// Memory the system allocated with `LocalAlloc`.
struct Local(*mut core::ffi::c_void);
impl Drop for Local {
    fn drop(&mut self) {
        // SAFETY: allocated by the system for this value alone.
        unsafe { LocalFree(self.0) };
    }
}

fn sid(text: &str) -> io::Result<Local> {
    let mut p: PSID = null_mut();
    // SAFETY: a NUL-terminated string and a place for the result.
    ok(unsafe { ConvertStringSidToSidW(wide(text).as_ptr(), &mut p) })?;
    Ok(Local(p))
}

/// # Safety
/// `p` is a valid SID.
unsafe fn sid_text(p: PSID) -> io::Result<String> {
    let mut s = null_mut();
    ok(unsafe { ConvertSidToStringSidW(p, &mut s) })?;
    let _free = Local(s.cast());
    let mut n = 0;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    Ok(String::from_utf16_lossy(unsafe {
        std::slice::from_raw_parts(s, n)
    }))
}

/// The container of one project: other projects' containers cannot open its files.
fn container_name(project: &Path) -> String {
    let path = project.to_string_lossy().to_lowercase();
    let hash = path.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    format!("spark.pi.{hash:016x}")
}

fn container(project: &Path) -> io::Result<String> {
    let name = wide(container_name(project));
    let title = wide("Spark pi sandbox");
    let mut p: PSID = null_mut();
    // SAFETY: NUL-terminated strings and a place for the result, which FreeSid frees.
    unsafe {
        let r = CreateAppContainerProfile(
            name.as_ptr(),
            title.as_ptr(),
            title.as_ptr(),
            null(),
            0,
            &mut p,
        );
        // It is there from an earlier start.
        if r < 0 && DeriveAppContainerSidFromAppContainerName(name.as_ptr(), &mut p) < 0 {
            return Err(io::Error::other(format!(
                "Windows did not create an AppContainer (0x{r:08x})"
            )));
        }
        let text = sid_text(p);
        FreeSid(p);
        text
    }
}

/// The capability all containers of this program hold, for the files they share.
fn shared() -> io::Result<String> {
    let name = wide("sparkPiSandbox");
    let (mut groups, mut caps) = (null_mut::<PSID>(), null_mut::<PSID>());
    let (mut n_groups, mut n_caps) = (0, 0);
    // SAFETY: the call fills in two arrays of SIDs; each array and each SID is freed on its own.
    unsafe {
        ok(DeriveCapabilitySidsFromName(
            name.as_ptr(),
            &mut groups,
            &mut n_groups,
            &mut caps,
            &mut n_caps,
        ))?;
        let _arrays = (Local(groups.cast()), Local(caps.cast()));
        let list = |p: *mut PSID, n: u32| (0..n as usize).map(move |i| Local(*p.add(i)));
        let _groups: Vec<Local> = list(groups, n_groups).collect();
        let caps: Vec<Local> = list(caps, n_caps).collect();
        match caps.first() {
            Some(c) => sid_text(c.0),
            None => Err(io::Error::other("Windows gave no capability")),
        }
    }
}

/// Lets `who` open `path`, and what is in it, with the rights of `mask`.
fn grant(path: &Path, who: &str, mask: u32) -> io::Result<()> {
    let flags = if path.is_dir() {
        SUB_CONTAINERS_AND_OBJECTS_INHERIT
    } else {
        NO_INHERITANCE
    };
    let name = wide(path);
    let who = sid(who)?;
    let (mut acl, mut descriptor) = (null_mut::<ACL>(), null_mut());
    // SAFETY: the ACL points into the descriptor, which lives until the end; ACEs are read within their size.
    unsafe {
        code(GetNamedSecurityInfoW(
            name.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            &mut acl,
            null_mut(),
            &mut descriptor,
        ))?;
        let _free = Local(descriptor);
        if acl.is_null() {
            return Err(io::Error::other(
                "its disk keeps no permissions (not NTFS?)",
            ));
        }
        for i in 0..u32::from((*acl).AceCount) {
            let mut ace = null_mut();
            if GetAce(acl, i, &mut ace) == 0 {
                continue;
            }
            let ace = ace.cast::<ACCESS_ALLOWED_ACE>();
            // Type 0 allows.
            if (*ace).Header.AceType == 0
                && u32::from((*ace).Header.AceFlags) & SUB_CONTAINERS_AND_OBJECTS_INHERIT == flags
                && (*ace).Mask & mask == mask
                && EqualSid((&raw mut (*ace).SidStart).cast(), who.0) != 0
            {
                return Ok(());
            }
        }
        let entry = EXPLICIT_ACCESS_W {
            grfAccessPermissions: mask,
            grfAccessMode: GRANT_ACCESS,
            grfInheritance: flags,
            Trustee: TRUSTEE_W {
                pMultipleTrustee: null_mut(),
                MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
                TrusteeForm: TRUSTEE_IS_SID,
                TrusteeType: TRUSTEE_IS_UNKNOWN,
                ptstrName: who.0.cast(),
            },
        };
        let mut new = null_mut::<ACL>();
        code(SetEntriesInAclW(1, &entry, acl, &mut new))?;
        let _new = Local(new.cast());
        code(SetNamedSecurityInfoW(
            name.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION,
            null_mut(),
            null_mut(),
            new,
            null(),
        ))
    }
}

/// `args` as one command line, quoted as the C runtime splits it.
fn command_line<'a>(args: impl IntoIterator<Item = &'a String>) -> String {
    let mut line = String::new();
    for arg in args {
        if !line.is_empty() {
            line.push(' ');
        }
        if !arg.is_empty() && !arg.contains([' ', '\t', '\n', '"']) {
            line += arg;
            continue;
        }
        line.push('"');
        let mut slashes = 0;
        for c in arg.chars() {
            if c == '\\' {
                slashes += 1;
                continue;
            }
            let n = if c == '"' { 2 * slashes + 1 } else { slashes };
            line.extend(std::iter::repeat_n('\\', n));
            slashes = 0;
            line.push(c);
        }
        line.extend(std::iter::repeat_n('\\', 2 * slashes));
        line.push('"');
    }
    line
}

/// A program in the sandbox. Dropping it ends the program and all it started.
pub struct Process {
    process: OwnedHandle,
    job: Option<OwnedHandle>,
    code: Option<i32>,
}

impl Process {
    /// The exit code once it has ended, waiting up to `wait`.
    pub fn wait(&mut self, wait: Duration) -> io::Result<Option<i32>> {
        if self.code.is_none() {
            let h = self.process.as_raw_handle();
            let mut code = 0;
            // SAFETY: the handle is open as long as `self`.
            unsafe {
                match WaitForSingleObject(h, wait.as_millis() as u32) {
                    WAIT_OBJECT_0 => ok(GetExitCodeProcess(h, &mut code))?,
                    WAIT_TIMEOUT => return Ok(None),
                    _ => return Err(io::Error::last_os_error()),
                }
            }
            self.code = Some(code as i32);
            self.end();
        }
        Ok(self.code)
    }

    /// Ends everything in the sandbox, then drops what is typed ahead: a program can put keys into the console that the
    /// user's shell would run afterwards.
    pub fn end(&mut self) {
        if self.job.take().is_some() {
            // SAFETY: plain system calls on this process's console, which may be missing.
            unsafe {
                WaitForSingleObject(self.process.as_raw_handle(), 5000);
                FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.end();
    }
}

/// A job that ends its processes when its handle closes, and keeps them from reading the clipboard.
fn job() -> io::Result<OwnedHandle> {
    // SAFETY: each structure is passed with its own size.
    unsafe {
        let h = CreateJobObjectW(null(), null());
        if h.is_null() {
            return Err(io::Error::last_os_error());
        }
        let job = OwnedHandle::from_raw_handle(h);
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        ok(SetInformationJobObject(
            h,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        ))?;
        let ui = JOBOBJECT_BASIC_UI_RESTRICTIONS {
            UIRestrictionsClass: JOB_OBJECT_UILIMIT_READCLIPBOARD | JOB_OBJECT_UILIMIT_HANDLES,
        };
        ok(SetInformationJobObject(
            h,
            JobObjectBasicUIRestrictions,
            (&raw const ui).cast(),
            size_of_val(&ui) as u32,
        ))?;
        Ok(job)
    }
}

/// Runs `run` in the container of the policy's first writable folder, the project.
pub fn spawn(run: &Invocation, policy: &Policy) -> io::Result<Process> {
    let project = &policy.write[0];
    let (own, all) = (container(project)?, shared()?);
    let explain = |path: &Path| {
        let path = path.display().to_string();
        move |e| io::Error::other(format!("cannot open {path} to the sandbox: {e}"))
    };
    grant(project, &own, CHANGE).map_err(explain(project))?;
    for path in &policy.write[1..] {
        grant(path, &all, CHANGE).map_err(explain(path))?;
    }
    let program = Path::new(&run.program);
    grant(program, &all, READ).map_err(explain(program))?;
    for path in &policy.read {
        // Windows and Program Files are readable already, and only an administrator can change those.
        let _ = grant(path, &all, READ);
    }

    let own = sid(&own)?;
    // The internet, the local network, and the shared files.
    let cap_sids = [sid("S-1-15-3-1")?, sid("S-1-15-3-3")?, sid(&all)?];
    let mut caps = cap_sids.each_ref().map(|c| SID_AND_ATTRIBUTES {
        Sid: c.0,
        Attributes: 4, // SE_GROUP_ENABLED
    });
    let security = SECURITY_CAPABILITIES {
        AppContainerSid: own.0,
        Capabilities: caps.as_mut_ptr(),
        CapabilityCount: caps.len() as u32,
        Reserved: 0,
    };

    let mut line = wide(command_line(
        std::iter::once(&run.program).chain(run.args.iter()),
    ));
    let mut vars: Vec<_> = run.env.iter().collect();
    vars.sort_by_key(|(name, _)| name.to_uppercase());
    let mut env: Vec<u16> = Vec::new();
    for (name, value) in vars {
        env.extend(wide(format!("{name}={value}")));
    }
    env.push(0);
    let dir = run.dir.as_ref().map(wide);

    // SAFETY: everything the attribute list and the startup information point to lives until CreateProcessW returns.
    unsafe {
        let mut start: STARTUPINFOEXW = std::mem::zeroed();
        start.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        let mut std_handles = Vec::new();
        let mut std = |which| {
            let (h, me) = (GetStdHandle(which), GetCurrentProcess());
            let mut copy = null_mut();
            if h.is_null()
                || h == INVALID_HANDLE_VALUE
                || DuplicateHandle(me, h, me, &mut copy, 0, 1, DUPLICATE_SAME_ACCESS) == 0
            {
                return null_mut();
            }
            std_handles.push(OwnedHandle::from_raw_handle(copy));
            copy
        };
        start.StartupInfo.hStdInput = std(STD_INPUT_HANDLE);
        start.StartupInfo.hStdOutput = std(STD_OUTPUT_HANDLE);
        start.StartupInfo.hStdError = std(STD_ERROR_HANDLE);
        start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        // Only these are inherited, not whatever else this process has open.
        let inherited: Vec<HANDLE> = std_handles.iter().map(|h| h.as_raw_handle()).collect();

        let job = job()?;
        let jobs = [job.as_raw_handle()];
        let mut size = 0;
        InitializeProcThreadAttributeList(null_mut(), 3, 0, &mut size);
        let mut list = vec![0usize; size.div_ceil(size_of::<usize>())];
        let attributes: LPPROC_THREAD_ATTRIBUTE_LIST = list.as_mut_ptr().cast();
        ok(InitializeProcThreadAttributeList(
            attributes, 3, 0, &mut size,
        ))?;
        start.lpAttributeList = attributes;
        let set = |which: u32, value: *const core::ffi::c_void, size: usize| {
            ok(UpdateProcThreadAttribute(
                attributes,
                0,
                which as usize,
                value,
                size,
                null_mut(),
                null(),
            ))
        };
        set(
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
            (&raw const security).cast(),
            size_of_val(&security),
        )?;
        set(
            PROC_THREAD_ATTRIBUTE_JOB_LIST,
            jobs.as_ptr().cast(),
            size_of_val(&jobs),
        )?;
        if !inherited.is_empty() {
            set(
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                inherited.as_ptr().cast(),
                size_of_val(&inherited[..]),
            )?;
        }

        let mut info: PROCESS_INFORMATION = std::mem::zeroed();
        let made = ok(CreateProcessW(
            wide(&run.program).as_ptr(),
            line.as_mut_ptr(),
            null(),
            null(),
            i32::from(!inherited.is_empty()),
            EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
            env.as_ptr().cast(),
            dir.as_ref().map_or(null(), |d| d.as_ptr()),
            &start.StartupInfo,
            &mut info,
        ));
        DeleteProcThreadAttributeList(attributes);
        made?;
        drop(OwnedHandle::from_raw_handle(info.hThread));
        Ok(Process {
            process: OwnedHandle::from_raw_handle(info.hProcess),
            job: Some(job),
            code: None,
        })
    }
}

/// The sandbox's way to a model server: `port` on its own loopback, and the pipe behind it.
pub struct Tunnel {
    pub pipe: String,
    pub port: u16,
}

impl Tunnel {
    /// Passes requests of the sandbox of `project` on to `host` (`name:port`) as long as this process runs.
    pub fn open(project: &Path, host: String) -> io::Result<Self> {
        // The container has a loopback of its own, but a port free outside is a good guess for one free inside.
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let pipe = format!(r"\\.\pipe\spark-pi-{}-{port}", std::process::id());
        // This user and the container; low integrity, as the container has.
        let rights = format!(
            "D:P(A;;GA;;;OW)(A;;GRGW;;;{})S:(ML;;NW;;;LW)",
            container(project)?
        );
        let mut next = listen(&pipe, &rights, true)?;
        let name = pipe.clone();
        std::thread::spawn(move || {
            loop {
                // SAFETY: the handle is an open pipe of this thread.
                let r = unsafe { ConnectNamedPipe(next.as_raw_handle(), null_mut()) };
                let here = r != 0
                    || io::Error::last_os_error().raw_os_error()
                        == Some(ERROR_PIPE_CONNECTED as i32);
                let new = loop {
                    match listen(&name, &rights, false) {
                        Ok(p) => break p,
                        Err(_) => std::thread::sleep(Duration::from_millis(100)),
                    }
                };
                let mut client = std::mem::replace(&mut next, new);
                if here {
                    let host = host.clone();
                    std::thread::spawn(move || {
                        let _ = relay::serve(&mut client, &host);
                        // Waits until the other side has read everything.
                        let _ = client.sync_all();
                    });
                }
            }
        });
        Ok(Self { pipe, port })
    }
}

fn listen(name: &str, rights: &str, first: bool) -> io::Result<File> {
    let mut descriptor = null_mut();
    // SAFETY: NUL-terminated strings; the descriptor lives until the pipe is made.
    unsafe {
        ok(ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide(rights).as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            null_mut(),
        ))?;
        let _free = Local(descriptor);
        let attributes = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor,
            bInheritHandle: 0,
        };
        let only = if first {
            FILE_FLAG_FIRST_PIPE_INSTANCE
        } else {
            0
        };
        let h = CreateNamedPipeW(
            wide(name).as_ptr(),
            PIPE_ACCESS_DUPLEX | only,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            65536,
            65536,
            0,
            &attributes,
        );
        if h == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        Ok(File::from_raw_handle(h))
    }
}

// ---- inside the sandbox ----

/// What the helper's check found, as its exit code.
pub fn problem(code: i32) -> String {
    match code {
        20 => "it cannot read the project".into(),
        21 => "it cannot write the project".into(),
        22 => "it cannot write its home folder".into(),
        23 => "it can read files it should not".into(),
        24 => "PowerShell does not start in it".into(),
        25 => "a program in it cannot reach another one over loopback".into(),
        n => format!("the check ended with code {n} (0x{n:08x})"),
    }
}

fn connect(pipe: &str) -> io::Result<File> {
    let mut tries = 0;
    loop {
        match OpenOptions::new().read(true).write(true).open(pipe) {
            // All instances are taken for a moment.
            Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) && tries < 200 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(20));
            }
            r => return r,
        }
    }
}

fn pass_on(client: &mut TcpStream, pipe: &str) -> io::Result<()> {
    let Some(request) = relay::Request::read(client)? else {
        return Ok(());
    };
    let mut pipe = connect(pipe)?;
    request.write(&mut pipe)?;
    relay::pump(&mut pipe, client)
}

/// The helper: `check SECRET PROJECT HOME`, or `run PORT PIPE PROGRAM [ARGS]` (port 0: no server to reach).
pub fn helper(args: &[String]) -> ! {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    std::process::exit(match args[..] {
        ["check", secret, project, home] => self_check(secret, project, home),
        ["run", port, pipe, program, ..] => {
            start(port, pipe, program, &args[4..]).unwrap_or_else(|e| {
                eprintln!("the sandbox cannot start {program}: {e}");
                1
            })
        }
        _ => 2,
    })
}

fn self_check(secret: &str, project: &str, home: &str) -> i32 {
    let writable = |dir: &str| {
        let t = Path::new(dir).join(format!(".sandbox-check-{}", std::process::id()));
        let written = File::create(&t).and_then(|mut f| f.write_all(b"x")).is_ok();
        written && std::fs::remove_file(&t).is_ok()
    };
    if std::fs::read_dir(project).is_err() {
        return 20;
    }
    if !writable(project) {
        return 21;
    }
    if !writable(home) {
        return 22;
    }
    if File::open(secret).is_ok() || OpenOptions::new().append(true).open(secret).is_ok() {
        return 23;
    }
    let shell = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", "exit 7"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    if shell.map_or(None, |s| s.code()) != Some(7) {
        return 24;
    }
    let loopback = TcpListener::bind("127.0.0.1:0")
        .and_then(|l| TcpStream::connect_timeout(&l.local_addr()?, Duration::from_secs(5)));
    if loopback.is_err() {
        return 25;
    }
    0
}

fn start(port: &str, pipe: &str, program: &str, args: &[&str]) -> io::Result<i32> {
    super::console::leave_ctrl_c_to_children();
    if port != "0" {
        let listener = TcpListener::bind(format!("127.0.0.1:{port}"))?;
        // Fails here, with a reason, rather than in pi.
        drop(connect(pipe).map_err(|e| io::Error::other(format!("no way to the server: {e}")))?);
        let pipe = pipe.to_string();
        std::thread::spawn(move || {
            for mut client in listener.incoming().flatten() {
                let pipe = pipe.clone();
                std::thread::spawn(move || pass_on(&mut client, &pipe));
            }
        });
    }
    let mut command = Command::new(program);
    command.args(args);
    // pi does not start at all if Bun cannot load the file named there.
    if Path::new(program).ends_with("pi.exe") {
        let tried = Command::new(program)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        if !tried.success() {
            eprintln!("warning: pi cannot load {REALPATH_FILE}; it may find no models");
            command.env_remove("BUN_OPTIONS");
        }
    }
    let status = command.status()?;
    Ok(status.code().unwrap_or(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        let q = |a: &str| command_line([&a.to_string()]);
        assert_eq!(q("a"), "a");
        assert_eq!(q(""), "\"\"");
        assert_eq!(q(r"C:\a b\"), r#""C:\a b\\""#);
        assert_eq!(q(r#"say "hi""#), r#""say \"hi\"""#);
        assert_eq!(q(r#"a\" b"#), r#""a\\\" b""#);
    }

    #[test]
    fn one_container_a_project() {
        let name = |p: &str| container_name(Path::new(p));
        assert_eq!(name(r"C:\App"), name(r"c:\app"));
        assert_ne!(name(r"C:\App"), name(r"C:\App2"));
    }
}
