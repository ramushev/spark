//! Host RAM cap: `total physical RAM - margin` (the RAM reserve), or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams; the reserve
//! decides whether it is read into RAM ahead of use (`file_fits`), and on Windows its pages count toward the cap
//! (`cap_working_set`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal, and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| {
            l.strip_prefix("MemTotal:")?
                .trim()
                .strip_suffix("kB")?
                .trim()
                .parse::<u64>()
                .ok()
        });
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus {
            len: size_of::<MemStatus>() as u32,
            load: 0,
            total: 0,
            avail: 0,
            rest: [0; 5],
        };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable: free memory and page cache the kernel can drop), or `None`.
pub fn available_ram() -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    m.lines()
        .find_map(|l| {
            l.strip_prefix("MemAvailable:")?
                .trim()
                .strip_suffix("kB")?
                .trim()
                .parse::<u64>()
                .ok()
        })
        .map(|k| k << 10)
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|c| {
            c.lines()
                .find_map(|l| l.strip_prefix("0::").map(str::to_owned))
        })
        .unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) {
            lim = Some(lim.map_or(v, |l| l.min(v)));
        }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") {
            break;
        }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

/// The RAM reserve (`--ram-margin`) and absolute cap (`--max-ram`, 0 for none) in bytes of the engine that loads the
/// next model, for the code that decides how much of the model file to keep in RAM (`weights::fits_ram`). The
/// flags' defaults until an engine sets them.
static MARGIN: AtomicU64 = AtomicU64::new(512 << 20);
static MAX: AtomicU64 = AtomicU64::new(0);

/// Sets the limits (bytes) for the models loaded from now on and, on Windows, caps this process's working set at the
/// `ram_cap` they give (`cap_working_set`, whose result it returns).
pub fn set_limits(margin: u64, max_ram: u64) -> bool {
    MARGIN.store(margin, Relaxed);
    MAX.store(max_ram, Relaxed);
    cap_working_set(ram_cap(margin, max_ram))
}

/// The `(margin, max_ram)` last given to `set_limits`.
pub fn limits() -> (u64, u64) {
    (MARGIN.load(Relaxed), MAX.load(Relaxed))
}

/// Whether `mapped` bytes of model file fit in `ram` (what programs can still take) and leave room: 4 GiB, or the RAM
/// reserve `margin` when that is larger. Under a `max_ram` cap the reserve does not apply (as in `ram_cap`), and the
/// file must leave 4 GiB of the cap.
pub fn file_fits(mapped: u64, ram: u64, margin: u64, max_ram: u64) -> bool {
    let (room, spare) = if max_ram > 0 {
        (ram.min(max_ram), 4 << 30)
    } else {
        (ram, margin.max(4 << 30))
    };
    mapped.saturating_add(spare) <= room
}

/// Windows counts the model file pages the CPU has read as this process's memory (its working set) and lets that
/// grow until other programs run short. A hard maximum at `cap` sends the pages past it to the standby list, where
/// they stay cached and come back without a drive read but count as available memory, so the RAM reserve stays free
/// for other programs. `None` makes the maximum soft again. Elsewhere this does nothing: Linux and macOS count those
/// pages as page cache, which the kernel gives to other programs on its own. Returns whether the call took effect.
pub fn cap_working_set(cap: Option<u64>) -> bool {
    #[cfg(windows)]
    {
        const MIN_DISABLE: u32 = 0x2;
        const MAX_ENABLE: u32 = 0x4;
        const MAX_DISABLE: u32 = 0x8;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn GetProcessWorkingSetSizeEx(
                p: isize,
                min: *mut usize,
                max: *mut usize,
                flags: *mut u32,
            ) -> i32;
            fn SetProcessWorkingSetSizeEx(p: isize, min: usize, max: usize, flags: u32) -> i32;
        }
        let p = unsafe { GetCurrentProcess() };
        let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
        if unsafe { GetProcessWorkingSetSizeEx(p, &mut min, &mut max, &mut flags) } == 0 {
            return false;
        }
        let ok = match cap {
            // The maximum must stay above the minimum (about 200 KB unless something raised it).
            Some(c) => {
                let c = usize::try_from(c)
                    .unwrap_or(usize::MAX)
                    .max(min.saturating_add(64 << 20));
                unsafe { SetProcessWorkingSetSizeEx(p, min, c, MIN_DISABLE | MAX_ENABLE) }
            }
            None => unsafe { SetProcessWorkingSetSizeEx(p, min, max, MIN_DISABLE | MAX_DISABLE) },
        };
        ok != 0
    }
    #[cfg(not(windows))]
    {
        let _ = cap;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) {
            assert!(t <= c);
        }
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }

    /// The model file is read into RAM only when it leaves 4 GiB free, or the reserve when that is larger;
    /// `--max-ram` replaces the reserve with its own cap.
    #[test]
    fn file_fits_leaves_the_reserve_free() {
        const G: u64 = 1 << 30;
        // The 512 MB default keeps the old rule: 4 GiB to spare.
        assert!(file_fits(26 * G, 30 * G, 512 << 20, 0));
        assert!(!file_fits(27 * G, 30 * G, 512 << 20, 0));
        // An 8 GB reserve needs 8 GB left.
        assert!(file_fits(22 * G, 30 * G, 8 * G, 0));
        assert!(!file_fits(23 * G, 30 * G, 8 * G, 0));
        // A 16 GB cap on a 30 GB machine: the file must leave 4 GiB of the cap, and the reserve is not used.
        assert!(file_fits(12 * G, 30 * G, 20 * G, 16 * G));
        assert!(!file_fits(13 * G, 30 * G, 512 << 20, 16 * G));
        // A cap above the RAM programs can take does not raise it.
        assert!(!file_fits(27 * G, 30 * G, 512 << 20, 64 * G));
        assert!(!file_fits(u64::MAX, 30 * G, 0, 0));
    }
}
