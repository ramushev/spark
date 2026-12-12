//! Optional, read-only hardware telemetry for the dashboard. Called by the one-second system snapshot cache;
//! no GPU context, inference lock, subprocess, disk benchmark, or model-weight access is involved.
use serde_json::{Value, json};
#[cfg(any(target_os = "linux", windows))]
use std::sync::Mutex;
use std::sync::OnceLock;

pub(crate) fn extend(v: &mut Value) {
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    let gpus = NVML
        .get_or_init(Nvml::new)
        .as_ref()
        .map_or_else(Vec::new, Nvml::sample);
    #[cfg(target_os = "linux")]
    let gpus = {
        let mut gpus = gpus;
        // AMD's driver exposes the same system-wide engine-busy percentage without opening a GPU context.
        if let Ok(cards) = std::fs::read_dir("/sys/class/drm") {
            for card in cards.flatten() {
                let name = card.file_name().to_string_lossy().into_owned();
                if !name
                    .strip_prefix("card")
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                {
                    continue;
                }
                let device = card.path().join("device");
                let Some(pct) = std::fs::read_to_string(device.join("gpu_busy_percent"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .filter(|n| *n <= 100)
                else {
                    continue;
                };
                let label = std::fs::read_to_string(device.join("product_name"))
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(name.clone());
                gpus.push(json!({"id": name, "name": label, "utilization": pct}));
            }
        }
        static DISKS: OnceLock<Mutex<linux::Disks>> = OnceLock::new();
        if let Some((pct, name)) = DISKS.get_or_init(Default::default).lock().unwrap().sample(
            std::path::Path::new("/sys/block"),
            std::time::Instant::now(),
        ) {
            v["ssd_pct"] = pct.into();
            v["ssd_device"] = name.into();
        }
        gpus
    };
    #[cfg(windows)]
    {
        static DISKS: OnceLock<Mutex<Option<windows::Disks>>> = OnceLock::new();
        if let Some(disks) = DISKS
            .get_or_init(|| Mutex::new(windows::Disks::new()))
            .lock()
            .unwrap()
            .as_mut()
            && let Some((pct, name)) = disks.sample()
        {
            v["ssd_pct"] = pct.into();
            v["ssd_device"] = name.into();
        }
    }
    // Missing/unsupported counters are omitted, never manufactured as zero load.
    v["gpus"] = gpus.into();
}

struct Nvml {
    lib: libloading::Library,
}
impl Nvml {
    fn new() -> Option<Self> {
        #[cfg(windows)]
        let paths: Vec<std::path::PathBuf> = [
            std::env::var_os("SystemRoot")
                .map(|p| std::path::PathBuf::from(p).join("System32/nvml.dll")),
            std::env::var_os("ProgramW6432")
                .map(|p| std::path::PathBuf::from(p).join("NVIDIA Corporation/NVSMI/nvml.dll")),
        ]
        .into_iter()
        .flatten()
        .collect();
        #[cfg(target_os = "linux")]
        let paths = [std::path::PathBuf::from("libnvidia-ml.so.1")];
        #[cfg(not(any(windows, target_os = "linux")))]
        let paths: [std::path::PathBuf; 0] = [];
        for path in paths {
            // NVML is an optional installed driver library. Retain it for every function pointer's lifetime.
            let Ok(lib) = (unsafe { libloading::Library::new(path) }) else {
                continue;
            };
            let Ok(init) = (unsafe { lib.get::<unsafe extern "C" fn() -> i32>(b"nvmlInit_v2\0") })
            else {
                continue;
            };
            if unsafe { init() } == 0 {
                return Some(Self { lib });
            }
        }
        None
    }

    fn sample(&self) -> Vec<Value> {
        type Device = *mut std::ffi::c_void;
        #[repr(C)]
        struct Utilization {
            gpu: u32,
            memory: u32,
        }
        // nvmlMemory_t: device-wide bytes, all processes included.
        #[repr(C)]
        struct Memory {
            total: u64,
            free: u64,
            used: u64,
        }
        let mut values = Vec::new();
        // Signatures and utilization semantics: NVIDIA's NVML Device Queries / nvmlUtilization_t.
        unsafe {
            let Ok(count) = self
                .lib
                .get::<unsafe extern "C" fn(*mut u32) -> i32>(b"nvmlDeviceGetCount_v2\0")
            else {
                return values;
            };
            let Ok(handle) = self
                .lib
                .get::<unsafe extern "C" fn(u32, *mut Device) -> i32>(
                    b"nvmlDeviceGetHandleByIndex_v2\0",
                )
            else {
                return values;
            };
            let Ok(name) = self
                .lib
                .get::<unsafe extern "C" fn(Device, *mut std::ffi::c_char, u32) -> i32>(
                    b"nvmlDeviceGetName\0",
                )
            else {
                return values;
            };
            let Ok(utilization) = self
                .lib
                .get::<unsafe extern "C" fn(Device, *mut Utilization) -> i32>(
                    b"nvmlDeviceGetUtilizationRates\0",
                )
            else {
                return values;
            };
            // Graphics memory without a GPU context: the reading Monitor shows while no model is loaded.
            let memory = self
                .lib
                .get::<unsafe extern "C" fn(Device, *mut Memory) -> i32>(
                    b"nvmlDeviceGetMemoryInfo\0",
                )
                .ok();
            let mut n = 0;
            if count(&mut n) != 0 {
                return values;
            }
            for i in 0..n {
                let mut d = std::ptr::null_mut();
                let mut label = [0 as std::ffi::c_char; 96];
                let mut u = Utilization { gpu: 0, memory: 0 };
                if handle(i, &mut d) != 0
                    || name(d, label.as_mut_ptr(), label.len() as u32) != 0
                    || utilization(d, &mut u) != 0
                    || u.gpu > 100
                {
                    continue;
                }
                label[95] = 0;
                let mut gpu = json!({"id": format!("nvidia:{i}"), "name": std::ffi::CStr::from_ptr(label.as_ptr()).to_string_lossy(), "utilization": u.gpu});
                let mut m = Memory {
                    total: 0,
                    free: 0,
                    used: 0,
                };
                if let Some(memory) = &memory
                    && memory(d, &mut m) == 0
                    && m.total > 0
                    && m.used <= m.total
                {
                    (gpu["memory_used"], gpu["memory_total"]) = (m.used.into(), m.total.into());
                }
                values.push(gpu);
            }
        }
        values
    }
}
impl Drop for Nvml {
    fn drop(&mut self) {
        unsafe {
            if let Ok(shutdown) = self
                .lib
                .get::<unsafe extern "C" fn() -> i32>(b"nvmlShutdown\0")
            {
                shutdown();
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
mod linux {
    use std::{collections::BTreeMap, path::Path, time::Instant};
    #[derive(Default)]
    pub(super) struct Disks {
        previous: BTreeMap<String, (u64, Instant)>,
    }
    impl Disks {
        pub(super) fn sample(&mut self, root: &Path, now: Instant) -> Option<(f64, String)> {
            let mut current = BTreeMap::new();
            let mut busiest: Option<(f64, String)> = None;
            let Ok(entries) = std::fs::read_dir(root) else {
                self.previous.clear();
                return None;
            };
            for disk in entries.flatten() {
                let p = disk.path();
                // Whole, physical, non-rotational devices only: no partitions, dm/loop devices, or HDDs.
                if !p.join("device").exists()
                    || !std::fs::read_to_string(p.join("queue/rotational"))
                        .is_ok_and(|s| s.trim() == "0")
                {
                    continue;
                }
                let name = disk.file_name().to_string_lossy().into_owned();
                let sequence = std::fs::read_to_string(p.join("diskseq")).unwrap_or_default();
                let id = format!("{name}:{}", sequence.trim());
                let Some(busy) = std::fs::read_to_string(p.join("stat"))
                    .ok()
                    .and_then(|s| s.split_whitespace().nth(9)?.parse::<u64>().ok())
                else {
                    continue;
                };
                if let Some(&(previous, at)) = self.previous.get(&id)
                    && let Some(delta) = busy.checked_sub(previous)
                {
                    let elapsed = now.duration_since(at).as_secs_f64() * 1000.0;
                    if elapsed > 0.0 {
                        let pct = (100.0 * delta as f64 / elapsed).clamp(0.0, 100.0);
                        if busiest.as_ref().is_none_or(|b| pct > b.0) {
                            busiest = Some((pct, name));
                        }
                    }
                }
                current.insert(id, (busy, now));
            }
            self.previous = current;
            busiest
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::{
        collections::HashSet,
        ffi::c_void,
        ptr,
        time::{Duration, Instant},
    };
    #[repr(C)]
    struct FormattedValue {
        status: u32,
        value: f64,
    }
    #[repr(C)]
    struct Item {
        name: *const u16,
        value: FormattedValue,
    }
    #[repr(C)]
    struct Query {
        property: u32,
        kind: u32,
        additional: u32,
    }
    #[repr(C)]
    struct SeekPenalty {
        version: u32,
        size: u32,
        incurs: u8,
    }
    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(source: *const u16, data: usize, query: *mut isize) -> u32;
        fn PdhAddEnglishCounterW(
            query: isize,
            path: *const u16,
            data: usize,
            counter: *mut isize,
        ) -> u32;
        fn PdhCollectQueryData(query: isize) -> u32;
        fn PdhGetFormattedCounterArrayW(
            counter: isize,
            format: u32,
            size: *mut u32,
            count: *mut u32,
            buffer: *mut Item,
        ) -> u32;
        fn PdhCloseQuery(query: isize) -> u32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            path: *const u16,
            access: u32,
            share: u32,
            security: *const c_void,
            creation: u32,
            flags: u32,
            template: isize,
        ) -> isize;
        fn DeviceIoControl(
            handle: isize,
            code: u32,
            input: *const c_void,
            input_size: u32,
            output: *mut c_void,
            output_size: u32,
            returned: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }
    pub(super) struct Disks {
        query: isize,
        counter: isize,
        ssds: HashSet<u32>,
        detected: Option<Instant>,
    }
    impl Disks {
        pub(super) fn new() -> Option<Self> {
            let mut this = Self {
                query: 0,
                counter: 0,
                ssds: HashSet::new(),
                detected: None,
            };
            let path: Vec<u16> = "\\PhysicalDisk(*)\\% Idle Time\0".encode_utf16().collect();
            unsafe {
                if PdhOpenQueryW(ptr::null(), 0, &mut this.query) != 0 {
                    return None;
                }
                if PdhAddEnglishCounterW(this.query, path.as_ptr(), 0, &mut this.counter) != 0 {
                    return None;
                }
                PdhCollectQueryData(this.query); // Rate counters need a baseline; the first result may be unavailable.
            }
            Some(this)
        }
        fn is_ssd(index: u32) -> bool {
            let path: Vec<u16> = format!("\\\\.\\PhysicalDrive{index}\0")
                .encode_utf16()
                .collect();
            unsafe {
                // Zero desired access is sufficient for a storage-property query; no elevated/raw I/O access.
                let handle = CreateFileW(path.as_ptr(), 0, 3, ptr::null(), 3, 0, 0);
                if handle == -1 {
                    return false;
                }
                let query = Query {
                    property: 7,
                    kind: 0,
                    additional: 0,
                }; // StorageDeviceSeekPenaltyProperty / PropertyStandardQuery.
                let mut descriptor = SeekPenalty {
                    version: 0,
                    size: 0,
                    incurs: 1,
                };
                let mut returned = 0;
                let ok = DeviceIoControl(
                    handle,
                    0x002d1400,
                    (&query as *const Query).cast(),
                    size_of::<Query>() as u32,
                    (&mut descriptor as *mut SeekPenalty).cast(),
                    size_of::<SeekPenalty>() as u32,
                    &mut returned,
                    ptr::null_mut(),
                );
                CloseHandle(handle);
                ok != 0
                    && returned >= 9
                    && descriptor.version >= 9
                    && descriptor.size >= 9
                    && descriptor.incurs == 0
            }
        }
        pub(super) fn sample(&mut self) -> Option<(f64, String)> {
            unsafe {
                if PdhCollectQueryData(self.query) != 0 {
                    return None;
                }
                let (mut bytes, mut count) = (0, 0);
                const DOUBLE: u32 = 0x200;
                const MORE_DATA: u32 = 0x800007d2;
                if PdhGetFormattedCounterArrayW(
                    self.counter,
                    DOUBLE,
                    &mut bytes,
                    &mut count,
                    ptr::null_mut(),
                ) != MORE_DATA
                    || bytes == 0
                {
                    return None;
                }
                // u64 storage supplies the C union's alignment as well as space for the trailing UTF-16 names.
                let mut storage = vec![0u64; (bytes as usize).div_ceil(8)];
                if PdhGetFormattedCounterArrayW(
                    self.counter,
                    DOUBLE,
                    &mut bytes,
                    &mut count,
                    storage.as_mut_ptr().cast(),
                ) != 0
                    || count as usize * size_of::<Item>() > storage.len() * 8
                {
                    return None;
                }
                let items =
                    std::slice::from_raw_parts(storage.as_ptr().cast::<Item>(), count as usize);
                let mut values = Vec::new();
                for item in items {
                    if item.name.is_null() || item.value.status > 1 || !item.value.value.is_finite()
                    {
                        continue;
                    }
                    let mut len = 0;
                    while *item.name.add(len) != 0 {
                        len += 1;
                    }
                    let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.name, len));
                    let Some(index) = name
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u32>().ok())
                    else {
                        continue;
                    };
                    values.push((index, (100.0 - item.value.value).clamp(0.0, 100.0), name));
                }
                // Detect only enumerated physical disks, on the first valid sample and after hotplug intervals.
                if self
                    .detected
                    .is_none_or(|at| at.elapsed() >= Duration::from_secs(60))
                {
                    self.ssds = values
                        .iter()
                        .filter_map(|(index, _, _)| Self::is_ssd(*index).then_some(*index))
                        .collect();
                    self.detected = Some(Instant::now());
                }
                values
                    .into_iter()
                    .filter(|(index, _, _)| self.ssds.contains(index))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(_, pct, name)| (pct, name))
            }
        }
    }
    impl Drop for Disks {
        fn drop(&mut self) {
            if self.query != 0 {
                unsafe {
                    PdhCloseQuery(self.query);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::linux::Disks;
    use std::{
        path::PathBuf,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "spark-disk-test-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&root).unwrap();
            Self(root)
        }
        fn disk(&self, name: &str, rotational: bool, busy: u64) {
            let p = self.0.join(name);
            std::fs::create_dir_all(p.join("device")).unwrap();
            std::fs::create_dir_all(p.join("queue")).unwrap();
            std::fs::write(
                p.join("queue/rotational"),
                if rotational { "1\n" } else { "0\n" },
            )
            .unwrap();
            std::fs::write(p.join("stat"), format!("0 0 0 0 0 0 0 0 0 {busy} 0\n")).unwrap();
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn ssd_load_is_a_delta_on_physical_non_rotational_disks_only() {
        let f = Fixture::new();
        let mut disks = Disks::default();
        let at = Instant::now();
        f.disk("nvme0n1", false, 1000);
        f.disk("nvme1n1", false, 2000);
        f.disk("sda", true, 5000);
        // An incomplete driver entry must not suppress the rest of the disks.
        std::fs::create_dir_all(f.0.join("incomplete/device")).unwrap();
        f.disk("loop0", false, 2000);
        std::fs::remove_dir(f.0.join("loop0/device")).unwrap();
        assert!(
            disks.sample(&f.0, at).is_none(),
            "first observation is a baseline, not boot-average load"
        );
        f.disk("nvme0n1", false, 1200);
        f.disk("nvme1n1", false, 2800);
        f.disk("sda", true, 6000);
        f.disk("loop0", false, 3000);
        std::fs::remove_dir(f.0.join("loop0/device")).unwrap();
        assert_eq!(
            disks.sample(&f.0, at + Duration::from_secs(1)),
            Some((80.0, "nvme1n1".into()))
        );
        // A counter rollback has no valid delta; another device still has a valid reading.
        f.disk("nvme1n1", false, 1);
        f.disk("nvme0n1", false, 1400);
        assert_eq!(
            disks.sample(&f.0, at + Duration::from_secs(2)),
            Some((20.0, "nvme0n1".into()))
        );
        f.disk("nvme0n1", false, 1400);
        assert_eq!(
            disks.sample(&f.0, at + Duration::from_secs(3)).unwrap().0,
            0.0,
            "observed idle is a real zero"
        );
        f.disk("nvme0n1", false, 5000);
        assert_eq!(
            disks.sample(&f.0, at + Duration::from_secs(4)).unwrap().0,
            100.0,
            "busy time is bounded"
        );
    }

    #[test]
    fn missing_replaced_or_removed_disks_never_reuse_a_stale_baseline() {
        let f = Fixture::new();
        let mut disks = Disks::default();
        let at = Instant::now();
        f.disk("nvme0n1", false, 1000);
        disks.sample(&f.0, at);
        std::fs::remove_file(f.0.join("nvme0n1/stat")).unwrap();
        assert!(disks.sample(&f.0, at + Duration::from_secs(1)).is_none());
        f.disk("nvme0n1", false, 4000);
        assert!(
            disks.sample(&f.0, at + Duration::from_secs(2)).is_none(),
            "a reappearing disk needs a new baseline"
        );
        std::fs::write(f.0.join("nvme0n1/diskseq"), "2\n").unwrap();
        f.disk("nvme0n1", false, 5000);
        assert!(
            disks.sample(&f.0, at + Duration::from_secs(3)).is_none(),
            "device replacement invalidates its counters"
        );
        f.disk("nvme0n1", true, 6000);
        assert!(
            disks.sample(&f.0, at + Duration::from_secs(4)).is_none(),
            "rotating drives are excluded"
        );
        f.disk("nvme0n1", false, 7000);
        disks.sample(&f.0, at + Duration::from_secs(5));
        assert!(
            disks
                .sample(&f.0.join("missing-root"), at + Duration::from_secs(6))
                .is_none()
        );
        assert!(
            disks.sample(&f.0, at + Duration::from_secs(7)).is_none(),
            "unavailable sysfs invalidates old baselines"
        );
    }

    #[test]
    fn concurrent_clients_share_the_same_system_snapshot() {
        let first = crate::serve::system();
        let second = crate::serve::system();
        assert_eq!(first, second);
        assert!(first["gpus"].is_array());
        for name in ["cpu_pct", "ssd_pct"] {
            if let Some(pct) = first[name].as_f64() {
                assert!((0.0..=100.0).contains(&pct), "{name}");
            }
        }
    }
}
