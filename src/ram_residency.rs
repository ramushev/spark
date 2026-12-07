//! Read-only OS residency queries. These inspect page metadata, never fault in or pin model weights.
//! Windows confirms the process working set only; unconfirmed pages may still be in the standby cache.

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub const METHOD: Option<&str> = Some("page_cache");
#[cfg(windows)]
pub const METHOD: Option<&str> = Some("working_set");
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub const METHOD: Option<&str> = None;

/// Linux may return synthetic all-resident results for files the caller neither owns nor can write.
/// Conservatively query owned files only, rather than mislabel restricted model files as cached.
#[cfg(target_os = "linux")]
pub fn file_query_allowed(file: &std::fs::File) -> bool {
    use std::os::unix::fs::MetadataExt;
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    file.metadata()
        .is_ok_and(|m| m.uid() == unsafe { geteuid() })
}
#[cfg(not(target_os = "linux"))]
pub fn file_query_allowed(_: &std::fs::File) -> bool {
    true
}

/// '1' requires every page of an expert's matrix; '0' means partial/non-residency, '?' means unconfirmed.
pub fn experts(data: &[u8], n: usize) -> Vec<u8> {
    let unknown = || vec![b'?'; n];
    if n == 0 || data.is_empty() || data.len() % n != 0 {
        return unknown();
    }
    let Some(page) = page_size() else {
        return unknown();
    };
    let addr = data.as_ptr() as usize;
    let base = addr / page * page;
    let offset = addr - base;
    let Some(len) = offset.checked_add(data.len()) else {
        return unknown();
    };
    let Some(pages) = query(base, len, page) else {
        return unknown();
    };
    classify(
        offset,
        data.len(),
        n,
        page,
        &pages,
        if cfg!(windows) { b'?' } else { b'0' },
    )
}

fn classify(offset: usize, len: usize, n: usize, page: usize, pages: &[u8], absent: u8) -> Vec<u8> {
    let stride = len / n;
    (0..n)
        .map(|e| {
            let start = (offset + e * stride) / page;
            let end = (offset + (e + 1) * stride).div_ceil(page);
            if pages[start..end].iter().all(|p| p & 1 != 0) {
                b'1'
            } else {
                absent
            }
        })
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn page_size() -> Option<usize> {
    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    usize::try_from(unsafe { getpagesize() })
        .ok()
        .filter(|&n| n > 0)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn query(base: usize, len: usize, page: usize) -> Option<Vec<u8>> {
    unsafe extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    }
    let mut pages = vec![0; len.div_ceil(page)];
    // The caller holds the mapping alive. mincore reads residency metadata without accessing its contents.
    (unsafe { mincore(base as *mut _, len, pages.as_mut_ptr()) } == 0).then_some(pages)
}

#[cfg(windows)]
fn page_size() -> Option<usize> {
    #[repr(C)]
    #[derive(Default)]
    struct SystemInfo {
        arch: u32,
        page: u32,
        min: usize,
        max: usize,
        mask: usize,
        processors: u32,
        processor_type: u32,
        granularity: u32,
        level: u16,
        revision: u16,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemInfo(info: *mut SystemInfo);
    }
    let mut info = SystemInfo::default();
    unsafe { GetSystemInfo(&mut info) };
    (info.page > 0).then_some(info.page as usize)
}

#[cfg(windows)]
fn query(base: usize, len: usize, page: usize) -> Option<Vec<u8>> {
    #[repr(C)]
    struct Entry {
        addr: usize,
        flags: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32QueryWorkingSetEx(process: isize, buffer: *mut std::ffi::c_void, bytes: u32) -> i32;
    }
    let count = len.div_ceil(page);
    let mut pages = Vec::with_capacity(count);
    // Bound the temporary OS buffer even for multi-gigabyte expert tensors.
    for first in (0..count).step_by(4096) {
        let mut entries: Vec<_> = (first..count.min(first + 4096))
            .map(|i| Entry {
                addr: base + i * page,
                flags: 0,
            })
            .collect();
        let ok = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                entries.as_mut_ptr().cast(),
                (entries.len() * size_of::<Entry>()) as u32,
            )
        };
        if ok == 0 {
            return None;
        }
        pages.extend(entries.iter().map(|e| (e.flags & 1) as u8));
    }
    Some(pages)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn page_size() -> Option<usize> {
    None
}
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn query(_: usize, _: usize, _: usize) -> Option<Vec<u8>> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_pages_are_required_including_shared_and_unaligned_boundary_pages() {
        assert_eq!(classify(1, 12, 3, 4, &[1, 1, 0, 1], b'0'), b"100");
        assert_eq!(classify(0, 12, 3, 4, &[1, 0, 1], b'0'), b"101");
        assert_eq!(classify(1, 6, 3, 4, &[1, 0], b'0'), b"100");
        assert_eq!(classify(0, 12, 3, 4, &[1, 0, 1], b'?'), b"1?1");
    }

    #[test]
    fn touched_mapping_is_confirmed_without_reading_weights_in_the_query() {
        if METHOD.is_none() {
            return;
        }
        let mut m = memmap2::MmapMut::map_anon(65536).unwrap();
        m.fill(7);
        assert_eq!(experts(&m[1..65533], 3), b"111");
        assert_eq!(experts(&m[..0], 3), b"???");
        assert_eq!(experts(&m[..7], 3), b"???");
    }
}
