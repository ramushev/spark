//! Shared, sampled expert activity for HTTP readers. VRAM placement is exact; RAM is a periodic OS snapshot.
//! Routing uses existing host IDs,
//! or a small periodic read of the fully resident GPU path. No inference state is changed by a reader.
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU8, AtomicU64, Ordering::Relaxed},
};
use std::time::Instant;

pub const SAMPLE_MS: u64 = 250;
pub const ACTIVE_MS: u64 = 1500;
pub const RAM_SAMPLE_MS: u64 = 2000;
const LEASE_MS: u64 = 4000;

struct Layer {
    draft: bool,
    resident: Vec<AtomicU8>,
    used: Vec<AtomicU64>,
    sampled: AtomicU64,
}

struct State {
    epoch: Instant,
    interested: AtomicU64,
    layers: Vec<Option<Layer>>,
    top_k: usize,
    ram: OnceLock<Mutex<RamState>>,
}

struct RamState {
    sources: Vec<[Option<crate::gguf::MappedRange>; 3]>,
    last: Option<Instant>,
    refreshing: bool,
    layers: Vec<String>,
}

#[derive(Clone)]
pub struct ExpertMap(Arc<State>);

#[derive(serde::Serialize)]
pub struct LayerSnapshot {
    pub layer: usize,
    pub draft: bool,
    /// One character per expert, in expert ID order (0 or 1).
    pub resident: String,
    /// Host weight residency: 1 = all matrix pages confirmed in RAM, 0 = not all, ? = unconfirmed.
    pub ram: String,
    pub active: String,
}

#[derive(serde::Serialize)]
pub struct Snapshot {
    pub total: usize,
    pub cached: usize,
    /// Confirmed RAM experts outside VRAM, so the two cache counts do not double count experts.
    pub cached_ram: usize,
    pub ram_unknown: usize,
    pub ram_method: Option<&'static str>,
    pub ram_sample_ms: u64,
    pub active: usize,
    pub top_k: usize,
    pub sample_ms: u64,
    pub active_ms: u64,
    pub layers: Vec<LayerSnapshot>,
}

impl ExpertMap {
    pub fn new(
        n_expert: usize,
        top_k: usize,
        layers: impl IntoIterator<Item = (usize, bool)>,
    ) -> Self {
        let mut out = Vec::new();
        for (il, draft) in layers {
            out.resize_with(out.len().max(il + 1), || None);
            out[il] = Some(Layer {
                draft,
                resident: (0..n_expert).map(|_| AtomicU8::new(0)).collect(),
                used: (0..n_expert).map(|_| AtomicU64::new(0)).collect(),
                sampled: AtomicU64::new(0),
            });
        }
        Self(Arc::new(State {
            epoch: Instant::now(),
            interested: AtomicU64::new(0),
            layers: out,
            top_k,
            ram: OnceLock::new(),
        }))
    }

    /// Track the actual mapped gate/up/down tensors without borrowing the model past unload.
    /// No weights are read; heap overrides and missing tensors remain explicitly unconfirmed.
    pub fn track_ram(&self, w: &crate::weights::Weights<'_>) {
        self.0.ram.get_or_init(|| {
            Mutex::new(RamState {
                sources: self
                    .0
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.is_some())
                    .map(|(il, _)| {
                        crate::expert_cache::MATS.map(|name| {
                            w.layer(il, name).ok().and_then(|t| {
                                w.g.mapped_range(t.data)
                                    .or_else(|| w.aux_g.and_then(|g| g.mapped_range(t.data)))
                            })
                        })
                    })
                    .collect(),
                last: None,
                refreshing: false,
                layers: vec![],
            })
        });
    }

    fn ram_snapshot(&self) -> Vec<String> {
        let layers: Vec<_> = self.0.layers.iter().flatten().collect();
        let Some(ram) = self.0.ram.get() else {
            return layers
                .iter()
                .map(|l| "?".repeat(l.resident.len()))
                .collect();
        };
        let mut ram = ram.lock().unwrap();
        if !ram.refreshing
            && ram
                .last
                .is_none_or(|at| at.elapsed().as_millis() >= RAM_SAMPLE_MS as u128)
        {
            let sources = ram.sources.clone();
            let sizes: Vec<_> = layers.iter().map(|l| l.resident.len()).collect();
            let owner = Arc::downgrade(&self.0);
            ram.refreshing = true;
            // HTTP readers hold the shared stats lock. Query page metadata separately so a large model
            // cannot stall token stats or model unload while the dashboard refreshes.
            if std::thread::Builder::new()
                .name("spark-ram-residency".into())
                .spawn(move || {
                    let sampled = sizes
                        .into_iter()
                        .zip(&sources)
                        .map(|(n, sources)| {
                            let mut states = vec![b'1'; n];
                            for source in sources {
                                let values = source
                                    .as_ref()
                                    .map_or_else(|| vec![b'?'; n], |s| s.ram_experts(n));
                                for (state, value) in states.iter_mut().zip(values) {
                                    if value == b'0' || (value == b'?' && *state != b'0') {
                                        *state = value;
                                    }
                                }
                            }
                            String::from_utf8(states).unwrap()
                        })
                        .collect();
                    if let Some(owner) = owner.upgrade() {
                        let mut ram = owner.ram.get().unwrap().lock().unwrap();
                        ram.layers = sampled;
                        ram.last = Some(Instant::now());
                        ram.refreshing = false;
                    }
                })
                .is_err()
            {
                ram.refreshing = false;
                ram.last = Some(Instant::now());
            }
        }
        if ram.layers.is_empty() {
            layers
                .iter()
                .map(|l| "?".repeat(l.resident.len()))
                .collect()
        } else {
            ram.layers.clone()
        }
    }

    pub fn top_k(&self) -> usize {
        self.0.top_k
    }

    fn now(&self) -> u64 {
        self.0.epoch.elapsed().as_millis() as u64 + 1
    }

    pub fn resident(&self, il: usize, e: usize, on: bool) {
        if let Some(cell) = self
            .0
            .layers
            .get(il)
            .and_then(Option::as_ref)
            .and_then(|l| l.resident.get(e))
        {
            cell.store(on as u8, Relaxed);
        }
    }

    /// False unless a dashboard has polled recently. Also limits GPU-only sampling to four samples a second per layer.
    pub fn wants_sample(&self, layers: std::ops::Range<usize>) -> bool {
        let until = self.0.interested.load(Relaxed);
        if until == 0 {
            return false;
        }
        let now = self.now();
        now <= until
            && self
                .0
                .layers
                .iter()
                .enumerate()
                .filter(|(il, _)| layers.contains(il))
                .filter_map(|(_, l)| l.as_ref())
                .any(|l| {
                    let last = l.sampled.load(Relaxed);
                    last == 0 || now.saturating_sub(last) >= SAMPLE_MS
                })
    }

    /// Called with router IDs that are already available on the host. Out-of-range IDs cannot corrupt telemetry.
    pub fn record(&self, il: usize, ids: impl IntoIterator<Item = usize>) {
        let until = self.0.interested.load(Relaxed);
        if until == 0 {
            return;
        }
        let now = self.now();
        if now > until {
            return;
        }
        let Some(l) = self.0.layers.get(il).and_then(Option::as_ref) else {
            return;
        };
        let last = l.sampled.load(Relaxed);
        if last != 0 && now.saturating_sub(last) < SAMPLE_MS {
            return;
        }
        for e in ids {
            if let Some(cell) = l.used.get(e) {
                cell.store(now, Relaxed);
            }
        }
        l.sampled.store(now, Relaxed);
    }

    fn append(&self, running: bool, out: &mut Snapshot) {
        let now = self.now();
        self.0.interested.store(now + LEASE_MS, Relaxed);
        out.top_k = out.top_k.max(self.0.top_k);
        let host = self.ram_snapshot();
        for ((il, l), ram) in self
            .0
            .layers
            .iter()
            .enumerate()
            .filter_map(|(il, l)| l.as_ref().map(|l| (il, l)))
            .zip(host)
        {
            let resident: String = l
                .resident
                .iter()
                .map(|c| if c.load(Relaxed) > 0 { '1' } else { '0' })
                .collect();
            let active: String = l
                .used
                .iter()
                .map(|c| {
                    let at = c.load(Relaxed);
                    if running && at > 0 && now.saturating_sub(at) <= ACTIVE_MS {
                        '1'
                    } else {
                        '0'
                    }
                })
                .collect();
            out.total += resident.len();
            out.cached += resident.bytes().filter(|&c| c == b'1').count();
            out.cached_ram += resident
                .bytes()
                .zip(ram.bytes())
                .filter(|&(v, r)| v != b'1' && r == b'1')
                .count();
            out.ram_unknown += resident
                .bytes()
                .zip(ram.bytes())
                .filter(|&(v, r)| v != b'1' && r == b'?')
                .count();
            out.active += active.bytes().filter(|&c| c == b'1').count();
            out.layers.push(LayerSnapshot {
                layer: il,
                draft: l.draft,
                resident,
                ram,
                active,
            });
        }
    }
}

/// Join disjoint GPU partitions, keeping real layer/expert identities instead of a proportional illustration.
pub fn snapshot(maps: &[ExpertMap], running: bool) -> Option<Snapshot> {
    if maps.is_empty() {
        return None;
    }
    let mut s = Snapshot {
        total: 0,
        cached: 0,
        cached_ram: 0,
        ram_unknown: 0,
        ram_method: crate::ram_residency::METHOD,
        ram_sample_ms: RAM_SAMPLE_MS,
        active: 0,
        top_k: 0,
        sample_ms: SAMPLE_MS,
        active_ms: ACTIVE_MS,
        layers: vec![],
    };
    for map in maps {
        map.append(running, &mut s);
    }
    s.layers.sort_by_key(|l| l.layer);
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_counts_exclude_vram_copies_and_preserve_unknown_and_draft_states() {
        let m = ExpertMap::new(4, 2, [(0, false), (3, true)]);
        m.0.ram
            .set(Mutex::new(RamState {
                sources: vec![[None, None, None], [None, None, None]],
                last: Some(Instant::now() + std::time::Duration::from_secs(3600)),
                refreshing: false,
                layers: vec!["110?".into(), "?101".into()],
            }))
            .ok()
            .unwrap();
        m.resident(0, 0, true);
        m.resident(3, 0, true);
        let s = snapshot(&[m.clone()], false).unwrap();
        assert_eq!(
            (s.total, s.cached, s.cached_ram, s.ram_unknown),
            (8, 2, 3, 1)
        );
        assert_eq!(s.layers[0].ram, "110?");
        assert_eq!(s.layers[1].ram, "?101");
        assert!(s.layers[1].draft);
        m.resident(0, 1, true);
        let s = snapshot(&[m], false).unwrap();
        assert_eq!(
            (s.cached, s.cached_ram),
            (3, 2),
            "GPU swaps take effect even between RAM samples"
        );
        let unknown = snapshot(&[ExpertMap::new(3, 1, [(1, false)])], false).unwrap();
        assert_eq!(unknown.layers[0].ram, "???");
        assert_eq!((unknown.cached_ram, unknown.ram_unknown), (0, 3));
    }

    #[test]
    fn residency_and_routing_are_independent_and_readers_do_not_consume_activity() {
        let m = ExpertMap::new(4, 2, [(0, false), (2, true)]);
        m.resident(0, 1, true);
        m.record(0, [0]); // no subscriber yet
        let first = snapshot(&[m.clone()], true).unwrap();
        assert_eq!((first.total, first.cached, first.active), (8, 1, 0));
        m.record(0, [0, 1, usize::MAX]);
        for _ in 0..2 {
            let s = snapshot(&[m.clone()], true).unwrap();
            assert_eq!(s.layers[0].resident, "0100");
            assert_eq!(s.layers[0].active, "1100");
            assert!(s.layers[1].draft);
            assert_eq!((s.cached, s.active), (1, 2));
        }
        assert_eq!(snapshot(&[m.clone()], false).unwrap().active, 0);
        m.resident(0, 1, false);
        m.resident(2, 3, true);
        assert_eq!(snapshot(&[m], false).unwrap().layers[1].resident, "0001");
    }

    #[test]
    fn old_activity_expires_and_split_parts_keep_layer_ids() {
        let a = ExpertMap::new(4, 2, [(3, false)]);
        let b = ExpertMap::new(4, 2, [(1, false)]);
        let maps = [a.clone(), b];
        snapshot(&maps, true);
        // Backdate the epoch; no sleeping and no timing-sensitive assertion.
        a.0.layers[3].as_ref().unwrap().used[0].store(1, Relaxed);
        let mut old = ExpertMap::new(4, 2, [(0, false)]);
        let state = Arc::get_mut(&mut old.0).unwrap();
        state.epoch = Instant::now() - std::time::Duration::from_millis(ACTIVE_MS + 100);
        state.layers[0].as_ref().unwrap().used[0].store(1, Relaxed);
        assert_eq!(snapshot(&[old], true).unwrap().active, 0);
        let s = snapshot(&maps, false).unwrap();
        assert_eq!(s.layers.iter().map(|l| l.layer).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(s.total, 8);
    }
    #[test]
    fn sampling_is_scoped_to_the_part_that_ran_and_stops_without_a_subscriber() {
        let mut m = ExpertMap::new(4, 2, [(1, false), (2, true)]);
        assert!(!m.wants_sample(1..2));
        snapshot(&[m.clone()], true);
        m.record(1, [1]);
        assert!(!m.wants_sample(1..2));
        assert!(m.wants_sample(2..3)); // an unvisited draft layer must not force reads of the main layers
        m.record(2, [3]);
        assert!(!m.wants_sample(1..3));
        let state = Arc::get_mut(&mut m.0).unwrap();
        state.epoch = Instant::now() - std::time::Duration::from_millis(LEASE_MS + 100);
        state.interested.store(1, Relaxed);
        assert!(!m.wants_sample(1..3));
        m.record(1, [2]);
        assert_eq!(m.0.layers[1].as_ref().unwrap().used[2].load(Relaxed), 0);
    }
}
