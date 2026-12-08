//! A dense model's FFN split between VRAM and RAM. When the dense FFN weights do not fit in the VRAM the rest of the
//! model leaves, every layer keeps its leading inner rows on the GPU, about the same number in each: rows `..cut` of
//! `ffn_gate` and `ffn_up` and columns `..cut` of `ffn_down`. The CPU worker computes the rest at the same time. A SwiGLU FFN is a sum over its
//! inner dimension, so down · (silu(gate x) ⊙ up x) is the GPU part over `..cut` plus the CPU part over `cut..`.
//!
//! Decode reuses the MoE mailbox: the CPU part is one routed expert that always misses and the GPU part is the shared
//! expert, so `moe_route` raises the worker's request and `moe_combine` adds both parts into the residual. Prefill
//! copies each layer's CPU part into a VRAM staging buffer and runs it as GEMMs on the card.
//!
//! `SPARK_DENSE_SPLIT=0` turns the split off (a model that does not fit stops the load, as before).
//! `SPARK_DENSE_GPU_MB=N` gives the FFN weights and the staging buffer N MB of VRAM instead of what the load leaves
//! free; below the FFN's size it forces a split, which is how the tests exercise it on small models.

use crate::quant::GgmlType;
use crate::weights::Tensor;
use rayon::prelude::*;

/// Cut points are multiples of this many inner rows: the largest block of every supported type, so a column range of
/// `ffn_down` starts and ends on block boundaries and the CPU part's activations quantize in whole Q8_K blocks.
pub const ALIGN: usize = 256;

/// The CPU part of one layer: rows `cut..n_ff` of `ffn_gate` and `ffn_up` (read in place from the mapped file) and
/// columns `cut..n_ff` of `ffn_down`, copied once at load time into `down` (`n_embd` rows of `n_ff - cut` values).
pub struct DenseCpu {
    pub cut: usize,
    pub n_ff: usize,
    pub n_embd: usize,
    pub down: Box<[u8]>,
    pub down_ty: GgmlType,
    pub down_scale: f32,
}

impl DenseCpu {
    /// The CPU part of `ffn_down` as a tensor.
    pub fn down(&self) -> Tensor<'_> {
        Tensor {
            ty: self.down_ty,
            cols: self.n_ff - self.cut,
            rows: self.n_embd,
            data: &self.down,
            scale: self.down_scale,
        }
    }
}

/// Whether a dense FFN weight of type `ty` can be split at multiples of `ALIGN`. F16 is widened to F32 on upload (the
/// staging copies send raw bytes); the trellis and ternary types read rotated inputs.
pub fn sliceable(ty: GgmlType) -> bool {
    !matches!(
        ty,
        GgmlType::F16
            | GgmlType::TQ2T
            | GgmlType::TQK6
            | GgmlType::TQK7
            | GgmlType::PTQ1_0
            | GgmlType::PTQ1R
    ) && ALIGN % ty.block_elems() == 0
}

/// Rows `r0..r1` of `t`. Rows are independent, so a row range is a contiguous byte range.
pub fn rows<'a>(t: &Tensor<'a>, r0: usize, r1: usize) -> Tensor<'a> {
    let rb = t.row_bytes();
    Tensor {
        ty: t.ty,
        cols: t.cols,
        rows: r1 - r0,
        data: &t.data[r0 * rb..r1 * rb],
        scale: t.scale,
    }
}

/// Columns `c0..c1` of every row of `t`, as the bytes of a `t.rows` x `(c1 - c0)` tensor of the same type. Both ends
/// must fall on block boundaries.
pub fn cols(t: &Tensor, c0: usize, c1: usize) -> Vec<u8> {
    let be = t.ty.block_elems();
    assert!(
        c0 % be == 0 && c1 % be == 0 && c0 <= c1 && c1 <= t.cols,
        "columns {c0}..{c1} of {} ({} a block)",
        t.cols,
        be
    );
    let rb = t.row_bytes();
    let (b0, b1) = (t.ty.row_bytes(c0 as u64), t.ty.row_bytes(c1 as u64));
    let w = b1 - b0;
    let mut out = vec![0u8; t.rows * w];
    if w > 0 {
        out.par_chunks_mut(w).enumerate().for_each(|(r, o)| {
            o.copy_from_slice(&t.data[r * rb + b0..r * rb + b1]);
        });
    }
    out
}

/// Bytes of one layer's dense FFN, in the units the split takes: one inner row of `ffn_gate` and of `ffn_up`, and
/// `ALIGN` columns of `ffn_down` (all of its `n_embd` rows).
#[derive(Clone, Copy, Debug)]
pub struct LayerBytes {
    pub gate_row: usize,
    pub up_row: usize,
    pub down_unit: usize,
}

impl LayerBytes {
    /// Bytes of the inner rows `0..cut` (or of `rest` rows: the same sum).
    pub fn span(&self, n: usize) -> usize {
        n * (self.gate_row + self.up_row) + n / ALIGN * self.down_unit
    }
    /// The largest of the three matrix slices of `n` inner rows: what one staging copy holds.
    pub fn largest_slice(&self, n: usize) -> usize {
        (n * self.gate_row)
            .max(n * self.up_row)
            .max(n / ALIGN * self.down_unit)
    }
}

/// Where the split goes: the cut, the VRAM its GPU parts take and the staging buffer's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub cut: usize,
    pub gpu: usize,
    pub stage: usize,
}

/// The largest cut (a multiple of `ALIGN`, below `n_ff`) at which `layers` fit in `room` bytes: their GPU parts with
/// `extra` bytes a layer besides (the allocator's rounding, measured during the upload) and, with `staging`, the
/// staging buffer, at least `stage` bytes (what the layers placed before need). None when not even `ALIGN` rows a layer
/// fit. The load asks again before each layer with the layers left, so the cuts stay about equal: each layer's CPU part
/// runs beside a GPU part of about the same proportion.
pub fn fit(
    layers: &[LayerBytes],
    n_ff: usize,
    room: usize,
    extra: usize,
    staging: bool,
    stage: usize,
) -> Option<Plan> {
    if n_ff < 2 * ALIGN || n_ff % ALIGN != 0 {
        return None;
    }
    let mut cut = n_ff - ALIGN;
    while cut >= ALIGN {
        let gpu: usize = layers.iter().map(|l| l.span(cut) + extra).sum();
        let st = if staging {
            layers
                .iter()
                .map(|l| l.largest_slice(n_ff - cut))
                .max()
                .unwrap_or(0)
                .max(stage)
        } else {
            0
        };
        if gpu + st <= room {
            return Some(Plan {
                cut,
                gpu,
                stage: st,
            });
        }
        cut -= ALIGN;
    }
    None
}

/// `SPARK_DENSE_SPLIT=0` turns the split off.
pub fn enabled() -> bool {
    std::env::var("SPARK_DENSE_SPLIT").as_deref() != Ok("0")
}

/// `SPARK_DENSE_GPU_MB`: the VRAM budget of the dense FFN weights and the staging buffer, in bytes.
pub fn gpu_budget() -> Option<usize> {
    std::env::var("SPARK_DENSE_GPU_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| mb << 20)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> LayerBytes {
        // A Q4_K FFN of n_embd 5120: 2880 bytes a gate or up row, 256 columns of down = 5120 rows of 144 bytes.
        LayerBytes {
            gate_row: 2880,
            up_row: 2880,
            down_unit: 5120 * 144,
        }
    }

    #[test]
    fn the_plan_takes_the_largest_cut_that_fits() {
        let ls = vec![layer(); 4];
        let n_ff = 4096;
        let all: usize = ls.iter().map(|l| l.span(n_ff)).sum();
        // Everything but one block row fits, without staging.
        let p = fit(&ls, n_ff, all, 0, false, 0).unwrap();
        assert_eq!(p.cut, n_ff - ALIGN);
        assert_eq!(p.stage, 0);
        // Half the bytes: the cut is the largest multiple of 256 whose four GPU parts fit.
        let p = fit(&ls, n_ff, all / 2, 0, false, 0).unwrap();
        assert_eq!(p.cut % ALIGN, 0);
        assert!(p.gpu <= all / 2);
        assert!(ls.iter().map(|l| l.span(p.cut + ALIGN)).sum::<usize>() > all / 2);
        assert_eq!(p.cut, 2048);
    }

    #[test]
    fn staging_comes_out_of_the_same_budget() {
        let ls = vec![layer(); 4];
        let n_ff = 4096;
        let all: usize = ls.iter().map(|l| l.span(n_ff)).sum();
        let without = fit(&ls, n_ff, all / 2, 0, false, 0).unwrap();
        let with = fit(&ls, n_ff, all / 2, 0, true, 0).unwrap();
        assert!(with.cut < without.cut);
        assert_eq!(with.stage, layer().largest_slice(n_ff - with.cut));
        assert!(with.gpu + with.stage <= all / 2);
    }

    #[test]
    fn measured_overhead_and_placed_staging_lower_the_cut() {
        let ls = vec![layer(); 4];
        let n_ff = 4096;
        let all: usize = ls.iter().map(|l| l.span(n_ff)).sum();
        let base = fit(&ls, n_ff, all / 2, 0, true, 0).unwrap();
        // 8 MB a layer of allocator rounding: four layers need 32 MB more, so the cut drops by at least one step.
        let over = fit(&ls, n_ff, all / 2, 8 << 20, true, 0).unwrap();
        assert!(over.cut < base.cut);
        assert!(over.gpu + over.stage <= all / 2);
        assert_eq!(
            over.gpu,
            ls.iter()
                .map(|l| l.span(over.cut) + (8 << 20))
                .sum::<usize>()
        );
        // A layer placed before needed a larger staging buffer: it stays, and comes out of the room.
        let big = layer().largest_slice(n_ff - ALIGN) * 4;
        let held = fit(&ls, n_ff, all / 2, 0, true, big).unwrap();
        assert_eq!(held.stage, big);
        assert!(held.cut <= base.cut);
        assert!(held.gpu + held.stage <= all / 2);
    }

    #[test]
    fn too_little_vram_gives_no_plan() {
        assert_eq!(fit(&[layer()], 4096, 1 << 20, 0, true, 0), None);
        assert_eq!(
            fit(&[layer()], 256, usize::MAX, 0, false, 0),
            None,
            "one block row"
        );
        assert_eq!(
            fit(&[layer()], 1000, usize::MAX, 0, false, 0),
            None,
            "not a multiple of 256"
        );
    }

    #[test]
    fn column_ranges_are_whole_blocks_of_each_row() {
        // Q8_0: 34 bytes a block of 32 values; two rows of 512 values (16 blocks), each byte its own index.
        let (nr, nc) = (2, 512);
        let rb = GgmlType::Q8_0.row_bytes(nc as u64);
        let data: Vec<u8> = (0..nr * rb).map(|i| (i % 251) as u8).collect();
        let t = Tensor {
            ty: GgmlType::Q8_0,
            cols: nc,
            rows: nr,
            data: &data,
            scale: 1.0,
        };
        let right = cols(&t, 256, 512);
        assert_eq!(right.len(), nr * 8 * 34);
        for r in 0..nr {
            assert_eq!(
                &right[r * 272..(r + 1) * 272],
                &data[r * rb + 272..(r + 1) * rb]
            );
        }
        let left = cols(&t, 0, 256);
        for r in 0..nr {
            assert_eq!(&left[r * 272..(r + 1) * 272], &data[r * rb..r * rb + 272]);
        }
        assert_eq!(rows(&t, 1, 2).data, &data[rb..2 * rb]);
    }

    #[test]
    fn f16_and_rotated_types_do_not_split() {
        assert!(!sliceable(GgmlType::F16));
        assert!(!sliceable(GgmlType::TQK6));
        assert!(sliceable(GgmlType::Q4K));
        assert!(sliceable(GgmlType::Q8_0));
        assert!(sliceable(GgmlType::IQ4XS));
        assert!(sliceable(GgmlType::BF16));
    }
}
