//! The remesh from source triangles to a quad surface, stage by stage.

use super::extract::{SlabEdges, Surface, all_edges, build_surface};
use super::rays::{self, Source};
use super::runs::{self, SlabRuns};
use super::votes;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Lets another thread follow and stop a remesh.
#[derive(Default)]
pub struct JobControl {
    cancel: AtomicBool,
    /// Progress in thousandths.
    progress: AtomicU32,
}

impl JobControl {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    /// From 0 to 1.
    pub fn progress(&self) -> f32 {
        self.progress.load(Ordering::Relaxed) as f32 / 1000.0
    }
    pub(super) fn set_progress(&self, p: f32) {
        self.progress.store((p.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
    }
    pub(super) fn flag(&self) -> &AtomicBool {
        &self.cancel
    }
}

pub struct CoreParams {
    pub voxel: f32,
    /// 0 keeps each vertex at the mean of its crossings, 1 puts it on the source surface.
    pub project: f32,
    /// The remesh stops with [`CoreError::OverBudget`] when it would make more quads than this.
    pub max_quads: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CoreError {
    Cancelled,
    /// The source has no finite triangle, or the voxel size is not a positive number.
    Empty,
    OverBudget { quads_needed: u64 },
}

/// Times and counts of one remesh.
#[derive(Default, Debug, Clone)]
pub struct CoreStats {
    /// Rays, runs, sign repair, crossing edges, vertices and quads, in milliseconds.
    pub stage_ms: [f32; 5],
    pub hits: usize,
    pub leaking_rows: u32,
    /// Crossings with no source triangle that close a hole in the source.
    pub cap_crossings: u32,
    pub nodes_filled: usize,
    pub unplaced_edges: usize,
    pub inside_out: bool,
}

pub struct CoreOutput {
    pub surface: Surface,
    /// The lattice edge of every quad, slab by slab.
    pub edges: Vec<SlabEdges>,
    /// The solid the surface was built from.
    pub runs: Vec<SlabRuns>,
    /// Lowest lattice index of the padded bounds on each axis.
    pub lo: [i32; 3],
    pub stats: CoreStats,
}

#[cfg(not(target_arch = "wasm32"))]
fn now() -> Option<std::time::Instant> {
    Some(std::time::Instant::now())
}
#[cfg(target_arch = "wasm32")]
fn now() -> Option<std::time::Instant> {
    None
}
fn ms(since: Option<std::time::Instant>) -> f32 {
    since.map_or(0.0, |t| t.elapsed().as_secs_f32() * 1e3)
}

pub fn remesh_core(src: &Source, p: &CoreParams, job: Option<&JobControl>) -> Result<CoreOutput, CoreError> {
    if !p.voxel.is_finite() || p.voxel <= 0.0 {
        return Err(CoreError::Empty);
    }
    let cancel = job.map(JobControl::flag);
    let step = |f: f32| -> Result<(), CoreError> {
        if let Some(j) = job {
            j.set_progress(f);
            if j.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
        }
        Ok(())
    };
    let mut stats = CoreStats::default();

    let t = now();
    let Some(hits) = rays::cast(src, p.voxel, cancel) else {
        step(0.0)?;
        return Err(CoreError::Empty);
    };
    stats.hits = hits.total();
    stats.inside_out = hits.inside_out;
    stats.stage_ms[0] = ms(t);
    step(0.45)?;
    // Every quad comes from a crossing, and a closed surface has about as many on each axis.
    if hits.hits[0].len() as u64 > p.max_quads.saturating_mul(2) {
        return Err(CoreError::OverBudget { quads_needed: hits.total() as u64 });
    }

    let t = now();
    let mut runs = runs::sweep(&hits);
    stats.leaking_rows = runs.iter().map(|r| r.leaks).sum();
    if votes::needed(&hits, stats.leaking_rows) {
        (runs, stats.cap_crossings) = votes::vote(&hits, &runs);
    }
    stats.stage_ms[1] = ms(t);
    step(0.5)?;

    let t = now();
    stats.nodes_filled = runs::fix_saddles(&mut runs);
    stats.stage_ms[2] = ms(t);
    step(0.55)?;

    let t = now();
    let edges = all_edges(&hits, &runs);
    stats.unplaced_edges = edges.iter().map(|e| e.unplaced as usize).sum();
    let quads: u64 = edges.iter().map(|e| e.edges.len() as u64).sum();
    stats.stage_ms[3] = ms(t);
    if quads > p.max_quads {
        return Err(CoreError::OverBudget { quads_needed: quads });
    }
    if quads == 0 {
        return Err(CoreError::Empty);
    }
    step(0.7)?;

    let t = now();
    let surface = build_surface(src, &hits, &edges, p.voxel as f64, p.project);
    stats.stage_ms[4] = ms(t);
    step(0.95)?;
    Ok(CoreOutput { surface, edges, runs, lo: hits.lo, stats })
}
