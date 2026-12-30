//! Builds the topology of a large mesh on all cores, with the same numbers that adding its faces one by
//! one gives: edges are numbered in the order in which the faces first use them.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{EMPTY_KEY, EdgeTable, HalfEdgeMesh, NONE, uninit_vec};
use crate::bitset::BitSet;
use crate::pool::parallel_for;

/// Faces from which it is quicker to share the work.
pub(super) const FACES: usize = 16_384;
const BUCKETS: usize = 1024;
const CHUNK: usize = 1 << 14;

/// A list that several threads fill, each its own places.
struct Slots<T>(*mut T);
// SAFETY: see `set`.
unsafe impl<T: Send> Sync for Slots<T> {}

impl<T: Copy> Slots<T> {
    fn of(list: &mut [T]) -> Self {
        Self(list.as_mut_ptr())
    }

    /// # Safety
    /// `at` is within the list, and no other thread touches that place meanwhile.
    unsafe fn set(&self, at: usize, value: T) {
        unsafe { *self.0.add(at) = value };
    }
}

/// Every half-edge with its edge, sorted by edge and then by number. Those whose lower vertices lie close
/// together share a bucket, and the second list tells where the buckets start.
fn sorted_by_edge(count: usize, vert_count: usize, edge_of: impl Fn(usize) -> u64 + Sync) -> (Vec<(u64, u32)>, Vec<usize>) {
    let bits = vert_count.max(1).next_power_of_two().trailing_zeros();
    let shift = 32 + bits.saturating_sub(BUCKETS.trailing_zeros());
    let bucket = |edge: u64| (edge >> shift) as usize & (BUCKETS - 1);
    let blocks = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).clamp(1, 32);
    let per_block = count.div_ceil(blocks);
    let of_block = |block: usize| (block * per_block).min(count)..((block + 1) * per_block).min(count);

    let mut next = vec![[0usize; BUCKETS]; blocks];
    let slots = Slots::of(&mut next);
    parallel_for(blocks, 1, |first, last| {
        for block in first..last {
            let mut counts = [0usize; BUCKETS];
            of_block(block).for_each(|h| counts[bucket(edge_of(h))] += 1);
            // SAFETY: every block belongs to one chunk.
            unsafe { slots.set(block, counts) };
        }
    });
    let mut starts = Vec::with_capacity(BUCKETS + 1);
    let mut total = 0;
    for b in 0..BUCKETS {
        starts.push(total);
        for counts in &mut next {
            total += std::mem::replace(&mut counts[b], total);
        }
    }
    starts.push(total);

    let mut sorted = uninit_vec::<(u64, u32)>(count);
    let slots = Slots::of(&mut sorted);
    parallel_for(blocks, 1, |first, last| {
        for block in first..last {
            let mut next = next[block];
            for h in of_block(block) {
                let edge = edge_of(h);
                let at = &mut next[bucket(edge)];
                // SAFETY: the places of a block within a bucket are its own.
                unsafe { slots.set(*at, (edge, h as u32)) };
                *at += 1;
            }
        }
    });
    let slots = Slots::of(&mut sorted);
    parallel_for(BUCKETS, 4, |first, last| {
        let slots = &slots;
        for b in first..last {
            // SAFETY: the buckets don't overlap.
            unsafe { std::slice::from_raw_parts_mut(slots.0.add(starts[b]), starts[b + 1] - starts[b]) }.sort_unstable();
        }
    });
    (sorted, starts)
}

impl EdgeTable {
    /// A table with room for `expected` edges that holds these ones. No edge may come twice.
    pub(super) fn of_edges(expected: usize, v0: &[u32], v1: &[u32], numbers: &[u32]) -> Self {
        Self::build_table(expected, numbers.len(), v0, v1, |idx| numbers[idx])
    }

    /// A table with room for `expected` edges that holds `0..count`. No edge may come twice.
    pub(super) fn of_all_edges(expected: usize, v0: &[u32], v1: &[u32], count: usize) -> Self {
        Self::build_table(expected, count, v0, v1, |idx| idx as u32)
    }

    fn build_table(expected: usize, count: usize, v0: &[u32], v1: &[u32], edge_at: impl Fn(usize) -> u32 + Sync) -> Self {
        const {
            assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>());
            assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>());
        }
        let mut table = Self::with_capacity(expected.max(count));
        let mask = table.keys.len() - 1;
        // SAFETY: `AtomicU64` has the same size and alignment as `u64`, and `table.keys` is uniquely borrowed here.
        let keys = unsafe { std::slice::from_raw_parts(table.keys.as_mut_ptr().cast::<AtomicU64>(), table.keys.len()) };
        let vals = Slots::of(&mut table.vals);
        parallel_for(count, CHUNK, |first, last| {
            for idx in first..last {
                let e = edge_at(idx);
                let key = Self::pack(v0[e as usize], v1[e as usize]);
                let mut slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & mask;
                while keys[slot].compare_exchange(EMPTY_KEY, key, Relaxed, Relaxed).is_err() {
                    slot = (slot + 1) & mask;
                }
                // SAFETY: whoever put the key there owns the slot.
                unsafe { vals.set(slot, e) };
            }
        });
        table.used = count;
        table
    }
}

/// See [`HalfEdgeMesh::from_polygons`]. Every face has three corners or more.
pub(super) fn from_polygons(vert_count: usize, face_offsets: &[u32], face_verts: &[u32]) -> HalfEdgeMesh {
    let first_corner = face_offsets[0] as usize;
    let face_count = face_offsets.len() - 1;
    let corners = &face_verts[first_corner..face_offsets[face_count] as usize];
    let count = corners.len();

    let mut face_first_he = uninit_vec::<u32>(face_count);
    let mut face_vert_count = uninit_vec::<u32>(face_count);
    let [mut he_next, mut he_prev, mut he_face, mut he_edge] = [(); 4].map(|()| uninit_vec::<u32>(count));
    let [mut he_radial_next, mut he_radial_prev, mut first_with_edge] = [(); 3].map(|()| uninit_vec::<u32>(count));
    let mut vert_he = vec![NONE; vert_count];
    {
        const {
            assert!(std::mem::size_of::<AtomicU32>() == std::mem::size_of::<u32>());
            assert!(std::mem::align_of::<AtomicU32>() == std::mem::align_of::<u32>());
        }
        // SAFETY: `AtomicU32` has the same size and alignment as `u32`, and `vert_he` is uniquely borrowed here.
        let vert_he_atomic = unsafe { std::slice::from_raw_parts(vert_he.as_mut_ptr().cast::<AtomicU32>(), vert_he.len()) };
        let [first_he, counts] = [&mut face_first_he, &mut face_vert_count].map(|list| Slots::of(list));
        let [next, prev, face] = [&mut he_next, &mut he_prev, &mut he_face].map(|list| Slots::of(list));
        parallel_for(face_count, CHUNK / 4, |first, last| {
            for f in first..last {
                let (start, end) = (face_offsets[f] as usize - first_corner, face_offsets[f + 1] as usize - first_corner);
                // SAFETY: every face, with its half-edges, belongs to one chunk.
                unsafe {
                    first_he.set(f, start as u32);
                    counts.set(f, (end - start) as u32);
                    for h in start..end {
                        next.set(h, if h + 1 == end { start } else { h + 1 } as u32);
                        prev.set(h, if h == start { end - 1 } else { h - 1 } as u32);
                        face.set(h, f as u32);
                    }
                }
                for h in start..end {
                    vert_he_atomic[corners[h] as usize].fetch_min(h as u32, Relaxed);
                }
            }
        });
    }

    let edge_of = |h: usize| EdgeTable::pack(corners[h], corners[he_next[h] as usize]);
    let (sorted, starts) = sorted_by_edge(count, vert_count, edge_of);
    {
        let [next, prev, first_with] = [&mut he_radial_next, &mut he_radial_prev, &mut first_with_edge].map(|list| Slots::of(list));
        parallel_for(BUCKETS, 8, |from, to| {
            for run in sorted[starts[from]..starts[to]].chunk_by(|a, b| a.0 == b.0) {
                let len = run.len();
                let h0 = run[0].1;
                if len == 2 {
                    let h1 = run[1].1;
                    // SAFETY: every half-edge has one edge, and every edge one bucket.
                    unsafe {
                        next.set(h0 as usize, h1);
                        prev.set(h0 as usize, h1);
                        first_with.set(h0 as usize, h0);
                        next.set(h1 as usize, h0);
                        prev.set(h1 as usize, h0);
                        first_with.set(h1 as usize, h0);
                    }
                } else if len == 1 {
                    // SAFETY: every half-edge has one edge, and every edge one bucket.
                    unsafe {
                        next.set(h0 as usize, h0);
                        prev.set(h0 as usize, h0);
                        first_with.set(h0 as usize, h0);
                    }
                } else {
                    for (i, &(_, h)) in run.iter().enumerate() {
                        let h = h as usize;
                        // SAFETY: every half-edge has one edge, and every edge one bucket.
                        unsafe {
                            next.set(h, run[if i + 1 == len { 0 } else { i + 1 }].1);
                            prev.set(h, run[if i == 0 { len - 1 } else { i - 1 }].1);
                            first_with.set(h, h0);
                        }
                    }
                }
            }
        });
    }
    drop(sorted);

    // The first half-edge with an edge gives it its number.
    let chunks = count.div_ceil(CHUNK);
    let firsts = |chunk: usize| (chunk * CHUNK..((chunk + 1) * CHUNK).min(count)).filter(|&h| first_with_edge[h] as usize == h);
    let mut numbers = vec![0usize; chunks + 1];
    let slots = Slots::of(&mut numbers);
    parallel_for(chunks, 1, |first, last| {
        for chunk in first..last {
            // SAFETY: every chunk writes its own count.
            unsafe { slots.set(chunk + 1, firsts(chunk).count()) };
        }
    });
    for chunk in 0..chunks {
        numbers[chunk + 1] += numbers[chunk];
    }
    let edge_count = numbers[chunks];
    let [mut edge_v0, mut edge_v1, mut edge_he] = [(); 3].map(|()| uninit_vec::<u32>(edge_count));
    let edge = Slots::of(&mut he_edge);
    {
        let [v0, v1, first_he] = [&mut edge_v0, &mut edge_v1, &mut edge_he].map(|list| Slots::of(list));
        parallel_for(chunks, 1, |first, last| {
            for chunk in first..last {
                for (e, h) in (numbers[chunk]..).zip(firsts(chunk)) {
                    let key = edge_of(h);
                    // SAFETY: every edge has one first half-edge.
                    unsafe {
                        v0.set(e, (key >> 32) as u32);
                        v1.set(e, key as u32);
                        first_he.set(e, h as u32);
                        edge.set(h, e as u32);
                    }
                }
            }
        });
    }
    parallel_for(count, CHUNK, |first, last| {
        for h in (first..last).filter(|&h| first_with_edge[h] as usize != h) {
            // SAFETY: the first half-edges have their numbers, and only they are read.
            unsafe { edge.set(h, *edge.0.add(first_with_edge[h] as usize)) };
        }
    });

    let edge_map = EdgeTable::of_all_edges(count, &edge_v0, &edge_v1, edge_count);
    HalfEdgeMesh {
        vert_count,
        vert_he,
        vert_alive: BitSet::filled(vert_count, true),
        edge_v0,
        edge_v1,
        edge_he,
        edge_alive: BitSet::filled(edge_count, true),
        he_origin: corners.to_vec(),
        he_next,
        he_prev,
        he_face,
        he_edge,
        he_radial_next,
        he_radial_prev,
        he_alive: BitSet::filled(count, true),
        face_first_he,
        face_vert_count,
        face_alive: BitSet::filled(face_count, true),
        edge_map,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every list of the topology, and the edge that the table gives for the ends of each edge.
    fn everything(mesh: &HalfEdgeMesh) -> (Vec<Vec<u32>>, Vec<Option<u32>>) {
        let lists = [
            &mesh.vert_he, &mesh.edge_v0, &mesh.edge_v1, &mesh.edge_he, &mesh.he_origin, &mesh.he_next, &mesh.he_prev, &mesh.he_face,
            &mesh.he_edge, &mesh.he_radial_next, &mesh.he_radial_prev, &mesh.face_first_he, &mesh.face_vert_count,
        ];
        let found = mesh.edge_v0.iter().zip(&mesh.edge_v1).map(|(&a, &b)| mesh.edge_map.get(b, a)).collect();
        (lists.map(Clone::clone).to_vec(), found)
    }

    #[test]
    fn all_cores_number_everything_as_one_by_one() {
        // A grid of quads and triangles with a border, an edge that three faces share, and a face that comes twice.
        let side = 150u32;
        let mut offsets = vec![0u32];
        let mut verts = Vec::new();
        let mut add = |face: &[u32]| {
            verts.extend_from_slice(face);
            offsets.push(verts.len() as u32);
        };
        for y in 0..side {
            for x in 0..side {
                let v = y * (side + 1) + x;
                let quad = [v, v + 1, v + side + 2, v + side + 1];
                if (x + y) % 3 == 0 {
                    add(&quad[..3]);
                    add(&[quad[0], quad[2], quad[3]]);
                } else {
                    add(&quad);
                }
            }
        }
        add(&[0, 1, 5000]);
        add(&[7, 8, side + 9, side + 8]);
        let vert_count = ((side + 1) * (side + 1)) as usize;
        assert!(offsets.len() > FACES);
        let shared = from_polygons(vert_count, &offsets, &verts);
        let mut single = HalfEdgeMesh::new(vert_count);
        for face in offsets.windows(2) {
            single.add_face(&verts[face[0] as usize..face[1] as usize]);
        }
        assert!(everything(&shared) == everything(&single));
        assert_eq!(shared.edge_alive.count_ones(), single.edge_alive.count_ones());
        assert_eq!((shared.he_alive.count_ones(), shared.face_alive.count_ones()), (single.he_alive.count_ones(), single.face_alive.count_ones()));
    }
}
