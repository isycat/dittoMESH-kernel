//! Hash maps and sets that give the same iteration order on every run.
//!
//! `std`'s default hasher is seeded at random per process, so any algorithm that walks a `HashMap`
//! or `HashSet` and lets the order decide something produces a different result each run. These
//! aliases use one fixed multiply-and-rotate hash instead. For the small integer keys the mesh code
//! uses (vertex, triangle and face indices, edge pairs) it is also several times cheaper than SipHash.
//!
//! Not for keys an attacker controls: the hash is not collision resistant.

use std::hash::{BuildHasher, Hasher};

pub type DetHashMap<K, V> = std::collections::HashMap<K, V, DetBuildHasher>;
pub type DetHashSet<K> = std::collections::HashSet<K, DetBuildHasher>;

/// A [`DetHashMap`] with room for `capacity` entries.
pub fn det_map_with_capacity<K, V>(capacity: usize) -> DetHashMap<K, V> {
    DetHashMap::with_capacity_and_hasher(capacity, DetBuildHasher::default())
}

/// A [`DetHashSet`] with room for `capacity` entries.
pub fn det_set_with_capacity<K>(capacity: usize) -> DetHashSet<K> {
    DetHashSet::with_capacity_and_hasher(capacity, DetBuildHasher::default())
}

#[derive(Clone, Copy, Debug)]
pub struct DetBuildHasher {
    seed: u64,
}

impl Default for DetBuildHasher {
    fn default() -> Self {
        Self { seed: current_seed() }
    }
}

impl BuildHasher for DetBuildHasher {
    type Hasher = DetHasher;

    fn build_hasher(&self) -> DetHasher {
        DetHasher { state: self.seed }
    }
}

#[cfg(not(test))]
fn current_seed() -> u64 {
    0
}

#[cfg(test)]
thread_local! {
    static TEST_SEED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn current_seed() -> u64 {
    TEST_SEED.with(|s| s.get())
}

/// Runs `f` with every map and set created on this thread hashing under `seed`, so a test can try
/// many iteration orders and prove a result does not hang on one lucky order.
#[cfg(test)]
pub fn with_test_seed<R>(seed: u64, f: impl FnOnce() -> R) -> R {
    let before = TEST_SEED.with(|s| s.replace(seed));
    let out = f();
    TEST_SEED.with(|s| s.set(before));
    out
}

const MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy)]
pub struct DetHasher {
    state: u64,
}

impl DetHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
}

impl Hasher for DetHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // hashbrown takes its control bits from the top of the hash and the bucket from the bottom,
        // so fold the well mixed high half down onto the low half.
        self.state ^ (self.state >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_le_bytes(chunk.try_into().expect("chunk of 8 bytes")));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut word = [0u8; 8];
            word[..rest.len()].copy_from_slice(rest);
            self.mix(u64::from_le_bytes(word));
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.mix(u64::from(v));
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.mix(u64::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.mix(u64::from(v));
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.mix(v);
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.mix(v as u64);
    }

    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.mix(u64::from(v as u32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iteration_order_is_the_same_for_the_same_inserts() {
        let build = || {
            let mut set: DetHashSet<(u32, u32)> = DetHashSet::default();
            for i in 0..5_000u32 {
                set.insert((i.wrapping_mul(2_654_435_761) % 9_973, i % 17));
            }
            set.into_iter().collect::<Vec<_>>()
        };
        assert_eq!(build(), build());
    }

    #[test]
    fn a_test_seed_changes_the_order_and_is_restored_afterwards() {
        let order = || {
            let mut set: DetHashSet<u32> = DetHashSet::default();
            set.extend(0..2_000u32);
            set.into_iter().collect::<Vec<_>>()
        };
        let plain = order();
        let seeded = with_test_seed(7, order);
        assert_ne!(plain, seeded, "A different seed must walk the set in a different order");
        assert_eq!(plain, order(), "The seed must not leak past the closure");
    }

    #[test]
    fn dense_index_keys_spread_over_the_table() {
        // Index keys are dense runs. A weak hash would crowd them into a few buckets and turn every
        // lookup into a scan. The table takes the bucket from the low bits and its tag from the top
        // seven, so neither may hold more than twice its fair share of 65,536 keys in a row.
        let mut low = [0u32; 256];
        let mut top = [0u32; 128];
        for i in 0..65_536u32 {
            let mut h = DetBuildHasher::default().build_hasher();
            h.write_u32(i);
            let hash = h.finish();
            low[(hash & 0xff) as usize] += 1;
            top[(hash >> 57) as usize] += 1;
        }
        let worst_low = low.iter().copied().max().unwrap_or(0);
        let worst_top = top.iter().copied().max().unwrap_or(0);
        assert!(worst_low <= 512, "Low hash bits must spread dense keys, worst bucket holds {worst_low}");
        assert!(worst_top <= 1024, "Top hash bits must spread dense keys, worst tag holds {worst_top}");
    }
}
