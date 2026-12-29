//! Large arrays in saved files: blocks that are packed and unpacked at the same time, each on its own.
//!
//! The packing is the LZ4 block format, which costs little more time than copying. A file is written as often as an artist saves, so
//! that counts for more than the last tenth of its size. The result does not depend on the number of threads.

use crate::deflate::parallel_map;
use crate::pool::parallel_for;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// The size of the blocks that [`put_bytes`] makes, as far as nothing else says where to cut.
const BLOCK: usize = 1 << 18;

/// How a block was packed, in its first byte.
const AS_IT_IS: u8 = 0;
const PACKED: u8 = 1;
/// The first bytes of all values come first, then the second ones, and so on.
const SHUFFLED: u8 = 2;

/// So many bytes tell how a block is best packed.
const SAMPLE: usize = 4096;

const MIN_MATCH: usize = 4;
const HASH_BITS: u32 = 13;
const MAX_DISTANCE: usize = 0xFFFF;
/// The format wants the last bytes of a block to be plain, and no match to begin close to them.
const LAST_PLAIN: usize = 5;
const LAST_START: usize = 12;

/// Writes `count` blocks. `raw` adds the bytes of one to an empty list, or leaves it empty for a block that the reader can do without.
/// `width` is how many bytes the values take that repeat in it.
pub(crate) fn put_blocks(count: usize, width: usize, out: &mut Vec<u8>, raw: impl Fn(usize, &mut Vec<u8>) + Sync) {
    let blocks = parallel_map(count, |i| {
        let mut bytes = Vec::new();
        raw(i, &mut bytes);
        if bytes.is_empty() { bytes } else { pack(&bytes, width) }
    });
    out.reserve(blocks.iter().map(|block| 4 + block.len()).sum());
    out.extend(blocks.iter().flat_map(|block| (block.len() as u32).to_le_bytes()));
    blocks.iter().for_each(|block| out.extend_from_slice(block));
}

/// The places of `count` blocks at the start of `bytes`, and how many bytes all of it takes. An empty one was left out.
pub(crate) fn find_blocks(bytes: &[u8], count: usize) -> Option<(Vec<Range<usize>>, usize)> {
    let sizes = bytes.get(..count.checked_mul(4)?)?;
    let mut end = sizes.len();
    let mut places = Vec::with_capacity(count);
    for size in sizes.chunks_exact(4) {
        let start = end;
        end = end.checked_add(u32::from_le_bytes([size[0], size[1], size[2], size[3]]) as usize)?;
        places.push(start..end);
    }
    (end <= bytes.len()).then_some((places, end))
}

/// Unpacks blocks that aren't empty. `take` gets their number and bytes, of which there have to be as many as `size` says.
pub(crate) fn get_blocks(bytes: &[u8], places: &[Range<usize>], width: usize, size: impl Fn(usize) -> usize + Sync, take: impl Fn(usize, &[u8]) + Sync) -> Option<()> {
    let sound = AtomicBool::new(true);
    parallel_for(places.len(), 1, |from, to| {
        for i in from..to {
            if places[i].is_empty() || !sound.load(Ordering::Relaxed) {
                continue;
            }
            match unpack(&bytes[places[i].clone()], width, size(i)) {
                Some(raw) => take(i, &raw),
                None => sound.store(false, Ordering::Relaxed),
            }
        }
    });
    sound.into_inner().then_some(())
}

/// Writes bytes whose number the reader knows.
pub(crate) fn put_bytes(bytes: &[u8], width: usize, out: &mut Vec<u8>) {
    let block = BLOCK / width * width;
    put_blocks(bytes.len().div_ceil(block), width, out, |i, raw| raw.extend_from_slice(&bytes[i * block..((i + 1) * block).min(bytes.len())]));
}

/// Reads `len` bytes, and tells how many bytes they took.
pub(crate) fn get_bytes(bytes: &[u8], len: usize, width: usize) -> Option<(Vec<u8>, usize)> {
    let block = BLOCK / width * width;
    let (places, taken) = find_blocks(bytes, len.div_ceil(block))?;
    if places.iter().any(Range::is_empty) {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    // SAFETY: `u8` is `Copy`; `get_blocks` writes every byte `0..len` before `Some(())` returns.
    unsafe { out.set_len(len) };
    let start = out.as_mut_ptr() as usize;
    get_blocks(bytes, &places, width, |i| block.min(len - i * block), |i, raw| {
        // SAFETY: each block has its own part of `out`, which outlives the loop, and `raw` is as long as that.
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), (start as *mut u8).add(i * block), raw.len()) }
    })?;
    Some((out, taken))
}

fn pack(raw: &[u8], width: usize) -> Vec<u8> {
    let mut places = vec![0u32; 1 << HASH_BITS];
    // Numbers that have been worked out differ in their last bytes, while the first ones repeat. A look at the middle tells.
    let sample = (raw.len() / 8).clamp(raw.len().min(SAMPLE), 4 * SAMPLE) / width * width;
    let middle = &raw[(raw.len() - sample) / 2 / width * width..][..sample];
    let plain = lz4_with_table(PACKED, middle, &mut places).len();
    let is_shuffled = width > 1 && plain > sample / 3 && {
        places.fill(0);
        lz4_with_table(SHUFFLED, &shuffle(middle, width), &mut places).len() < plain
    };
    places.fill(0);
    let mut best = if is_shuffled {
        lz4_with_table(SHUFFLED, &shuffle(raw, width), &mut places)
    } else {
        lz4_with_table(PACKED, raw, &mut places)
    };
    if best.len() > raw.len() {
        best.clear();
        best.push(AS_IT_IS);
        best.extend_from_slice(raw);
    }
    best
}

fn unpack(packed: &[u8], width: usize, size: usize) -> Option<Vec<u8>> {
    let (kind, packed) = packed.split_first()?;
    match *kind {
        AS_IT_IS => (packed.len() == size).then(|| packed.to_vec()),
        PACKED => un_lz4(packed, size),
        SHUFFLED => un_lz4(packed, size).map(|shuffled| unshuffle(&shuffled, width)),
        _ => None,
    }
}

#[inline]
fn uninit_bytes(len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len);
    // SAFETY: `u8` is `Copy`; callers overwrite all `len` bytes before returning.
    unsafe { v.set_len(len) };
    v
}

fn shuffle(raw: &[u8], width: usize) -> Vec<u8> {
    let count = raw.len() / width;
    if count == 0 {
        return raw.to_vec();
    }
    let body = count * width;
    match width {
        2 => {
            let mut out = uninit_bytes(raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let (p0, p1) = planes.split_at_mut(count);
            for (i, chunk) in raw[..body].chunks_exact(2).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
            }
            tail.copy_from_slice(&raw[body..]);
            out
        }
        4 => {
            let mut out = uninit_bytes(raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let (p0, rest) = planes.split_at_mut(count);
            let (p1, rest) = rest.split_at_mut(count);
            let (p2, p3) = rest.split_at_mut(count);
            for (i, chunk) in raw[..body].chunks_exact(4).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
                p2[i] = chunk[2];
                p3[i] = chunk[3];
            }
            tail.copy_from_slice(&raw[body..]);
            out
        }
        8 => {
            let mut out = uninit_bytes(raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let mut iter = planes.chunks_exact_mut(count);
            let ps: [&mut [u8]; 8] = std::array::from_fn(|_| iter.next().unwrap());
            for (i, chunk) in raw[..body].chunks_exact(8).enumerate() {
                for k in 0..8 {
                    ps[k][i] = chunk[k];
                }
            }
            tail.copy_from_slice(&raw[body..]);
            out
        }
        16 => {
            let mut out = uninit_bytes(raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let mut iter = planes.chunks_exact_mut(count);
            let ps: [&mut [u8]; 16] = std::array::from_fn(|_| iter.next().unwrap());
            for (i, chunk) in raw[..body].chunks_exact(16).enumerate() {
                for k in 0..16 {
                    ps[k][i] = chunk[k];
                }
            }
            tail.copy_from_slice(&raw[body..]);
            out
        }
        _ => {
            let mut out = Vec::with_capacity(raw.len());
            (0..width).for_each(|k| out.extend(raw[..body].iter().skip(k).step_by(width)));
            out.extend_from_slice(&raw[body..]);
            out
        }
    }
}

fn unshuffle(shuffled: &[u8], width: usize) -> Vec<u8> {
    let count = shuffled.len() / width;
    let body = count * width;
    let mut out = uninit_bytes(shuffled.len());
    if count > 0 {
        match width {
            2 => {
                let p0 = &shuffled[..count];
                let p1 = &shuffled[count..body];
                for (i, chunk) in out[..body].chunks_exact_mut(2).enumerate() {
                    chunk[0] = p0[i];
                    chunk[1] = p1[i];
                }
            }
            4 => {
                let p0 = &shuffled[..count];
                let p1 = &shuffled[count..count * 2];
                let p2 = &shuffled[count * 2..count * 3];
                let p3 = &shuffled[count * 3..body];
                for (i, chunk) in out[..body].chunks_exact_mut(4).enumerate() {
                    chunk[0] = p0[i];
                    chunk[1] = p1[i];
                    chunk[2] = p2[i];
                    chunk[3] = p3[i];
                }
            }
            8 => {
                let ps: [&[u8]; 8] = std::array::from_fn(|k| &shuffled[k * count..(k + 1) * count]);
                for (i, chunk) in out[..body].chunks_exact_mut(8).enumerate() {
                    for k in 0..8 {
                        chunk[k] = ps[k][i];
                    }
                }
            }
            16 => {
                let ps: [&[u8]; 16] = std::array::from_fn(|k| &shuffled[k * count..(k + 1) * count]);
                for (i, chunk) in out[..body].chunks_exact_mut(16).enumerate() {
                    for k in 0..16 {
                        chunk[k] = ps[k][i];
                    }
                }
            }
            _ => {
                for (k, bytes) in shuffled[..body].chunks_exact(count).enumerate() {
                    out[k..body].iter_mut().step_by(width).zip(bytes).for_each(|(out, byte)| *out = *byte);
                }
            }
        }
    }
    out[body..].copy_from_slice(&shuffled[body..]);
    out
}

#[inline(always)]
fn word(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// A number that goes on in further bytes after the 15 that fit into a token.
fn put_rest(mut rest: usize, out: &mut Vec<u8>) {
    while rest >= 255 {
        out.push(255);
        rest -= 255;
    }
    out.push(rest as u8);
}

fn put_sequence(plain: &[u8], repeat: Option<(usize, usize)>, out: &mut Vec<u8>) {
    let more = repeat.map_or(0, |(_, length)| length - MIN_MATCH);
    out.push((plain.len().min(15) << 4 | more.min(15)) as u8);
    if plain.len() >= 15 {
        put_rest(plain.len() - 15, out);
    }
    out.extend_from_slice(plain);
    if let Some((distance, _)) = repeat {
        out.extend_from_slice(&(distance as u16).to_le_bytes());
        if more >= 15 {
            put_rest(more - 15, out);
        }
    }
}

/// `first` and then `raw` as an LZ4 block using a caller-owned zeroed hash table.
fn lz4_with_table(first: u8, raw: &[u8], places: &mut [u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2 + 16);
    out.push(first);
    let (mut at, mut written, mut misses) = (0, 0, 0);
    let last_start = raw.len().saturating_sub(LAST_START);
    while at < last_start {
        let value = word(raw, at);
        // Places are counted from 1, and 0 stands for none.
        let place = &mut places[(value.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS)) as usize];
        let before = std::mem::replace(place, at as u32 + 1) as usize;
        if before == 0 || at + 1 - before > MAX_DISTANCE || word(raw, before - 1) != value {
            // Data that repeats nowhere is passed over quickly.
            at += 1 + (misses >> 6);
            misses += 1;
            continue;
        }
        let distance = at + 1 - before;
        let mut start = at;
        while start > written && start > distance && raw[start - 1] == raw[start - 1 - distance] {
            start -= 1;
        }
        let end = at + MIN_MATCH + common(raw, at + MIN_MATCH - distance, at + MIN_MATCH, raw.len() - LAST_PLAIN);
        put_sequence(&raw[written..start], Some((distance, end - start)), &mut out);
        (at, written, misses) = (end, end, 0);
    }
    put_sequence(&raw[written..], None, &mut out);
    out
}

/// How many bytes are the same from `a` and `b` on, with `b` before `end`.
#[inline]
fn common(data: &[u8], a: usize, b: usize, end: usize) -> usize {
    let (earlier, later) = (&data[a..], &data[b..end]);
    let mut n = 0;
    for (x, y) in earlier.chunks_exact(8).zip(later.chunks_exact(8)) {
        let differs = u64::from_le_bytes(x.try_into().expect("8 bytes")) ^ u64::from_le_bytes(y.try_into().expect("8 bytes"));
        if differs != 0 {
            return n + differs.trailing_zeros() as usize / 8;
        }
        n += 8;
    }
    n + earlier[n..].iter().zip(&later[n..]).take_while(|(x, y)| x == y).count()
}

/// The `size` bytes of an LZ4 block.
fn un_lz4(packed: &[u8], size: usize) -> Option<Vec<u8>> {
    fn length(short: u8, bytes: &mut &[u8]) -> Option<usize> {
        let mut length = usize::from(short);
        if length == 15 {
            loop {
                let (more, rest) = bytes.split_first()?;
                *bytes = rest;
                length += usize::from(*more);
                if *more != 255 {
                    break;
                }
            }
        }
        Some(length)
    }

    // A byte stands for 255 at most, so the size is known to be sound before the memory is taken.
    if size / 255 > packed.len() {
        return None;
    }
    let mut out = Vec::with_capacity(size);
    let mut bytes = packed;
    loop {
        let (token, rest) = bytes.split_first()?;
        bytes = rest;
        let plain = length(token >> 4, &mut bytes)?;
        if plain > size - out.len() {
            return None;
        }
        let (now, rest) = bytes.split_at_checked(plain)?;
        out.extend_from_slice(now);
        bytes = rest;
        if bytes.is_empty() {
            return (out.len() == size).then_some(out);
        }
        let (distance, rest) = bytes.split_first_chunk()?;
        bytes = rest;
        let distance = usize::from(u16::from_le_bytes(*distance));
        let mut count = length(token & 15, &mut bytes)? + MIN_MATCH;
        if distance == 0 || distance > out.len() || count > size - out.len() {
            return None;
        }
        let start = out.len() - distance;
        if distance >= count {
            out.extend_from_within(start..start + count);
        } else if distance == 1 {
            let byte = out[start];
            out.resize(out.len() + count, byte);
        } else {
            // What repeats may only just have been written, so it doubles with every round.
            while count > 0 {
                let now = count.min(out.len() - start);
                out.extend_from_within(start..start + now);
                count -= now;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize) -> Vec<u8> {
        let mut state = 1u32;
        std::iter::repeat_with(|| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .take(count)
        .collect()
    }

    fn samples() -> Vec<Vec<u8>> {
        let waves = |count: usize| (0..count).flat_map(|i| (i as f32 * 0.001).sin().to_le_bytes()).collect::<Vec<_>>();
        let mut mixed = noise(300);
        mixed.extend_from_slice(&[7; 5000]);
        mixed.extend_from_within(100..290);
        mixed.extend(noise(20));
        (0..40).map(|n| vec![3; n]).chain((0..40).map(noise)).chain([noise(70_000), waves(50_000), waves(200_000), vec![0; 1 << 20], mixed]).collect()
    }

    #[test]
    fn bytes_come_back_as_they_were() {
        for raw in samples() {
            for width in [1, 4, 12] {
                let mut packed = Vec::new();
                put_bytes(&raw, width, &mut packed);
                let size = packed.len();
                packed.extend_from_slice(b"what follows");
                assert_eq!(get_bytes(&packed, raw.len(), width), Some((raw.clone(), size)));
                assert!(size <= raw.len() + 5 * raw.len().div_ceil(BLOCK / 2), "{size} from {}", raw.len());
            }
        }
    }

    #[test]
    fn what_repeats_takes_little_room() {
        let size = |raw: &[u8], width| {
            let mut packed = Vec::new();
            put_bytes(raw, width, &mut packed);
            packed.len()
        };
        assert!(size(&vec![0; 1 << 20], 4) < 4500);
        let waves: Vec<u8> = (0..100_000).flat_map(|i| (i as f32 * 0.001).sin().to_le_bytes()).collect();
        assert!(size(&waves, 4) * 10 < waves.len() * 9);
    }

    #[test]
    fn damaged_blocks_are_refused_or_give_as_many_bytes() {
        for raw in samples().into_iter().filter(|raw| (1..6000).contains(&raw.len())) {
            let packed = pack(&raw, 4);
            assert_eq!(unpack(&packed, 4, raw.len() + 1), None);
            for at in 0..packed.len().min(400) {
                assert_ne!(unpack(&packed[..at], 4, raw.len()).as_ref(), Some(&raw));
                let mut other = packed.clone();
                other[at] ^= 0x55;
                assert!(unpack(&other, 4, raw.len()).is_none_or(|bytes| bytes.len() == raw.len()));
            }
        }
    }
}
