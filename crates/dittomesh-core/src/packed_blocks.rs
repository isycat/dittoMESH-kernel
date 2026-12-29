//! Large arrays in saved files: blocks that are packed and unpacked at the same time, each on its own.
//!
//! The packing is the LZ4 block format, which costs little more time than copying. A file is written as often as an artist saves, so
//! that counts for more than the last tenth of its size. The result does not depend on the number of threads.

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

struct PackScratch {
    places: Vec<u32>,
    shuffled: Vec<u8>,
    probe: Vec<u8>,
}

impl PackScratch {
    fn new() -> Self {
        Self {
            places: vec![0u32; 1 << HASH_BITS],
            shuffled: Vec::new(),
            probe: Vec::new(),
        }
    }
}

/// Writes `count` blocks. `raw` adds the bytes of one to an empty list, or leaves it empty for a block that the reader can do without.
/// `width` is how many bytes the values take that repeat in it.
pub(crate) fn put_blocks(count: usize, width: usize, out: &mut Vec<u8>, raw: impl Fn(usize, &mut Vec<u8>) + Sync) {
    let mut blocks: Vec<Vec<u8>> = vec![Vec::new(); count];
    let slots = blocks.as_mut_ptr() as usize;
    parallel_for(count, 1, |from, to| {
        let mut buf = Vec::new();
        let mut scratch = PackScratch::new();
        for i in from..to {
            buf.clear();
            raw(i, &mut buf);
            if !buf.is_empty() {
                let packed = pack_with_scratch(&buf, width, &mut scratch);
                // SAFETY: each index `i` in `from..to` belongs exclusively to this worker range.
                unsafe { *(slots as *mut Vec<u8>).add(i) = packed };
            }
        }
    });
    write_packed_blocks(&blocks, out);
}

/// Writes `count` blocks directly from borrowed slices without copying each block into a temporary buffer.
pub(crate) fn put_block_slices<'a>(count: usize, width: usize, out: &mut Vec<u8>, slice: impl Fn(usize) -> &'a [u8] + Sync) {
    let mut blocks: Vec<Vec<u8>> = vec![Vec::new(); count];
    let slots = blocks.as_mut_ptr() as usize;
    parallel_for(count, 1, |from, to| {
        let mut scratch = PackScratch::new();
        for i in from..to {
            let bytes = slice(i);
            if !bytes.is_empty() {
                let packed = pack_with_scratch(bytes, width, &mut scratch);
                // SAFETY: each index `i` in `from..to` belongs exclusively to this worker range.
                unsafe { *(slots as *mut Vec<u8>).add(i) = packed };
            }
        }
    });
    write_packed_blocks(&blocks, out);
}

fn write_packed_blocks(blocks: &[Vec<u8>], out: &mut Vec<u8>) {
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
        let mut scratch = Vec::new();
        let mut unshuffled = Vec::new();
        for i in from..to {
            if places[i].is_empty() || !sound.load(Ordering::Relaxed) {
                continue;
            }
            let packed = &bytes[places[i].clone()];
            let expected = size(i);
            let Some((&kind, body)) = packed.split_first() else {
                sound.store(false, Ordering::Relaxed);
                continue;
            };
            match kind {
                AS_IT_IS if body.len() == expected => take(i, body),
                PACKED if un_lz4_into(body, expected, &mut scratch) => take(i, &scratch),
                SHUFFLED if un_lz4_into(body, expected, &mut scratch) => {
                    unshuffle_into(&scratch, width, &mut unshuffled);
                    take(i, &unshuffled);
                }
                _ => sound.store(false, Ordering::Relaxed),
            }
        }
    });
    sound.into_inner().then_some(())
}

/// Writes bytes whose number the reader knows.
pub(crate) fn put_bytes(bytes: &[u8], width: usize, out: &mut Vec<u8>) {
    let block = BLOCK / width * width;
    put_block_slices(bytes.len().div_ceil(block), width, out, |i| &bytes[i * block..((i + 1) * block).min(bytes.len())]);
}

/// Reads `out.len()` bytes directly into `out`, and tells how many packed bytes they took.
pub(crate) fn get_bytes_into(bytes: &[u8], out: &mut [u8], width: usize) -> Option<usize> {
    let len = out.len();
    let block = BLOCK / width * width;
    let (places, taken) = find_blocks(bytes, len.div_ceil(block))?;
    if places.iter().any(Range::is_empty) {
        return None;
    }
    let start = out.as_mut_ptr() as usize;
    get_blocks(bytes, &places, width, |i| block.min(len - i * block), |i, raw| {
        // SAFETY: each block has its own part of `out`, which outlives the loop, and `raw` is as long as that.
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), (start as *mut u8).add(i * block), raw.len()) }
    })?;
    Some(taken)
}

/// Reads `len` bytes, and tells how many bytes they took.
#[cfg(test)]
pub(crate) fn get_bytes(bytes: &[u8], len: usize, width: usize) -> Option<(Vec<u8>, usize)> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).ok()?;
    // SAFETY: `u8` is `Copy`; `get_bytes_into` writes every byte `0..len` before `Some` returns.
    unsafe { out.set_len(len) };
    let taken = get_bytes_into(bytes, &mut out, width)?;
    Some((out, taken))
}

#[cfg(test)]
fn pack(raw: &[u8], width: usize) -> Vec<u8> {
    let mut scratch = PackScratch::new();
    pack_with_scratch(raw, width, &mut scratch)
}

fn pack_with_scratch(raw: &[u8], width: usize, scratch: &mut PackScratch) -> Vec<u8> {
    // Numbers that have been worked out differ in their last bytes, while the first ones repeat. A look at the middle tells.
    let sample = (raw.len() / 8).clamp(raw.len().min(SAMPLE), 4 * SAMPLE) / width * width;
    let mut best = if sample == raw.len() {
        let mut plain_out = Vec::with_capacity(raw.len() / 2 + 16);
        lz4_into(PACKED, raw, &mut scratch.places, &mut plain_out);
        if width > 1 && plain_out.len() > sample / 3 {
            shuffle_into(raw, width, &mut scratch.shuffled);
            lz4_into(SHUFFLED, &scratch.shuffled, &mut scratch.places, &mut scratch.probe);
            if scratch.probe.len() < plain_out.len() {
                plain_out.clear();
                plain_out.extend_from_slice(&scratch.probe);
            }
        }
        plain_out
    } else {
        let middle = &raw[(raw.len() - sample) / 2 / width * width..][..sample];
        lz4_into(PACKED, middle, &mut scratch.places, &mut scratch.probe);
        let plain = scratch.probe.len();
        let is_shuffled = width > 1 && plain > sample / 3 && {
            shuffle_into(middle, width, &mut scratch.shuffled);
            lz4_into(SHUFFLED, &scratch.shuffled, &mut scratch.places, &mut scratch.probe);
            scratch.probe.len() < plain
        };
        let mut out = Vec::with_capacity(raw.len() / 2 + 16);
        if is_shuffled {
            shuffle_into(raw, width, &mut scratch.shuffled);
            lz4_into(SHUFFLED, &scratch.shuffled, &mut scratch.places, &mut out);
        } else {
            lz4_into(PACKED, raw, &mut scratch.places, &mut out);
        }
        out
    };
    if best.len() > raw.len() {
        best.clear();
        best.push(AS_IT_IS);
        best.extend_from_slice(raw);
    }
    best
}

#[cfg(test)]
fn unpack(packed: &[u8], width: usize, size: usize) -> Option<Vec<u8>> {
    let (kind, packed) = packed.split_first()?;
    let mut scratch = Vec::new();
    match *kind {
        AS_IT_IS => (packed.len() == size).then(|| packed.to_vec()),
        PACKED => un_lz4_into(packed, size, &mut scratch).then_some(scratch),
        SHUFFLED => {
            if !un_lz4_into(packed, size, &mut scratch) {
                return None;
            }
            let mut out = Vec::new();
            unshuffle_into(&scratch, width, &mut out);
            Some(out)
        }
        _ => None,
    }
}

#[inline]
fn resize_uninit(out: &mut Vec<u8>, len: usize) {
    out.clear();
    out.reserve(len);
    // SAFETY: `u8` is `Copy`; callers overwrite all `len` bytes before reading.
    unsafe { out.set_len(len) };
}

fn shuffle_into(raw: &[u8], width: usize, out: &mut Vec<u8>) {
    let count = raw.len() / width;
    if count == 0 {
        out.clear();
        out.extend_from_slice(raw);
        return;
    }
    let body = count * width;
    match width {
        2 => {
            resize_uninit(out, raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let (p0, p1) = planes.split_at_mut(count);
            for (i, chunk) in raw[..body].chunks_exact(2).enumerate() {
                p0[i] = chunk[0];
                p1[i] = chunk[1];
            }
            tail.copy_from_slice(&raw[body..]);
        }
        4 => {
            resize_uninit(out, raw.len());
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
        }
        8 => {
            resize_uninit(out, raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let mut iter = planes.chunks_exact_mut(count);
            let ps: [&mut [u8]; 8] = std::array::from_fn(|_| iter.next().unwrap());
            for (i, chunk) in raw[..body].chunks_exact(8).enumerate() {
                for k in 0..8 {
                    ps[k][i] = chunk[k];
                }
            }
            tail.copy_from_slice(&raw[body..]);
        }
        16 => {
            resize_uninit(out, raw.len());
            let (planes, tail) = out.split_at_mut(body);
            let mut iter = planes.chunks_exact_mut(count);
            let ps: [&mut [u8]; 16] = std::array::from_fn(|_| iter.next().unwrap());
            for (i, chunk) in raw[..body].chunks_exact(16).enumerate() {
                for k in 0..16 {
                    ps[k][i] = chunk[k];
                }
            }
            tail.copy_from_slice(&raw[body..]);
        }
        _ => {
            out.clear();
            out.reserve(raw.len());
            (0..width).for_each(|k| out.extend(raw[..body].iter().skip(k).step_by(width)));
            out.extend_from_slice(&raw[body..]);
        }
    }
}

fn unshuffle_into(shuffled: &[u8], width: usize, out: &mut Vec<u8>) {
    let count = shuffled.len() / width;
    let body = count * width;
    out.clear();
    out.reserve(shuffled.len());
    // SAFETY: `u8` is `Copy`; all `shuffled.len()` bytes are written below before returning.
    unsafe { out.set_len(shuffled.len()) };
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

/// Writes `first` and then `raw` as an LZ4 block into `out` using a caller-owned hash table (cleared on entry).
fn lz4_into(first: u8, raw: &[u8], places: &mut [u32], out: &mut Vec<u8>) {
    places.fill(0);
    out.clear();
    out.reserve(raw.len() / 2 + 16);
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
        put_sequence(&raw[written..start], Some((distance, end - start)), out);
        (at, written, misses) = (end, end, 0);
    }
    put_sequence(&raw[written..], None, out);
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

/// Writes the `size` bytes of an LZ4 block into `out`.
fn un_lz4_into(packed: &[u8], size: usize, out: &mut Vec<u8>) -> bool {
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
        return false;
    }
    out.clear();
    out.reserve(size);
    let mut bytes = packed;
    loop {
        let Some((token, rest)) = bytes.split_first() else { return false };
        bytes = rest;
        let Some(plain) = length(token >> 4, &mut bytes) else { return false };
        if plain > size - out.len() {
            return false;
        }
        let Some((now, rest)) = bytes.split_at_checked(plain) else { return false };
        out.extend_from_slice(now);
        bytes = rest;
        if bytes.is_empty() {
            return out.len() == size;
        }
        let Some((distance, rest)) = bytes.split_first_chunk() else { return false };
        bytes = rest;
        let distance = usize::from(u16::from_le_bytes(*distance));
        let Some(extra) = length(token & 15, &mut bytes) else { return false };
        let mut count = extra + MIN_MATCH;
        if distance == 0 || distance > out.len() || count > size - out.len() {
            return false;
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
