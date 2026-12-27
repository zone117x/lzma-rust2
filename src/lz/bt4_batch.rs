//! The BT4 match finder, a block of positions at a time.
//!
//! [`Bt4`](super::bt4::Bt4) looks for the matches of one position when the encoder asks for them
//! and spends most of its time waiting for memory: each step from a node of a tree to the next
//! misses the cache. The search here gets the matches of a whole block of positions before the
//! encoder asks for them. That allows two things.
//!
//! - The positions with the same hash of four bytes form a tree of their own, so the searches of
//!   positions with different hashes have nothing in common. A thread makes several of them at
//!   once, one step each in turn, and what a step needs is fetched into the cache while the
//!   others take theirs.
//! - For the same reason the trees are dealt to a few shards, by the hash, and different threads
//!   can work on different shards.
//!
//! The matches are those that `Bt4` finds, so the output of the encoder does not depend on any
//! of this.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::{
    hash234::{CRC_TABLE, HASH2_MASK, HASH2_SIZE, HASH3_MASK, HASH3_SIZE, Hash234},
    prefetch,
};

/// The most positions in a block.
pub(super) const BLOCK: usize = 1 << BLOCK_BITS;
const BLOCK_BITS: u32 = 14;

/// The most shards, since `Prepared::place` has 16 bits for the shard and the place in it.
const SHARDS_MAX: usize = 1 << (16 - BLOCK_BITS);

/// How many searches a thread makes at once.
const LANES: usize = 12;

/// How many positions ahead the slot in the hash table is fetched.
const HEADS_AHEAD: usize = 16;

/// A match found with the hash of four bytes is at least this long.
const LEN_MIN: u32 = 4;

/// Stands in `Prepared::short` for no match.
pub(super) const NO_MATCH: u32 = u32::MAX;

/// The bits of an entry of `Found::index` that hold the number of matches.
const COUNT_BITS: u32 = 9;
const COUNT_MASK: u32 = (1 << COUNT_BITS) - 1;

/// What the search depends on.
#[derive(Debug, Clone, Copy)]
pub(super) struct Params {
    pub(super) nice_len: u32,
    depth_limit: u32,
    /// Positions this far back or further are out of reach.
    pub(super) cyclic_size: u32,
    /// The nodes the trees have room for. There are more than `cyclic_size`, because a shard
    /// that is ahead of another must not overwrite nodes that the other can still reach.
    slots: u32,
    /// What to add to a position before its node is computed.
    slot_shift: u32,
    hash4_mask: u32,
    shard_bits: u32,
}

impl Params {
    /// `lead` is how many positions a shard can be ahead of another.
    pub(super) fn new(
        dict_size: u32,
        nice_len: u32,
        depth_limit: i32,
        shards: usize,
        lead: usize,
    ) -> Self {
        debug_assert!(shards.is_power_of_two() && shards <= SHARDS_MAX);
        let cyclic_size = dict_size + 1;
        Self {
            nice_len,
            depth_limit: if depth_limit > 0 {
                depth_limit as u32
            } else {
                16 + nice_len / 2
            },
            cyclic_size,
            slots: cyclic_size + lead as u32,
            slot_shift: 0,
            hash4_mask: Hash234::get_hash4_size(dict_size) - 1,
            shard_bits: shards.trailing_zeros(),
        }
    }

    pub(super) fn shards(&self) -> usize {
        1 << self.shard_bits
    }

    /// The first position there is, which leaves every entry of an empty table out of reach.
    pub(super) fn first_position(&self) -> u32 {
        self.cyclic_size
    }

    pub(super) fn new_tree(&self) -> Tree {
        // The collection takes over the zeroed memory, which the system hands out page by page
        // as it is used.
        let nodes: Vec<u32> = vec![0; self.slots as usize * 2];
        Tree {
            nodes: nodes.into_iter().map(AtomicU32::new).collect(),
        }
    }

    pub(super) fn new_heads(&self) -> Vec<u32> {
        vec![0; (self.hash4_mask as usize + 1) >> self.shard_bits]
    }

    /// Where the node of a position is.
    #[inline(always)]
    fn slot(&self, position: u32) -> u32 {
        ((position as u64 + self.slot_shift as u64) % self.slots as u64) as u32
    }

    /// Where the node of `delta` positions before the one at `slot` is.
    #[inline(always)]
    fn slot_before(&self, slot: u32, delta: u32) -> u32 {
        let wrap = if delta > slot { self.slots } else { 0 };
        slot.wrapping_sub(delta).wrapping_add(wrap)
    }

    /// Lets every position keep its node when `offset` is taken from all of them.
    pub(super) fn lower_positions(&mut self, offset: u32) {
        let shift = self.slot_shift as u64 + offset as u64;
        self.slot_shift = (shift % self.slots as u64) as u32;
    }
}

/// The nodes of the trees of all shards, two children for each position in reach.
///
/// The shards share it, but never a node: a node belongs to a position, and a position to a
/// shard. So the order in which other threads see a change does not matter.
#[derive(Debug)]
pub(super) struct Tree {
    nodes: Vec<AtomicU32>,
}

impl Tree {
    #[inline(always)]
    fn get(&self, index: u32) -> u32 {
        #[cfg(feature = "optimization")]
        // SAFETY: Every index is twice a slot, or one more. `Params::slot_before` returns slots
        // below `Params::slots`, half the number of nodes, for a slot below it and a delta of
        // less than `Params::cyclic_size`, which is less than `Params::slots`.
        unsafe {
            debug_assert!((index as usize) < self.nodes.len());
            self.nodes.get_unchecked(index as usize).load(Relaxed)
        }
        #[cfg(not(feature = "optimization"))]
        self.nodes[index as usize].load(Relaxed)
    }

    #[inline(always)]
    fn set(&self, index: u32, position: u32) {
        #[cfg(feature = "optimization")]
        // SAFETY: As in `get`.
        unsafe {
            debug_assert!((index as usize) < self.nodes.len());
            self.nodes
                .get_unchecked(index as usize)
                .store(position, Relaxed);
        }
        #[cfg(not(feature = "optimization"))]
        self.nodes[index as usize].store(position, Relaxed);
    }

    /// Lowers every position by `offset`. Nothing else may use the tree meanwhile.
    pub(super) fn normalize(&self, offset: u32) {
        for node in &self.nodes {
            node.store(node.load(Relaxed).saturating_sub(offset), Relaxed);
        }
    }
}

/// The input that the positions are in.
#[derive(Clone, Copy)]
pub(super) struct Input<'a> {
    pub(super) buf: &'a [u8],
    /// The position of the first byte of `buf`.
    pub(super) base: u32,
    /// The position of the first byte of the stream. Positions of an earlier stream are out of
    /// reach from here on.
    pub(super) origin: u32,
}

impl Input<'_> {
    /// Whether the buffer still has everything within reach of `position`.
    fn has_history_of(&self, position: u32, params: &Params) -> bool {
        position >= self.base
            && (self.base <= self.origin || position - self.base >= params.cyclic_size - 1)
    }
}

/// The last positions of each hash of two and of three bytes.
#[derive(Debug)]
pub(super) struct ShortHeads {
    hash2: Vec<u32>,
    hash3: Vec<u32>,
}

impl ShortHeads {
    pub(super) fn new() -> Self {
        Self {
            hash2: vec![0; HASH2_SIZE as usize],
            hash3: vec![0; HASH3_SIZE as usize],
        }
    }

    pub(super) fn normalize(&mut self, offset: u32) {
        normalize(&mut self.hash2, offset);
        normalize(&mut self.hash3, offset);
    }
}

/// Lowers every position by `offset`, those before it to 0, which is out of reach.
pub(super) fn normalize(positions: &mut [u32], offset: u32) {
    for position in positions {
        *position = position.saturating_sub(offset);
    }
}

/// A position of a shard.
#[derive(Debug, Clone, Copy)]
struct Item {
    /// Counted from the start of the block.
    offset: u32,
    /// Its slot in the hash table of the shard.
    slot: u32,
}

/// A block of positions with everything but the matches of four bytes and more.
#[derive(Debug, Default)]
pub(super) struct Prepared {
    /// The first position.
    pub(super) start: u32,
    pub(super) len: usize,
    /// For each position how far back the last one with the same hash of two bytes is, and of
    /// three bytes, if the bytes are the same as well. Otherwise `NO_MATCH`.
    pub(super) short: Vec<[u32; 2]>,
    /// For each position the shard, in the upper bits, and its place in the shard's lists.
    place: Vec<u16>,
    /// The positions of each shard, in order.
    items: Vec<Vec<Item>>,
}

impl Prepared {
    /// The matches of four bytes and more at `offset`, the shortest first. Their lengths end at
    /// the nice length, and a match of that length may go on.
    #[inline(always)]
    pub(super) fn matches<'a>(&self, found: &'a [Found], offset: usize) -> &'a [[u32; 2]] {
        let place = self.place[offset] as usize;
        let found = &found[place >> BLOCK_BITS];
        let entry = found.index[place & (BLOCK - 1)];
        let start = (entry >> COUNT_BITS) as usize;
        &found.matches[start..start + (entry & COUNT_MASK) as usize]
    }

    /// Deals the `len` positions from `start` on to the shards. Each has four bytes at least.
    pub(super) fn fill(
        &mut self,
        params: &Params,
        input: Input<'_>,
        heads: &mut ShortHeads,
        start: u32,
        len: usize,
    ) {
        debug_assert!(len <= BLOCK);
        self.start = start;
        self.len = len;
        self.short.clear();
        self.place.clear();
        self.items.resize_with(params.shards(), Vec::new);
        for items in &mut self.items {
            items.clear();
        }
        let shard_mask = params.shards() as u32 - 1;
        let hash2_table: &mut [u32; HASH2_SIZE as usize] = as_array(&mut heads.hash2);
        let hash3_table: &mut [u32; HASH3_SIZE as usize] = as_array(&mut heads.hash3);
        let from = (start - input.base) as usize;
        let bytes = &input.buf[from..from + len + 3];
        for (offset, bytes) in bytes.windows(4).enumerate() {
            let position = start + offset as u32;
            let hash = CRC_TABLE[bytes[0] as usize] ^ (bytes[1] as u32);
            let hash2 = &mut hash2_table[(hash & HASH2_MASK) as usize];
            let hash = hash ^ ((bytes[2] as u32) << 8);
            let hash3 = &mut hash3_table[(hash & HASH3_MASK) as usize];
            let hash = (hash ^ (CRC_TABLE[bytes[3] as usize] << 5)) & params.hash4_mask;
            self.short.push([position - *hash2, position - *hash3]);
            *hash2 = position;
            *hash3 = position;

            let shard = hash & shard_mask;
            let items = &mut self.items[shard as usize];
            self.place
                .push((shard << BLOCK_BITS) as u16 | items.len() as u16);
            items.push(Item {
                offset: offset as u32,
                slot: hash >> params.shard_bits,
            });
        }

        // In a loop of its own, whose reads do not wait for each other. The hashes make sure that
        // all bytes are the same if the first one is.
        for (offset, deltas) in self.short.iter_mut().enumerate() {
            let at = from + offset;
            let here = input.buf[at];
            for delta in deltas {
                let there = input.buf.get(at.wrapping_sub(*delta as usize));
                let is_match = *delta < params.cyclic_size && there == Some(&here);
                *delta = if is_match { *delta } else { NO_MATCH };
            }
        }
    }
}

fn as_array<const N: usize>(table: &mut [u32]) -> &mut [u32; N] {
    table
        .try_into()
        .expect("the table has the size of the hash")
}

/// The matches of a shard's positions in a block.
#[derive(Debug, Default)]
pub(super) struct Found {
    /// For each position where its matches begin, and in the lower bits how many there are.
    index: Vec<u32>,
    /// Lengths and distances. A distance is one for the byte before.
    pub(super) matches: Vec<[u32; 2]>,
}

/// One search on its way.
#[derive(Clone, Copy, Default)]
struct Lane {
    /// Which of the shard's positions in the block.
    item: u32,
    position: u32,
    /// The first byte at the position, in the input.
    at: usize,
    /// The node of the position.
    slot: u32,
    /// The match to look at next, and its node.
    candidate: u32,
    pair: u32,
    /// Where the next node that sorts behind and before the bytes at the position is to be
    /// linked, and how many bytes the last one of each kind has in common with them. Indexed by
    /// the outcome of the comparison, which no branch predictor can tell in advance.
    links: [u32; 2],
    lens: [u32; 2],
    depth: u32,
    len_best: u32,
    /// Where in the scratch space its matches are, and how many.
    matches: usize,
    count: usize,
}

/// Memory for the matches of the searches on their way.
#[derive(Debug, Default)]
pub(super) struct Scratch {
    matches: Vec<[u32; 2]>,
}

impl Found {
    /// Searches the trees of a shard for the matches of its positions in `block`, and puts the
    /// positions into the trees. Each position has as many bytes as the nice length.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill(
        &mut self,
        params: &Params,
        input: Input<'_>,
        tree: &Tree,
        heads: &mut [u32],
        block: &Prepared,
        shard: usize,
        scratch: &mut Scratch,
    ) {
        assert!(input.has_history_of(block.start, params));
        let items = block.items[shard].as_slice();
        self.matches.clear();
        self.index.clear();
        self.index.resize(items.len(), 0);

        // The comparison of eight bytes at a time can read this far behind a position.
        let reach = params.nice_len + 8;
        let end = (input.base as u64 + input.buf.len() as u64).saturating_sub(reach as u64);
        let is_roomy = |item: &Item| u64::from(block.start + item.offset) <= end;
        let roomy = if block.start as u64 + block.len as u64 <= end {
            items.len()
        } else {
            items.partition_point(is_roomy)
        };
        self.fill_roomy(
            params,
            input,
            tree,
            heads,
            block.start,
            &items[..roomy],
            scratch,
        );
        for (index, item) in items.iter().enumerate().skip(roomy) {
            let position = block.start + item.offset;
            let candidate = core::mem::replace(&mut heads[item.slot as usize], position);
            let start = self.matches.len();
            search(
                params,
                input,
                tree,
                position,
                candidate,
                params.nice_len,
                |found| self.matches.push(found),
            );
            self.index[index] = entry(start, self.matches.len());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_roomy(
        &mut self,
        params: &Params,
        input: Input<'_>,
        tree: &Tree,
        heads: &mut [u32],
        block_start: u32,
        items: &[Item],
        scratch: &mut Scratch,
    ) {
        let nice_len = params.nice_len;
        let matches_max = nice_len as usize;
        scratch.matches.resize(LANES * matches_max, [0; 2]);
        let mut lanes = [Lane::default(); LANES];
        for (index, lane) in lanes.iter_mut().enumerate() {
            lane.matches = index * matches_max;
        }
        let first_slot = params.slot(block_start);
        let mut active = 0;
        let mut next = 0;
        loop {
            while active < LANES && next < items.len() {
                if let Some(item) = items.get(next + HEADS_AHEAD) {
                    prefetch(heads, item.slot as usize);
                }
                let item = items[next];
                let position = block_start + item.offset;
                let head = &mut heads[item.slot as usize];
                let candidate = *head;
                let delta = position - candidate;
                // The search of a position of the same tree has to end first.
                if delta < BLOCK as u32
                    && lanes[..active]
                        .iter()
                        .any(|lane| lane.position == candidate)
                {
                    break;
                }
                *head = position;
                let slot = first_slot + item.offset;
                let slot = if slot < params.slots {
                    slot
                } else {
                    slot - params.slots
                };
                next += 1;
                if delta >= params.cyclic_size {
                    tree.set(slot * 2, 0);
                    tree.set(slot * 2 + 1, 0);
                    continue;
                }
                let lane = &mut lanes[active];
                active += 1;
                *lane = Lane {
                    item: next as u32 - 1,
                    position,
                    at: (position - input.base) as usize,
                    slot,
                    candidate,
                    pair: params.slot_before(slot, delta) * 2,
                    links: [slot * 2 + 1, slot * 2],
                    lens: [0; 2],
                    depth: params.depth_limit,
                    len_best: LEN_MIN - 1,
                    matches: lane.matches,
                    count: 0,
                };
                prefetch(&tree.nodes, lane.pair as usize);
                prefetch(input.buf, lane.at - delta as usize);
            }
            if active == 0 {
                break;
            }

            let mut index = 0;
            while index < active {
                let lane = &mut lanes[index];
                let delta = lane.position - lane.candidate;
                let known = lane.lens[0].min(lane.lens[1]);
                let (len, side) = compare(input.buf, lane.at, delta, known, nice_len);
                let pair = lane.pair;
                if len > lane.len_best {
                    lane.len_best = len;
                    scratch.matches[lane.matches + lane.count] = [len, delta];
                    lane.count += 1;
                }
                let is_done = if len >= nice_len {
                    tree.set(lane.links[1], tree.get(pair));
                    tree.set(lane.links[0], tree.get(pair + 1));
                    true
                } else {
                    tree.set(lane.links[side], lane.candidate);
                    let link = pair + side as u32;
                    lane.links[side] = link;
                    lane.lens[side] = len;
                    lane.candidate = tree.get(link);
                    lane.depth -= 1;
                    let delta = lane.position - lane.candidate;
                    if lane.depth == 0 || delta >= params.cyclic_size {
                        tree.set(lane.links[0], 0);
                        tree.set(lane.links[1], 0);
                        true
                    } else {
                        lane.pair = params.slot_before(lane.slot, delta) * 2;
                        let known = lane.lens[0].min(lane.lens[1]) as usize;
                        prefetch(&tree.nodes, lane.pair as usize);
                        prefetch(input.buf, lane.at + known - delta as usize);
                        false
                    }
                };
                if is_done {
                    let start = self.matches.len();
                    // Mostly a few, for which a copy with memcpy takes longer.
                    for &found in &scratch.matches[lane.matches..lane.matches + lane.count] {
                        self.matches.push(found);
                    }
                    self.index[lane.item as usize] = entry(start, self.matches.len());
                    active -= 1;
                    lanes.swap(index, active);
                } else {
                    index += 1;
                }
            }
        }
    }
}

/// An entry of `Found::index`.
#[inline(always)]
fn entry(start: usize, end: usize) -> u32 {
    (start as u32) << COUNT_BITS | (end - start) as u32
}

/// How many bytes, up to `limit`, those at `at` have in common with those `delta` before, when
/// `len` of them are known to be the same, and whether the first one that differs is larger at
/// `at`. The buffer goes on for eight bytes behind the limit.
#[inline(always)]
fn compare(buf: &[u8], at: usize, delta: u32, mut len: u32, limit: u32) -> (u32, usize) {
    loop {
        let here = read_u64(buf, at + len as usize);
        let there = read_u64(buf, at + len as usize - delta as usize);
        let difference = here ^ there;
        if difference != 0 {
            len += difference.trailing_zeros() / 8;
            let is_larger = there.swap_bytes() < here.swap_bytes();
            return (len.min(limit), is_larger as usize);
        }
        len += 8;
        if len >= limit {
            return (limit, 0);
        }
    }
}

#[inline(always)]
fn read_u64(buf: &[u8], at: usize) -> u64 {
    #[cfg(feature = "optimization")]
    {
        debug_assert!(at + 8 <= buf.len());
        // SAFETY: `Found::fill` leaves out the positions with less than the nice length and
        // eight bytes behind them, and `compare` starts no read at the limit or behind it. It
        // also makes sure that the buffer has everything within reach of the positions, and
        // `compare` gets a match only when it is within reach.
        let bytes = unsafe { buf.as_ptr().add(at).cast::<[u8; 8]>().read() };
        u64::from_le_bytes(bytes)
    }
    #[cfg(not(feature = "optimization"))]
    {
        let mut bytes = [0; 8];
        bytes.copy_from_slice(&buf[at..at + 8]);
        u64::from_le_bytes(bytes)
    }
}

/// Searches the tree that begins with `candidate` for the matches at `position`, of `limit`
/// bytes at most, and puts the position into it. The input goes on for `limit` bytes.
fn search(
    params: &Params,
    input: Input<'_>,
    tree: &Tree,
    position: u32,
    mut candidate: u32,
    limit: u32,
    mut found: impl FnMut([u32; 2]),
) {
    debug_assert!(input.has_history_of(position, params));
    let at = (position - input.base) as usize;
    let slot = params.slot(position);
    let mut links = [slot * 2 + 1, slot * 2];
    let mut lens = [0; 2];
    let mut len_best = LEN_MIN - 1;
    let mut depth = params.depth_limit;
    loop {
        let delta = position - candidate;
        if depth == 0 || delta >= params.cyclic_size {
            tree.set(links[0], 0);
            tree.set(links[1], 0);
            return;
        }
        depth -= 1;
        let pair = params.slot_before(slot, delta) * 2;
        let known = lens[0].min(lens[1]) as usize;
        let here = &input.buf[at + known..at + limit as usize];
        let there = &input.buf[at + known - delta as usize..];
        let same = here.iter().zip(there).take_while(|(a, b)| a == b).count();
        let len = (known + same) as u32;
        if len > len_best {
            len_best = len;
            found([len, delta]);
        }
        if len == limit {
            tree.set(links[1], tree.get(pair));
            tree.set(links[0], tree.get(pair + 1));
            return;
        }
        let side = (there[same] < here[same]) as usize;
        tree.set(links[side], candidate);
        links[side] = pair + side as u32;
        candidate = tree.get(links[side]);
        lens[side] = len;
    }
}

/// The search at one position with less than the nice length of bytes behind it, at the end of
/// the input. Returns how far back the matches with the hashes of two and three bytes are.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_at_end(
    params: &Params,
    input: Input<'_>,
    tree: &Tree,
    short: &mut ShortHeads,
    shards: &mut [&mut Vec<u32>],
    position: u32,
    matches: &mut Vec<[u32; 2]>,
) -> [u32; 2] {
    let at = (position - input.base) as usize;
    let mut block = Prepared::default();
    block.fill(params, input, short, position, 1);
    let shard = block.place[0] as usize >> BLOCK_BITS;
    let item = block.items[shard][0];
    let candidate = core::mem::replace(&mut shards[shard][item.slot as usize], position);
    matches.clear();
    let limit = (input.buf.len() - at) as u32;
    search(
        params,
        input,
        tree,
        position,
        candidate,
        limit.min(params.nice_len),
        |found| matches.push(found),
    );
    block.short[0]
}

/// Memory of a block, its matches and its share of the tree, in KiB.
pub(super) fn block_mem_usage() -> u32 {
    // About four matches for each position, as text has them.
    (BLOCK * (8 + 2 + 8 + 4 + 4 * 8 + 8) / 1024) as u32
}
