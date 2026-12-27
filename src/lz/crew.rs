//! Threads that search for matches ahead of the encoders they belong to.
//!
//! A [`Crew`] has the state of the match finders of one writer, which can have several encoders
//! at work at once. The search is cut into tasks (see [`bt4_batch`](super::bt4_batch)), and any
//! thread can do any of them. An encoder that needs a block which is not there does the missing
//! tasks itself. While fewer encoders are at work than the crew may use threads, other threads
//! do tasks ahead of them. So a crew for one thread starts no other, and encoders never depend
//! on one: it only makes them wait less.
//!
//! What is found for a position does not depend on which thread finds it or when.

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
};

use super::{
    LzEncoderData, MatchFind, Matches, Window,
    bt4_batch::{
        BLOCK, Found, Input, NO_MATCH, Params, Prepared, Scratch, ShortHeads, Tree,
        block_mem_usage, normalize, search_at_end,
    },
    extend_match,
};
use crate::recover_lock;

/// How many blocks can be on their way or wait for the encoder.
const BLOCKS_AHEAD: usize = 8;

/// A helper is only woken for tasks this near to the encoder, so that it finds a few to do.
const BLOCKS_AHEAD_LOW: usize = BLOCKS_AHEAD / 2;

/// The most helpers of one encoder. They are ahead of any encoder, and more would only take turns
/// waiting.
const HELPERS_MAX: usize = 3;

/// How many matches can wait for the encoder before no new block is begun.
const MATCHES_AHEAD: usize = 1 << 21;

/// Other threads help an encoder while it has at least this many positions ahead of it.
const WORTH_HELP: u32 = 4 * BLOCK as u32;

/// The shards when more than one thread can work.
const SHARDS: usize = 4;

/// How much new input an encoder collects before it goes on. The end of the input it has is
/// where other threads run out of work.
const RUN_ALONE: i32 = 1 << 16;
const RUN_WITH_HELP: i32 = 1 << 20;

/// The threads one writer may use, and the match finders they work for.
///
/// Clones are handles to the same crew.
#[derive(Debug, Clone)]
pub(crate) struct Crew {
    shared: Arc<Shared>,
}

/// Ends the helpers of a crew when it is dropped.
#[derive(Debug)]
pub(crate) struct CrewOwner(Crew);

#[derive(Debug)]
struct Shared {
    /// How many threads may be at work, those with an encoder included.
    threads: usize,
    state: Mutex<State>,
    /// Told when there may be a task for a helper, and at the end.
    task_ready: Condvar,
}

#[derive(Debug, Default)]
struct State {
    finders: Vec<FinderState>,
    next_id: u64,
    /// The threads at work.
    busy: usize,
    /// The helpers that wait for `task_ready`.
    idle: usize,
    helpers: Vec<JoinHandle<()>>,
    /// The helpers that are not at work yet.
    starting: usize,
    is_closed: bool,
}

/// The state of one match finder that all threads need.
#[derive(Debug)]
struct FinderState {
    id: u64,
    params: Params,
    tree: Arc<Tree>,
    /// Told when a block is complete, when a task is done and when one has failed.
    task_done: Arc<Condvar>,
    /// Not there while the encoder changes it.
    window: Option<Window>,
    base: u32,
    origin: u32,
    /// The first position that has too few bytes behind it to be searched.
    end: u32,
    /// The first position that no block has yet.
    next: u32,
    short_heads: Option<Box<ShortHeads>>,
    shards: Vec<ShardState>,
    /// The blocks the encoder has not taken yet, in order.
    blocks: VecDeque<BlockState>,
    /// The matches in `blocks`.
    matches_ahead: usize,
    /// Tasks on their way.
    running: usize,
    /// Those of them that helpers do.
    helpers: usize,
    has_failed: bool,
    spare_prepared: Vec<Prepared>,
    spare_found: Vec<Found>,
}

#[derive(Debug)]
struct ShardState {
    /// Not there while a task uses them.
    heads: Option<Vec<u32>>,
    /// Which block of `FinderState::blocks` comes next.
    next: usize,
}

#[derive(Debug)]
struct BlockState {
    prepared: Option<Arc<Prepared>>,
    found: Vec<Found>,
    /// The shards that are still to be searched.
    missing: usize,
}

/// A piece of the work of one finder, with all it needs.
struct Task {
    finder: u64,
    params: Params,
    tree: Arc<Tree>,
    window: Window,
    base: u32,
    origin: u32,
    work: Work,
}

enum Work {
    Prepare {
        heads: Box<ShortHeads>,
        prepared: Prepared,
        start: u32,
        len: usize,
    },
    Search {
        shard: usize,
        heads: Vec<u32>,
        prepared: Arc<Prepared>,
        found: Found,
    },
}

/// What a task gives back.
enum Done {
    Prepare {
        heads: Box<ShortHeads>,
        prepared: Prepared,
    },
    Search {
        shard: usize,
        heads: Vec<u32>,
        found: Found,
    },
}

impl Task {
    fn run(self, scratch: &mut Scratch) -> Done {
        let input = Input {
            buf: &self.window,
            base: self.base,
            origin: self.origin,
        };
        match self.work {
            Work::Prepare {
                mut heads,
                mut prepared,
                start,
                len,
            } => {
                prepared.fill(&self.params, input, &mut heads, start, len);
                Done::Prepare { heads, prepared }
            }
            Work::Search {
                shard,
                mut heads,
                prepared,
                mut found,
            } => {
                found.fill(
                    &self.params,
                    input,
                    &self.tree,
                    &mut heads,
                    &prepared,
                    shard,
                    scratch,
                );
                Done::Search {
                    shard,
                    heads,
                    found,
                }
            }
        }
    }
}

impl FinderState {
    /// The task nearest to the encoder that can be done now, and how many blocks ahead of the
    /// encoder it is. A block of less than the full size is only begun when `is_encoder`, which
    /// needs it at once.
    fn next_task(&self, is_encoder: bool) -> Option<(usize, NextTask)> {
        self.window.as_ref()?;
        let shard = (self.shards.iter().enumerate())
            .filter(|(_, shard)| {
                shard.heads.is_some()
                    && (self.blocks.get(shard.next)).is_some_and(|block| block.prepared.is_some())
            })
            .min_by_key(|(_, shard)| shard.next)
            .map(|(index, shard)| (shard.next, NextTask::Search(index)));
        let ahead = self.blocks.len();
        let left = self.end.saturating_sub(self.next) as usize;
        let can_prepare = self.short_heads.is_some()
            && ahead < BLOCKS_AHEAD
            && (ahead == 0 || self.matches_ahead < MATCHES_AHEAD)
            && (left >= BLOCK || (is_encoder && ahead == 0 && left > 0));
        let prepare = can_prepare.then_some((ahead, NextTask::Prepare));
        match (shard, prepare) {
            // A new block gives the other threads something to do.
            (Some(shard), Some(prepare)) if shard.0 <= prepare.0 => Some(shard),
            (shard, prepare) => prepare.or(shard),
        }
    }

    fn can_be_helped(&self) -> bool {
        let is_worth_it = self.blocks.len() > 1 || self.end.saturating_sub(self.next) >= WORTH_HELP;
        is_worth_it && self.helpers < HELPERS_MAX && !self.has_failed
    }

    fn take(&mut self, task: NextTask) -> Option<Task> {
        let window = self.window.clone()?;
        let work = match task {
            NextTask::Prepare => {
                let heads = self.short_heads.take()?;
                let start = self.next;
                let len = (self.end.saturating_sub(start) as usize).min(BLOCK);
                self.next += len as u32;
                self.blocks.push_back(BlockState {
                    prepared: None,
                    found: (0..self.shards.len())
                        .map(|_| self.spare_found.pop().unwrap_or_default())
                        .collect(),
                    missing: self.shards.len(),
                });
                Work::Prepare {
                    heads,
                    prepared: self.spare_prepared.pop().unwrap_or_default(),
                    start,
                    len,
                }
            }
            NextTask::Search(shard) => {
                let state = self.shards.get_mut(shard)?;
                let block = self.blocks.get_mut(state.next)?;
                let prepared = Arc::clone(block.prepared.as_ref()?);
                Work::Search {
                    shard,
                    heads: state.heads.take()?,
                    prepared,
                    found: core::mem::take(&mut block.found[shard]),
                }
            }
        };
        self.running += 1;
        Some(Task {
            finder: self.id,
            params: self.params,
            tree: Arc::clone(&self.tree),
            window,
            base: self.base,
            origin: self.origin,
            work,
        })
    }

    fn put_back(&mut self, done: Done) {
        self.running -= 1;
        match done {
            Done::Prepare { heads, prepared } => {
                self.short_heads = Some(heads);
                // Only one block at a time is prepared, and it is the last one.
                if let Some(block) = self.blocks.back_mut() {
                    block.prepared = Some(Arc::new(prepared));
                }
            }
            Done::Search {
                shard,
                heads,
                found,
            } => {
                let state = &mut self.shards[shard];
                state.heads = Some(heads);
                self.matches_ahead += found.matches.len();
                if let Some(block) = self.blocks.get_mut(state.next) {
                    block.found[shard] = found;
                    block.missing -= 1;
                }
                state.next += 1;
            }
        }
    }

    /// The first block, if every shard has been searched.
    fn take_block(&mut self) -> Option<Block> {
        if self.blocks.front()?.missing > 0 {
            return None;
        }
        let block = self.blocks.pop_front()?;
        for shard in &mut self.shards {
            shard.next -= 1;
        }
        for found in &block.found {
            self.matches_ahead -= found.matches.len();
        }
        Some(Block {
            // The searches have dropped their handles before they were done.
            prepared: Arc::into_inner(block.prepared?)?,
            found: block.found,
        })
    }

    fn recycle(&mut self, block: Block) {
        if self.spare_prepared.len() < BLOCKS_AHEAD {
            self.spare_prepared.push(block.prepared);
            for mut found in block.found {
                // Rarely a block has very many matches.
                if found.matches.capacity() > 32 * BLOCK {
                    found = Found::default();
                }
                self.spare_found.push(found);
            }
        }
    }

    /// Lowers the positions if `len` of them from `base` on do not fit into their range, with no
    /// task on its way. Returns by how much.
    fn normalize(&mut self, len: usize) -> u32 {
        if self.base.checked_add(len as u32).is_some() {
            return 0;
        }
        // What is left of the positions before the base is out of reach.
        let offset = self.base - self.params.first_position();
        self.params.lower_positions(offset);
        self.tree.normalize(offset);
        if let Some(heads) = &mut self.short_heads {
            heads.normalize(offset);
        }
        for heads in self.shards.iter_mut().filter_map(|s| s.heads.as_mut()) {
            normalize(heads, offset);
        }
        for block in &mut self.blocks {
            if let Some(prepared) = block.prepared.as_mut().and_then(Arc::get_mut) {
                prepared.start -= offset;
            }
        }
        self.base -= offset;
        self.origin = self.origin.saturating_sub(offset);
        self.end -= offset;
        self.next -= offset;
        offset
    }
}

#[derive(Debug, Clone, Copy)]
enum NextTask {
    Prepare,
    Search(usize),
}

/// A block of positions that the encoder goes through.
#[derive(Debug)]
struct Block {
    prepared: Prepared,
    found: Vec<Found>,
}

impl State {
    fn finder(&mut self, id: u64) -> Option<&mut FinderState> {
        self.finders.iter_mut().find(|finder| finder.id == id)
    }

    /// The best task for a helper, the one nearest to its encoder, with the index of the finder
    /// and the number of blocks between.
    fn next_help(&self) -> Option<(usize, usize, NextTask)> {
        (self.finders.iter().enumerate())
            .filter(|(_, finder)| finder.can_be_helped())
            .filter_map(|(index, finder)| {
                let (ahead, task) = finder.next_task(false)?;
                Some((index, ahead, task))
            })
            .min_by_key(|(_, ahead, _)| *ahead)
    }
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        recover_lock(self.state.lock())
    }

    /// Waits for `told`, and lets another thread work meanwhile.
    fn wait<'a>(
        self: &'a Arc<Self>,
        mut state: MutexGuard<'a, State>,
        told: &Condvar,
    ) -> MutexGuard<'a, State> {
        state.busy -= 1;
        self.rouse(&mut state);
        let mut state = recover_lock(told.wait(state));
        state.busy += 1;
        state
    }

    /// Gets one more helper to work if there is something to do and a thread may be used for it.
    /// A helper that finds more to do than its own task calls this again.
    fn rouse(self: &Arc<Self>, state: &mut State) {
        if state.busy >= self.threads || state.is_closed {
            return;
        }
        let next = state.next_help();
        if next.is_none_or(|(_, ahead, _)| ahead > BLOCKS_AHEAD_LOW) {
            return;
        }
        if state.idle > 0 {
            self.task_ready.notify_one();
        } else if state.starting == 0 && state.helpers.len() + 1 < self.threads {
            let shared = Arc::clone(self);
            // Without the thread there is less help.
            if let Ok(helper) = thread::Builder::new().spawn(move || shared.help()) {
                state.starting += 1;
                state.helpers.push(helper);
            }
        }
    }

    /// Does tasks until the crew is closed.
    fn help(self: Arc<Self>) {
        let mut scratch = Scratch::default();
        let mut state = self.state();
        state.starting -= 1;
        while !state.is_closed {
            let task = if state.busy < self.threads {
                let next = state.next_help();
                next.and_then(|(index, _, next)| {
                    let finder = &mut state.finders[index];
                    let task = finder.take(next)?;
                    finder.helpers += 1;
                    Some(task)
                })
            } else {
                None
            };
            let Some(task) = task else {
                state.idle += 1;
                state = recover_lock(self.task_ready.wait(state));
                state.idle -= 1;
                continue;
            };
            state.busy += 1;
            self.rouse(&mut state);
            drop(state);

            let mut at_work = AtWork {
                shared: &self,
                finder: task.finder,
                done: None,
            };
            at_work.done = Some(task.run(&mut scratch));
            drop(at_work);
            state = self.state();
        }
    }
}

/// A helper with a task. Gives back what comes out of it when it is dropped, and if there is
/// nothing, because the thread panics, tells the encoder so.
struct AtWork<'a> {
    shared: &'a Shared,
    finder: u64,
    done: Option<Done>,
}

impl Drop for AtWork<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.state();
        state.busy -= 1;
        // The encoder may be gone.
        let Some(finder) = state.finder(self.finder) else {
            return;
        };
        finder.helpers -= 1;
        match self.done.take() {
            Some(done) => finder.put_back(done),
            None => finder.has_failed = true,
        }
        finder.task_done.notify_one();
    }
}

impl Crew {
    /// Memory in KiB that a match finder has for its blocks, besides that of
    /// [`Bt4`](super::bt4::Bt4).
    pub(crate) fn get_mem_usage(threads: u32) -> u32 {
        let (_, blocks) = Self::shape(threads as usize);
        blocks as u32 * block_mem_usage()
    }

    /// The shards of a match finder, and how many blocks are in use at once.
    fn shape(threads: usize) -> (usize, usize) {
        if threads > 1 {
            (SHARDS, BLOCKS_AHEAD + 1)
        } else {
            (1, 1)
        }
    }
}

impl CrewOwner {
    /// A crew that works on `threads` threads at most, those of the encoders included. More
    /// encoders than that can work, but nothing helps them then.
    pub(crate) fn new(threads: u32) -> Self {
        Self(Crew {
            shared: Arc::new(Shared {
                threads: threads.clamp(1, 256) as usize,
                state: Mutex::default(),
                task_ready: Condvar::new(),
            }),
        })
    }

    pub(crate) fn crew(&self) -> &Crew {
        &self.0
    }
}

impl Drop for CrewOwner {
    fn drop(&mut self) {
        let shared = &self.0.shared;
        let mut state = shared.state();
        state.is_closed = true;
        let helpers = core::mem::take(&mut state.helpers);
        drop(state);
        shared.task_ready.notify_all();
        for helper in helpers {
            // A helper that panicked has told the encoder.
            let _ = helper.join();
        }
    }
}

/// A BT4 match finder whose searches are done by the threads of a crew.
#[derive(Debug)]
pub(crate) struct CrewBt4 {
    crew: Crew,
    /// The crew if it is there for this match finder alone. It is dropped after `crew` has been
    /// left.
    owner: Option<CrewOwner>,
    id: u64,
    params: Params,
    task_done: Arc<Condvar>,
    /// The position of the first byte of the window.
    base: u32,
    current: Option<Block>,
    scratch: Scratch,
    /// The matches of the last position that was searched at the end of the input.
    at_end: Vec<[u32; 2]>,
}

impl CrewBt4 {
    pub(crate) fn new(crew: &Crew, dict_size: u32, nice_len: u32, depth_limit: i32) -> Self {
        let (shards, blocks) = Crew::shape(crew.shared.threads);
        let lead = blocks * BLOCK;
        let params = Params::new(dict_size, nice_len, depth_limit, shards, lead);
        let task_done = Arc::new(Condvar::new());
        let first = params.first_position();
        let mut finder = FinderState {
            id: 0,
            params,
            tree: Arc::new(params.new_tree()),
            task_done: Arc::clone(&task_done),
            window: None,
            base: first,
            origin: first,
            end: first,
            next: first,
            short_heads: Some(Box::new(ShortHeads::new())),
            shards: (0..shards)
                .map(|_| ShardState {
                    heads: Some(params.new_heads()),
                    next: 0,
                })
                .collect(),
            blocks: VecDeque::new(),
            matches_ahead: 0,
            running: 0,
            helpers: 0,
            has_failed: false,
            spare_prepared: Vec::new(),
            spare_found: Vec::new(),
        };
        let mut state = crew.shared.state();
        let id = state.next_id;
        finder.id = id;
        state.next_id += 1;
        state.busy += 1;
        state.finders.push(finder);
        drop(state);
        Self {
            crew: crew.clone(),
            owner: None,
            id,
            params,
            task_done,
            base: first,
            current: None,
            scratch: Scratch::default(),
            at_end: Vec::new(),
        }
    }

    /// A match finder with a crew of its own.
    pub(crate) fn with_owner(
        owner: CrewOwner,
        dict_size: u32,
        nice_len: u32,
        depth_limit: i32,
    ) -> Self {
        let mut finder = Self::new(owner.crew(), dict_size, nice_len, depth_limit);
        finder.owner = Some(owner);
        finder
    }

    /// How much new input the encoder should collect before it goes on.
    pub(crate) fn run(&self) -> i32 {
        if self.crew.shared.threads > 1 {
            RUN_WITH_HELP
        } else {
            RUN_ALONE
        }
    }

    /// Takes the window from the other threads, so that it can be changed.
    pub(crate) fn pause(&mut self) {
        let shared = &self.crew.shared;
        let mut state = shared.state();
        loop {
            let finder = self.own(&mut state);
            finder.window = None;
            if finder.running == 0 {
                return;
            }
            state = shared.wait(state, &self.task_done);
        }
    }

    /// Goes on with a changed window. Its first byte is `moved` bytes further on than before, and
    /// the first `searchable` positions have as many bytes as the nice length.
    pub(crate) fn resume(&mut self, window: &Window, moved: usize, searchable: usize) {
        let mut state = self.crew.shared.state();
        let finder = self.own(&mut state);
        debug_assert_eq!(finder.running, 0);
        finder.base += moved as u32;
        let lowered = finder.normalize(window.len());
        if lowered > 0 {
            if let Some(block) = &mut self.current {
                block.prepared.start = block.prepared.start.saturating_sub(lowered);
            }
            self.params = finder.params;
        }
        self.base = finder.base;
        finder.end = finder.end.max(finder.base + searchable as u32);
        finder.window = Some(window.clone());
        self.crew.shared.rouse(&mut state);
    }

    fn own<'a>(&self, state: &'a mut State) -> &'a mut FinderState {
        let finder = state.finder(self.id);
        let finder = finder.expect("the state is there until the match finder is dropped");
        assert!(!finder.has_failed, "a search for matches has panicked");
        finder
    }

    /// Goes to the next block, and does what of it is not done yet. Returns whether there is
    /// one.
    fn advance(&mut self) -> bool {
        let shared = &self.crew.shared;
        let mut state = shared.state();
        if let Some(block) = self.current.take() {
            self.own(&mut state).recycle(block);
        }
        loop {
            let finder = self.own(&mut state);
            if let Some(block) = finder.take_block() {
                self.current = Some(block);
                shared.rouse(&mut state);
                return true;
            }
            let next = finder.next_task(true);
            if let Some(task) = next.and_then(|(_, next)| finder.take(next)) {
                shared.rouse(&mut state);
                drop(state);
                let done = task.run(&mut self.scratch);
                state = shared.state();
                self.own(&mut state).put_back(done);
            } else if finder.running == 0 {
                return false;
            } else {
                state = shared.wait(state, &self.task_done);
            }
        }
    }

    /// Searches a position that has less bytes behind it than the nice length, at the end of
    /// the input. Returns how far back the matches of two and three bytes are.
    fn search_at_end(&mut self, encoder: &LzEncoderData, position: u32) -> [u32; 2] {
        // Everything before has to be in the trees.
        while self.advance() {}
        let mut state = self.crew.shared.state();
        let finder = self.own(&mut state);
        debug_assert_eq!(finder.next, position);
        finder.next = position + 1;
        finder.end = position + 1;
        let input = Input {
            buf: &encoder.buf[..encoder.write_pos as usize],
            base: finder.base,
            origin: finder.origin,
        };
        let short = finder.short_heads.as_mut().expect("no task is on its way");
        let mut shards: Vec<_> = (finder.shards.iter_mut())
            .filter_map(|shard| shard.heads.as_mut())
            .collect();
        search_at_end(
            &finder.params,
            input,
            &finder.tree,
            short,
            &mut shards,
            position,
            &mut self.at_end,
        )
    }

    /// The offset of a position in the current block.
    #[inline(always)]
    fn offset_in_block(&self, position: u32) -> Option<usize> {
        let block = &self.current.as_ref()?.prepared;
        let offset = position.wrapping_sub(block.start) as usize;
        (offset < block.len).then_some(offset)
    }
}

impl Drop for CrewBt4 {
    fn drop(&mut self) {
        let shared = &self.crew.shared;
        let mut state = shared.state();
        // A task on its way ends and finds nobody to give the result to.
        let index = state.finders.iter().position(|f| f.id == self.id);
        let finder = index.map(|index| state.finders.swap_remove(index));
        state.busy -= 1;
        shared.rouse(&mut state);
        drop(state);
        drop(finder);
    }
}

impl MatchFind for CrewBt4 {
    fn find_matches(&mut self, encoder: &mut LzEncoderData, matches: &mut Matches) {
        matches.count = 0;
        let nice_len = encoder.nice_len as i32;
        let avail = encoder.move_pos(nice_len, 4);
        if avail == 0 {
            return;
        }
        let match_len_limit = avail.min(encoder.match_len_max as i32);
        let nice_len_limit = avail.min(nice_len);
        let position = self.base + encoder.read_pos as u32;
        let (short, found) = if avail < nice_len {
            let short = self.search_at_end(encoder, position);
            (short, self.at_end.as_slice())
        } else {
            let offset = loop {
                if let Some(offset) = self.offset_in_block(position) {
                    break offset;
                }
                let is_there = self.advance();
                assert!(is_there, "the position is not in any block");
            };
            let Some(block) = &self.current else {
                return;
            };
            let prepared = &block.prepared;
            (
                prepared.short[offset],
                prepared.matches(&block.found, offset),
            )
        };

        let buf = &encoder.buf[..];
        let mut count = 0;
        let mut push = |len: i32, delta: u32| {
            matches.len[count] = len as u32;
            matches.dist[count] = delta as i32 - 1;
            count += 1;
        };

        let [delta2, delta3] = short;
        let has_2 = delta2 != NO_MATCH;
        let has_3 = delta3 != NO_MATCH && delta3 != delta2;
        let mut len_best = 0;
        if has_2 || has_3 {
            let (known, delta) = if has_3 { (3, delta3) } else { (2, delta2) };
            if has_2 && has_3 {
                push(2, delta2);
            }
            let read_pos = encoder.read_pos;
            len_best = extend_match(buf, read_pos, known, delta as i32, match_len_limit);
            push(len_best, delta);
        }
        if len_best < nice_len_limit {
            for &[len, delta] in found {
                let mut len = len as i32;
                if len > len_best {
                    if len == nice_len_limit {
                        let read_pos = encoder.read_pos;
                        len = extend_match(buf, read_pos, len, delta as i32, match_len_limit);
                    }
                    push(len, delta);
                }
            }
        }
        matches.count = count as u32;
    }

    fn skip(&mut self, encoder: &mut LzEncoderData, len: usize) {
        let nice_len = encoder.nice_len as i32;
        let mut len = len as i32;
        // The positions in blocks are in the trees already, or will be.
        let in_blocks = (encoder.write_pos - nice_len - encoder.read_pos).clamp(0, len);
        encoder.read_pos += in_blocks;
        len -= in_blocks;
        for _ in 0..len {
            if encoder.move_pos(nice_len, 4) != 0 {
                let position = self.base + encoder.read_pos as u32;
                self.search_at_end(encoder, position);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::lz::LzEncoder;

    const EXTRA_AFTER: u32 = 4096;
    const LEN_MAX: u32 = 273;

    struct Random(u32);

    impl Random {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }

        fn below(&mut self, end: usize) -> usize {
            self.next() as usize % end
        }
    }

    /// Runs of random bytes from a few letters, of copies from anywhere before, and of one byte.
    fn mixed(len: usize, letters: u32, seed: u32) -> Vec<u8> {
        let mut random = Random(seed);
        let mut data = Vec::with_capacity(len + 5000);
        while data.len() < len {
            let bits = 1 + random.below(11);
            let run = 1 + random.below(1 << bits);
            match random.below(8) {
                0..=3 => {
                    for _ in 0..run {
                        data.push((random.next() >> 8) as u8 % letters as u8);
                    }
                }
                4..=6 if !data.is_empty() => {
                    let from = random.below(data.len());
                    for i in from..from + run {
                        data.push(data[i]);
                    }
                }
                _ => {
                    let byte = random.next() as u8;
                    data.extend(std::iter::repeat_n(byte, run));
                }
            }
        }
        data.truncate(len);
        data
    }

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        dict_size: u32,
        nice_len: u32,
        depth_limit: i32,
    }

    impl Shape {
        fn plain(self) -> LzEncoder {
            let (dict, nice, depth) = (self.dict_size, self.nice_len, self.depth_limit);
            LzEncoder::new_bt4(dict, LEN_MAX, EXTRA_AFTER, nice, LEN_MAX, depth)
        }

        fn crew(self, threads: u32) -> LzEncoder {
            let (dict, nice, depth) = (self.dict_size, self.nice_len, self.depth_limit);
            LzEncoder::new_crew_bt4(
                dict,
                LEN_MAX,
                EXTRA_AFTER,
                nice,
                LEN_MAX,
                depth,
                threads,
                None,
            )
        }
    }

    fn finder(encoder: &mut LzEncoder) -> &mut CrewBt4 {
        match &mut encoder.match_finder {
            crate::lz::MatchFinders::CrewBt4(finder) => finder,
            _ => unreachable!(),
        }
    }

    /// Goes through the input as an encoder does: it asks for the matches of some positions and
    /// skips others. The seed decides on that, on the size of the pieces the input comes in and
    /// on where it is flushed. Returns the matches with the number of the position.
    fn walk(encoder: &mut LzEncoder, data: &[u8], seed: u32) -> Vec<(usize, Vec<(u32, i32)>)> {
        let mut pieces = Random(seed);
        let mut steps = Random(seed ^ 0x5555);
        let mut all = Vec::new();
        let mut at = 0;
        let mut on = |encoder: &mut LzEncoder| {
            while encoder.has_enough_data(0) {
                let left = (encoder.read_limit - encoder.read_pos) as usize;
                let skipped = match steps.below(4) {
                    0 => steps.below(300),
                    _ => 0,
                };
                // What a flush leaves behind is not passed over by a skip.
                let skipped = skipped.min(left - 1);
                encoder.skip(skipped);
                at += skipped;
                encoder.find_matches();
                assert!(encoder.verify_matches());
                let count = encoder.matches.count as usize;
                let lens = encoder.matches.len[..count].iter().copied();
                all.push((
                    at,
                    lens.zip(encoder.matches.dist[..count].iter().copied())
                        .collect(),
                ));
                at += 1;
            }
        };
        let mut rest = data;
        while !rest.is_empty() {
            let bits = 1 + pieces.below(18);
            let size = 1 + pieces.below(1 << bits);
            let (mut piece, behind) = rest.split_at(size.min(rest.len()));
            rest = behind;
            while !piece.is_empty() {
                piece = &piece[encoder.fill_window(piece)..];
                on(encoder);
            }
            if pieces.below(8) == 0 {
                encoder.set_flushing();
                on(encoder);
            }
        }
        encoder.set_finishing();
        on(encoder);
        all
    }

    fn check(shape: Shape, data: &[u8], threads: u32, seed: u32) {
        // The two take their input in runs of different lengths, so they need not skip the same
        // positions. What they find at one position is the same.
        let plain = by_position(walk(&mut shape.plain(), data, seed));
        let crew = by_position(walk(&mut shape.crew(threads), data, seed));
        let mut compared = 0;
        for (position, matches) in &crew {
            if let Some(expected) = plain.get(position) {
                compared += 1;
                assert_eq!(
                    matches, expected,
                    "{shape:?}, {threads} threads, seed {seed}, position {position}"
                );
            }
        }
        assert!(compared * 100 >= plain.len(), "too few positions compared");
    }

    fn by_position(
        all: Vec<(usize, Vec<(u32, i32)>)>,
    ) -> std::collections::BTreeMap<usize, Vec<(u32, i32)>> {
        all.into_iter().collect()
    }

    #[test]
    fn matches_are_those_of_the_plain_match_finder() {
        let shapes = [
            (4096, 8, 0),
            (4096, 273, 0),
            (1 << 16, 32, 0),
            (1 << 16, 64, 3),
            (300_000, 32, 1),
            (1 << 20, 128, 0),
        ];
        for (index, (dict_size, nice_len, depth_limit)) in shapes.into_iter().enumerate() {
            let shape = Shape {
                dict_size,
                nice_len,
                depth_limit,
            };
            for (letters, threads) in [(2, 1), (4, 2), (40, 3), (255, 4), (16, 8)] {
                let seed = 1 + index as u32 * 10 + letters;
                check(shape, &mixed(400_000, letters, seed), threads, seed);
            }
        }
    }

    #[test]
    fn short_inputs_have_the_matches_of_the_plain_match_finder() {
        let shape = Shape {
            dict_size: 4096,
            nice_len: 32,
            depth_limit: 0,
        };
        for len in (0..80).chain([4095, 4096, 4097, 16383, 16384, 16385, 16384 + 31]) {
            for threads in [1, 4] {
                check(shape, &mixed(len, 3, 7), threads, 1 + len as u32);
            }
        }
    }

    #[test]
    fn positions_are_lowered_before_they_overflow() {
        let shape = Shape {
            dict_size: 1 << 16,
            nice_len: 32,
            depth_limit: 0,
        };
        let data = mixed(1 << 20, 8, 3);
        for (threads, left) in [(1, 300_000), (4, 300_000), (4, 700_001)] {
            let mut encoder = shape.crew(threads);
            let start = u32::MAX - left;
            let finder = finder(&mut encoder);
            finder.base = start;
            let mut state = finder.crew.shared.state();
            let own = finder.own(&mut state);
            (own.base, own.origin, own.end, own.next) = (start, start, start, start);
            drop(state);
            let crew = by_position(walk(&mut encoder, &data, 5));
            let base = super::tests::finder(&mut encoder).base;
            assert!(base < start, "the positions are not lowered");
            let expected = by_position(walk(&mut shape.crew(threads), &data, 5));
            assert_eq!(crew, expected);
        }
    }

    #[test]
    fn threads_start_for_long_input_only_and_end_with_the_encoder() {
        let shape = Shape {
            dict_size: 1 << 16,
            nice_len: 32,
            depth_limit: 0,
        };
        let long = mixed(2 << 20, 8, 3);
        for (threads, len, has_helpers) in [
            (1, long.len(), false),
            (8, 50_000, false),
            (2, long.len(), true),
            (8, long.len(), true),
        ] {
            let mut encoder = shape.crew(threads);
            walk(&mut encoder, &long[..len], 5);
            let shared = Arc::downgrade(&finder(&mut encoder).crew.shared);
            let helpers = shared.upgrade().unwrap().state().helpers.len();
            assert_eq!(helpers > 0, has_helpers, "{threads} threads, {len} bytes");
            assert!(helpers < threads as usize);
            drop(encoder);
            assert!(shared.upgrade().is_none(), "a helper is still there");
        }
    }

    #[test]
    fn an_encoder_can_be_dropped_at_any_time() {
        let shape = Shape {
            dict_size: 1 << 16,
            nice_len: 32,
            depth_limit: 0,
        };
        let data = mixed(2 << 20, 8, 3);
        for steps in [0, 1, 100, 20_000, 200_000, 900_000] {
            let mut encoder = shape.crew(4);
            let mut rest = &data[..];
            let mut done = 0;
            while done < steps {
                rest = &rest[encoder.fill_window(rest)..];
                while encoder.has_enough_data(0) && done < steps {
                    encoder.find_matches();
                    done += 1;
                }
            }
            let shared = Arc::downgrade(&finder(&mut encoder).crew.shared);
            drop(encoder);
            assert!(shared.upgrade().is_none());
        }
    }

    #[test]
    fn a_panic_of_a_helper_reaches_the_encoder() {
        let shape = Shape {
            dict_size: 1 << 16,
            nice_len: 32,
            depth_limit: 0,
        };
        let data = mixed(2 << 20, 8, 3);
        let mut encoder = shape.crew(4);
        // The searches now find that the window lacks what is within reach.
        {
            let finder = finder(&mut encoder);
            let mut state = finder.crew.shared.state();
            finder.own(&mut state).origin = 0;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            walk(&mut encoder, &data, 5);
        }));
        assert!(result.is_err());
        drop(encoder);
    }

    #[test]
    fn encoders_of_one_crew_share_its_threads() {
        let data = mixed(1 << 20, 8, 3);
        let owner = CrewOwner::new(3);
        let walk_with = |crew: &Crew| {
            let mut encoder = LzEncoder::new_crew_bt4(
                1 << 16,
                LEN_MAX,
                EXTRA_AFTER,
                32,
                LEN_MAX,
                0,
                1,
                Some(crew),
            );
            walk(&mut encoder, &data, 9)
        };
        let expected = walk_with(CrewOwner::new(3).crew());
        thread::scope(|scope| {
            let walks: Vec<_> = (0..5)
                .map(|_| scope.spawn(|| walk_with(owner.crew())))
                .collect();
            for walk in walks {
                assert!(walk.join().unwrap() == expected);
            }
        });
        let state = owner.crew().shared.state();
        assert!(state.finders.is_empty());
        assert_eq!(state.busy, 0);
        assert!(state.helpers.len() < 3);
    }
}
