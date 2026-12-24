use alloc::vec::Vec;

use crate::{Read, error_invalid_data, error_other, error_out_of_memory};

/// Everything a speculative decode pass may change about the dictionary, kept
/// so that the pass can be undone.
///
/// `start` is not in here: only draining output moves it, and no decode pass
/// drains.
#[must_use]
pub(crate) struct LzSpeculation {
    pos: usize,
    full: usize,
    limit: usize,
    pending_len: usize,
    pending_dist: usize,
    /// The stretch of dictionary the pass may write over, saved because it is
    /// still live history. Empty until the dictionary has wrapped: nothing
    /// reads the bytes from `pos` on until then.
    saved: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct LzDecoder {
    buf: Vec<u8>,
    buf_size: usize,
    start: usize,
    pos: usize,
    full: usize,
    limit: usize,
    pending_len: usize,
    pending_dist: usize,
    allocated: bool,
    /// While a speculative pass runs, the position it may not write past.
    spec_end: Option<usize>,
}

impl LzDecoder {
    pub(crate) fn new(dict_size: usize, preset_dict: Option<&[u8]>) -> Self {
        let mut pos = 0;
        let mut full = 0;
        let mut start = 0;
        let mut buf = Vec::new();
        if let Some(preset) = preset_dict {
            pos = preset.len().min(dict_size);
            full = pos;
            start = pos;
            let ps = preset.len() - pos;
            buf = preset[ps..].to_vec();
        }
        Self {
            buf,
            buf_size: dict_size,
            pos,
            full,
            start,
            allocated: false,
            ..Default::default()
        }
    }

    /// Grows the preset buffer to the dictionary size on first use.
    /// Returns an out of memory error if reservation fails.
    ///
    /// The window is not allocated up front: it grows with the decoded data (see
    /// [`Self::grow_to`]), so memory follows the output rather than the dictionary size
    /// declared in the stream header. Bytes never written read as zero either way.
    pub(crate) fn ensure_capacity(&mut self) -> crate::Result<()> {
        if self.allocated {
            return Ok(());
        }
        if self.buf_size > isize::MAX as usize {
            return Err(error_out_of_memory("dictionary allocation too large"));
        }
        self.allocated = true;
        Ok(())
    }

    /// Makes `buf[..len]` addressable, growing the window geometrically (zero-filled),
    /// never past `buf_size`.
    #[inline]
    fn grow_to(&mut self, len: usize) -> crate::Result<()> {
        if len <= self.buf.len() {
            return Ok(());
        }
        self.grow_slow(len)
    }

    #[cold]
    fn grow_slow(&mut self, len: usize) -> crate::Result<()> {
        const MIN_GROWTH: usize = 64 * 1024;
        let target = len
            .max(self.buf.len().saturating_mul(2))
            .max(MIN_GROWTH)
            .min(self.buf_size);
        debug_assert!(target >= len);
        self.buf
            .try_reserve_exact(target - self.buf.len())
            .map_err(|_| error_out_of_memory("dictionary allocation too large"))?;
        self.buf.resize(target, 0);
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.start = 0;
        self.pos = 0;
        self.full = 0;
        self.limit = 0;
        // `get_byte` at position 0 reads the last byte of the window. Bytes past
        // `buf.len()` were never written and already read as zero.
        if let Some(last) = self.buf.get_mut(self.buf_size - 1) {
            *last = 0;
        }
    }

    pub(crate) fn set_limit(&mut self, out_max: usize) -> crate::Result<()> {
        self.limit = (out_max + self.pos).min(self.buf_size);
        self.grow_to(self.limit)
    }

    pub(crate) fn has_space(&self) -> bool {
        self.pos < self.limit
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.pending_len > 0
    }

    /// How many bytes the window holds: its position before it first wraps,
    /// its whole size after.
    pub(crate) fn full(&self) -> usize {
        self.full
    }

    /// The window with its counters in the open, for a decoder that keeps
    /// them in locals over a run of symbols; [`set_counters`](Self::set_counters)
    /// takes them back.
    pub(crate) fn parts(&mut self) -> WindowParts<'_> {
        WindowParts {
            buf: &mut self.buf,
            buf_size: self.buf_size,
            pos: self.pos,
            full: self.full,
            limit: self.limit,
            pending_len: self.pending_len,
            pending_dist: self.pending_dist,
        }
    }

    pub(crate) fn set_counters(&mut self, counters: WindowCounters) {
        self.pos = counters.pos;
        self.full = counters.full;
        self.pending_len = counters.pending_len;
        self.pending_dist = counters.pending_dist;
    }

    pub(crate) fn get_pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn get_byte(&self, dist: usize) -> u8 {
        let offset = if dist >= self.pos {
            self.buf_size
                .saturating_add(self.pos)
                .saturating_sub(dist)
                .saturating_sub(1)
        } else {
            self.pos.saturating_sub(dist).saturating_sub(1)
        };

        self.buf.get(offset).copied().unwrap_or(0)
    }

    pub(crate) fn put_byte(&mut self, b: u8) {
        self.buf[self.pos] = b;
        self.pos += 1;
        if self.full < self.pos {
            self.full = self.pos;
        }
    }

    pub(crate) fn repeat(&mut self, dist: usize, len: usize) -> crate::Result<()> {
        let mut parts = self.parts();
        let result = parts.repeat(dist, len);
        let counters = parts.counters();
        self.set_counters(counters);
        result
    }

    pub(crate) fn repeat_pending(&mut self) -> crate::Result<()> {
        if self.pending_len > 0 {
            self.repeat(self.pending_dist, self.pending_len)?;
        }
        Ok(())
    }

    pub(crate) fn copy_uncompressed<R: Read>(
        &mut self,
        mut in_data: R,
        len: usize,
    ) -> crate::Result<()> {
        let copy_size = (self.buf_size - self.pos).min(len);
        self.grow_to(self.pos + copy_size)?;
        let buf = &mut self.buf[self.pos..(self.pos + copy_size)];
        in_data.read_exact(buf)?;
        self.pos += copy_size;
        if self.full < self.pos {
            self.full = self.pos;
        }
        Ok(())
    }

    pub(crate) fn copy_uncompressed_from_slice(&mut self, data: &[u8]) -> crate::Result<()> {
        let copy_size = (self.buf_size - self.pos).min(data.len());
        self.grow_to(self.pos + copy_size)?;
        self.buf[self.pos..self.pos + copy_size].copy_from_slice(&data[..copy_size]);
        self.pos += copy_size;
        if self.full < self.pos {
            self.full = self.pos;
        }
        Ok(())
    }

    pub(crate) fn available_space(&self) -> usize {
        self.spec_end.unwrap_or(self.buf_size) - self.pos
    }

    /// Starts a speculative decode pass that may write at most `max_output`
    /// bytes.
    ///
    /// Undoing one means putting the dictionary bytes back, not only the
    /// positions. Once the dictionary has wrapped, the bytes from `pos` on are
    /// the oldest history still in the window, and a match at a large enough
    /// distance reads them back.
    ///
    /// Returns an out of memory error if reservation fails.
    pub(crate) fn begin_speculation(&mut self, max_output: usize) -> crate::Result<LzSpeculation> {
        debug_assert!(
            self.spec_end.is_none(),
            "a speculative pass is already open"
        );
        // What the saving below rests on: the bytes from `pos` on are either
        // history a match can still reach or ground no read has ever covered.
        debug_assert!(
            self.full == self.pos || self.full == self.buf_size,
            "the dictionary is neither still filling nor full"
        );
        let end = self.pos.saturating_add(max_output).min(self.buf_size);

        let mut saved = Vec::new();
        if self.full == self.buf_size {
            saved
                .try_reserve_exact(end - self.pos)
                .map_err(|_| error_out_of_memory("speculation backup too large"))?;
            saved.extend_from_slice(&self.buf[self.pos..end]);
        }

        self.spec_end = Some(end);

        Ok(LzSpeculation {
            pos: self.pos,
            full: self.full,
            limit: self.limit,
            pending_len: self.pending_len,
            pending_dist: self.pending_dist,
            saved,
        })
    }

    /// Takes the saved state so that a pass cannot end without saying whether
    /// what it did is kept.
    pub(crate) fn commit_speculation(&mut self, _spec: LzSpeculation) {
        self.spec_end = None;
    }

    pub(crate) fn rollback_speculation(&mut self, spec: LzSpeculation) {
        self.pos = spec.pos;
        self.full = spec.full;
        self.limit = spec.limit;
        self.pending_len = spec.pending_len;
        self.pending_dist = spec.pending_dist;
        self.buf[spec.pos..spec.pos + spec.saved.len()].copy_from_slice(&spec.saved);
        self.spec_end = None;
    }

    pub(crate) fn has_output(&self) -> bool {
        self.pos > self.start
    }

    pub(crate) fn flush_partial(&mut self, out: &mut [u8]) -> usize {
        let available = self.pos.saturating_sub(self.start);
        let copy_size = available.min(out.len());
        if copy_size > 0 {
            out[..copy_size].copy_from_slice(&self.buf[self.start..self.start + copy_size]);
            self.start += copy_size;
        }
        if self.start == self.pos && self.pos == self.buf_size {
            self.pos = 0;
            self.start = 0;
        }
        copy_size
    }

    pub(crate) fn flush(&mut self, out: &mut [u8], out_off: usize) -> crate::Result<usize> {
        let copy_size = self.pos.saturating_sub(self.start);

        if self.pos == self.buf_size {
            self.pos = 0;
        }

        let src = self
            .buf
            .get(self.start..(self.start + copy_size))
            .ok_or(error_invalid_data("invalid source range"))?;

        let dst = out
            .get_mut(out_off..(out_off + copy_size))
            .ok_or(error_invalid_data("invalid destination range"))?;

        dst.copy_from_slice(src);

        self.start = self.pos;

        Ok(copy_size)
    }
}

/// The counters of a [`WindowParts`], to give back to the window.
#[derive(Clone, Copy)]
pub(crate) struct WindowCounters {
    pos: usize,
    full: usize,
    pending_len: usize,
    pending_dist: usize,
}

/// The window's buffer and counters, apart from the window: the symbol
/// decoder works on these, and a decoder that runs inline assembly keeps
/// them in locals across it, where a field of the window would be written
/// and read back around every kernel.
pub(crate) struct WindowParts<'a> {
    buf: &'a mut [u8],
    buf_size: usize,
    pos: usize,
    full: usize,
    limit: usize,
    pending_len: usize,
    pending_dist: usize,
}

impl WindowParts<'_> {
    #[inline(always)]
    pub(crate) fn counters(&self) -> WindowCounters {
        WindowCounters {
            pos: self.pos,
            full: self.full(),
            pending_len: self.pending_len,
            pending_dist: self.pending_dist,
        }
    }

    #[inline(always)]
    pub(crate) fn has_space(&self) -> bool {
        self.pos < self.limit
    }

    /// The window's buffer, position, limit, fill and length, for a kernel
    /// that decodes straight into it; [`set_pos`](Self::set_pos) takes the
    /// position back.
    ///
    /// The length is that of the buffer, which grows with the output, and not
    /// the dictionary size, so the kernel never touches a byte that is not
    /// there yet. The two are the same once the window has wrapped, which is
    /// the only time a distance may reach past the window's start.
    #[inline(always)]
    pub(crate) fn raw_parts(&mut self) -> (*mut u8, usize, usize, usize, usize) {
        // The kernel's writes are not bounds checked, and this is what keeps
        // them inside the buffer.
        assert!(self.pos <= self.limit && self.limit <= self.buf.len());
        (
            self.buf.as_mut_ptr(),
            self.pos,
            self.limit,
            self.full(),
            self.buf.len(),
        )
    }

    #[inline(always)]
    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[inline(always)]
    pub(crate) fn get_pos(&self) -> usize {
        self.pos
    }

    /// How many bytes the window holds: its position before it first wraps,
    /// its whole size after. The fill is not kept up to date byte by byte:
    /// the position counts.
    #[inline(always)]
    pub(crate) fn full(&self) -> usize {
        self.full.max(self.pos)
    }

    #[inline(always)]
    pub(crate) fn get_byte(&self, dist: usize) -> u8 {
        let offset = if dist >= self.pos {
            self.buf_size
                .saturating_add(self.pos)
                .saturating_sub(dist)
                .saturating_sub(1)
        } else {
            self.pos.saturating_sub(dist).saturating_sub(1)
        };

        self.buf.get(offset).copied().unwrap_or(0)
    }

    /// The byte before the position, for the literal context after a copy,
    /// which leaves the position past at least one byte.
    #[inline(always)]
    pub(crate) fn last_byte(&self) -> u8 {
        self.buf[self.pos - 1]
    }

    #[inline(always)]
    pub(crate) fn put_byte(&mut self, b: u8) {
        self.buf[self.pos] = b;
        self.pos += 1;
    }

    #[inline(always)]
    pub(crate) fn repeat(&mut self, dist: usize, len: usize) -> crate::Result<()> {
        if dist >= self.full() {
            return Err(error_other("dist overflow"));
        }
        // The common case first, in one test: a match shorter than a double
        // word, whose source lies that far behind without wrapping, with
        // that much room in the window and inside the limit. It is copied as
        // one double word read from the source and one from the destination,
        // with the destination's own bytes past the match kept, so that there
        // is no loop and no call for the few bytes most matches are.
        let pos = self.pos;
        if len < 16
            && dist < pos
            && dist >= 15
            && pos + 16 <= self.buf.len()
            && pos + len <= self.limit
        {
            let back = pos - dist - 1;
            let mut src = [0; 16];
            src.copy_from_slice(&self.buf[back..back + 16]);
            let mut dst = [0; 16];
            dst.copy_from_slice(&self.buf[pos..pos + 16]);
            let keep = u128::MAX << (8 * len);
            let word = (u128::from_le_bytes(dst) & keep) | (u128::from_le_bytes(src) & !keep);
            self.buf[pos..pos + 16].copy_from_slice(&word.to_le_bytes());
            self.pos = pos + len;
            // The whole match is copied, so nothing is pending, which matters
            // when this was the pending rest of a match the limit had cut.
            self.pending_len = 0;
            return Ok(());
        }
        let mut left = usize::min(self.limit - self.pos, len);
        self.pending_len = len - left;
        self.pending_dist = dist;

        let back = if self.pos < dist + 1 {
            // The distance wraps around to the end of the cyclic dictionary
            // buffer. We cannot get here if the dictionary isn't full.
            debug_assert_eq!(self.full(), self.buf_size);
            let mut back = self.buf_size + self.pos - dist - 1;

            let copy_size = usize::min(self.buf_size - back, left);
            self.buf.copy_within(back..back + copy_size, self.pos);
            self.pos += copy_size;
            back = 0;
            left -= copy_size;

            if left == 0 {
                return Ok(());
            }

            back
        } else {
            self.pos - dist - 1
        };

        debug_assert!(back < self.pos);
        debug_assert!(left > 0);

        if dist >= left {
            // No overlap possible. We can copy directly.
            if left < 8 && back + 8 <= self.pos && self.pos + 8 <= self.buf.len() {
                // A short copy as one word: the source's word, and the
                // destination's own bytes past the match kept, so that there
                // is no loop and no call for the two to seven bytes most
                // matches are.
                let mut src = [0; 8];
                src.copy_from_slice(&self.buf[back..back + 8]);
                let mut dst = [0; 8];
                dst.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
                let keep = u64::MAX << (8 * left);
                let word = (u64::from_le_bytes(dst) & keep) | (u64::from_le_bytes(src) & !keep);
                self.buf[self.pos..self.pos + 8].copy_from_slice(&word.to_le_bytes());
            } else if left < 16 && back + 16 <= self.pos && self.pos + 16 <= self.buf.len() {
                // The same with a double word for eight to fifteen bytes.
                let mut src = [0; 16];
                src.copy_from_slice(&self.buf[back..back + 16]);
                let mut dst = [0; 16];
                dst.copy_from_slice(&self.buf[self.pos..self.pos + 16]);
                let keep = u128::MAX << (8 * left);
                let word = (u128::from_le_bytes(dst) & keep) | (u128::from_le_bytes(src) & !keep);
                self.buf[self.pos..self.pos + 16].copy_from_slice(&word.to_le_bytes());
            } else {
                let (src_part, dst_part) = self.buf.split_at_mut(self.pos);
                dst_part[..left].copy_from_slice(&src_part[back..back + left]);
            }
            self.pos += left;
        } else {
            loop {
                let copy_size = left.min(self.pos - back);
                self.buf.copy_within(back..back + copy_size, self.pos);
                self.pos += copy_size;
                left -= copy_size;
                if left == 0 {
                    break;
                }
            }
        }

        if self.full < self.pos {
            self.full = self.pos;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_capacity_rejects_impossible_size() {
        let mut lz = LzDecoder::new(usize::MAX, None);
        assert!(lz.ensure_capacity().is_err());
    }
}
