// Copyright 2026-2027 Peter G. Bower
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! # AppendOnlyVec - Contiguous, concurrent, append-only vector
//!
//! Storage consists of a single contiguous allocation with a fixed capacity
//! established at construction. The backing buffer is never reallocated,
//! ensuring stable element addresses throughout the vector's lifetime.
//! This allows `Dictionary` to return `&str` references with lifetimes tied
//! to `&self` over the published region without reader-side synchronisation
//! guards or locks.
//!
//! ## Concurrency model
//!
//! - **Reads:** Wait-free. `as_slice`, `get` and `iter` establish a
//!   snapshot of the published range `[0, published)` through an `Acquire`
//!   load of the publication counter. Readers access the contiguous buffer
//!   directly and never observe reserved but unpublished slots.
//!
//! - **Writes:** Concurrent, comprising a lock-free reservation phase and
//!   an ordered, blocking publication phase. Each writer atomically
//!   increments `reserved`, subject to capacity checks, to obtain an
//!   exclusive slot in which to initialise its value. Slots are published
//!   in reservation order to maintain a contiguous, fully initialised
//!   readable region. `push` returns once its slot has been published.
//!
//! Neither the read nor the write path acquires a mutex. However, `push`
//! is not strictly lock-free: a writer suspended between reservation and
//! readiness marking may prevent subsequent writers from completing
//! publication until that slot becomes ready.
//!
//! ## Batched publication
//!
//! Writers whose slots are not next in publication order mark their slots as ready
//! and wait. The writer of the next slot publishes its own slot and all subsequent
//! contiguous ready slots in a single atomic store, releasing the corresponding
//! waiting writers.
//!
//! Waiting writers can also publish contiguous ready slots. This ensures progress
//! under thread oversubscription, where the writer of the next slot may not be
//! scheduled. During extended waits, writers yield execution before sleeping
//! between subsequent checks.
//!
//! `marks` is a circular array of `MARKS` readiness entries. Entry `i % MARKS`
//! contains `i + 1` when slot `i` is ready for publication.
//!
//! ### Publication invariants
//!
//! 1. **Exclusive slot ownership.** Each reservation increments `reserved`,
//!    ensuring that every writer receives a unique slot index.
//!
//! 2. **Readiness implies initialisation.** A readiness mark is stored only after
//!    the corresponding value has been written. Encoding the slot index as
//!    `i + 1` distinguishes it from previous uses of the same entry and reserves
//!    zero as the initial, unmarked state.
//!
//! 3. **Readiness marks remain valid until publication.** Slots sharing a
//!    readiness entry are separated by at least `MARKS` positions. A writer may
//!    only mark slot `i` while `i - published < MARKS`, ensuring that any
//!    previous slot associated with the entry has already been published.
//!
//! 4. **Publication is contiguous and monotonic.** Only two operations advance
//!    `published`. Both begin at the current publication boundary `p` and
//!    terminate at the first slot that is not ready. Every slot in the published
//!    range has either been initialised by the publishing thread or verified
//!    through its readiness mark.
//!
//!    - The writer of slot `p` uses an atomic store if it has not marked its
//!      slot. Without a readiness mark, no other thread can publish `p`, so
//!      the publication boundary remains unchanged until the store.
//!    - If slot `p` has been marked, multiple writers may attempt publication.
//!      They use `compare_exchange` with `p` as the expected value, ensuring
//!      that only one succeeds.
//!
//!    Consequently, `published` advances monotonically, without gaps or
//!    duplicate publication.
//!
//! ### Memory ordering
//!
//! Initialisation of each value happens before its publication. The publishing
//! thread either initialised the value directly or observed its readiness mark
//! through an `Acquire` load, synchronising with the `Release` store performed
//! after initialisation.
//!
//! The publishing thread also observes the preceding publication boundary
//! through an `Acquire` load of `published`. This establishes a transitive
//! happens-before relationship with the initialisation of all previously
//! published values.
//!
//! The updated publication boundary is stored with `Release` ordering.
//! Readers observing this boundary, or a subsequent boundary, through an
//! `Acquire` load are therefore guaranteed to observe all initialised values
//! within the published range.
//!
//! These guarantees are independent of the width of `usize`. Slot indices
//! remain below the capacity, which is bounded by `isize::MAX`. Although
//! `reserved` may exceed capacity by the number of concurrent writers, the
//! counters cannot overflow on 32-bit targets.
//!
//! ### Interrupted writers
//!
//! No potentially panicking operations occur between slot reservation and
//! marking or publication.
//!
//! If a thread is externally terminated during this interval, subsequent
//! calls to `push` wait for the missing slot, yielding and sleeping rather
//! than continuously spinning.
//!
//! Once a readiness mark has been stored, publication is no longer dependent
//! on the original writer. Other writers can publish the slot, allowing
//! concurrent append operations to continue.
//!
//! ## Capacity
//!
//! Capacity is fixed at construction. `push` returns `None` once the
//! pre-allocated capacity is exhausted.
//!
//! Each writer checks `reserved` against the capacity before atomically
//! incrementing it to obtain a slot index. If concurrent writers exhaust
//! the remaining capacity between these operations, any reservation outside
//! the allocated range is rejected. The configured capacity is therefore
//! strictly enforced, even under heavy multi-writer contention.
//!
//! `reserved` may exceed capacity by at most one increment per writer that
//! passed the initial capacity check before exhaustion. Subsequent calls
//! detect exhaustion during the initial check, preventing further increments.
//! No allocated slots are lost, as out-of-range indices do not correspond
//! to valid storage locations.

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::mem::{MaybeUninit, offset_of};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::{sleep, yield_now};
use std::time::Duration;

use crate::Vec64;

/// Number of slots after the published ones that can be marked as ready.
/// Writers further ahead wait until they are within this distance.
const MARKS: usize = 64;

/// Number of checks before a waiting writer starts to yield its core.
const SPINS: usize = 100;

/// Number of checks, with a yield after each, before a waiting writer sleeps.
const YIELDS: usize = 100;

/// First sleep of a waiting writer. Each one is twice as long as the last, up to
/// `LONGEST_SLEEP`.
const SHORTEST_SLEEP: Duration = Duration::from_micros(50);
const LONGEST_SLEEP: Duration = Duration::from_millis(1);

/// Value on a cache line of its own. Writers that change it do not slow down
/// access to the fields around it.
#[repr(C, align(64))]
struct CacheLine<T>(T);

/// Lock-free append-only vector with a fixed contiguous buffer. See
/// module documentation for the concurrency model.
#[repr(C)]
pub struct AppendOnlyVec<T> {
    /// Pre-allocated slot buffer. Length is fixed at construction;
    /// never resized. Slots at indices `[0, published)` are fully
    /// initialised; later indices are `MaybeUninit`.
    slots: Vec64<UnsafeCell<MaybeUninit<T>>>,
    /// Published prefix length. Writers commit by advancing it over
    /// every ready slot with `Release`; readers see only the published
    /// prefix via `Acquire` loads. The published prefix is contiguous -
    /// readers can return `&[T]` covering it.
    published: AtomicUsize,
    /// Slot claims. Writers add one each. This passes the capacity by at
    /// most the number of writers that see room for the last slots at the
    /// same time. Indices from the capacity upwards refer to no slot.
    reserved: CacheLine<AtomicUsize>,
    /// Slots that are written but not published yet. Entry `i % MARKS`
    /// is `i + 1` when slot `i` is ready.
    marks: CacheLine<[AtomicUsize; MARKS]>,
}

// Compile-time checks for the C-ABI compatible layout.
const _: () = {
    let word = size_of::<usize>();
    assert!(size_of::<AppendOnlyVec<u64>>() == 128 + MARKS * word);
    assert!(align_of::<AppendOnlyVec<u64>>() == 64);
    assert!(offset_of!(AppendOnlyVec<u64>, slots) == 0);
    assert!(offset_of!(AppendOnlyVec<u64>, published) == 3 * word);
    assert!(offset_of!(AppendOnlyVec<u64>, reserved) == 64);
    assert!(offset_of!(AppendOnlyVec<u64>, marks) == 128);
};

impl<T> Default for AppendOnlyVec<T> {
    /// Empty vector with zero capacity. Use [`with_capacity`] to size it.
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

impl<T> AppendOnlyVec<T> {
    /// Construct an empty vector with capacity for `cap` elements.
    /// The buffer is never reallocated after initialisation; `push`
    /// fails (returns `None`) once `cap` slots are filled.
    ///
    /// The backing pages remain uncommitted until first write. The
    /// allocator reserves `cap * size_of::<T>()` bytes of virtual
    /// address space, but physical pages are only touched when a
    /// writer initialises a slot via `MaybeUninit::write`. For wide
    /// dictionaries this avoids tens of megabytes of resident memory
    /// per instance.
    pub fn with_capacity(cap: usize) -> Self {
        // Only zero-sized values could have a larger capacity. The limit leaves
        // room for `reserved` to pass the capacity without wrapping.
        assert!(cap <= isize::MAX as usize, "capacity overflow");
        let mut v: Vec64<UnsafeCell<MaybeUninit<T>>> = Vec64::with_capacity(cap);
        // SAFETY: `UnsafeCell<MaybeUninit<T>>` is layout-equivalent to
        // `T` (both `UnsafeCell` and `MaybeUninit` are repr-transparent)
        // and accepts any bit pattern as a valid value: `MaybeUninit`
        // by definition imposes no validity invariant on its bytes,
        // and `UnsafeCell` adds none.
        //
        // The Vec64's allocation is sized to `cap` by `with_capacity`.
        // `set_len(cap)` updates the length tag and never reads or writes the contents.
        // On Drop the Vec64 iterates these elements, but `UnsafeCell<MaybeUninit<_>>`
        // has no Drop impl that touches the inner, so uninitialised
        // slots are not read.
        //
        // Pages remain uncommitted until first write.
        unsafe { v.set_len(cap); }
        Self {
            slots: v,
            published: AtomicUsize::new(0),
            reserved: CacheLine(AtomicUsize::new(0)),
            marks: CacheLine([const { AtomicUsize::new(0) }; MARKS]),
        }
    }

    /// Total slot capacity set at construction.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of fully published entries visible to readers.
    #[inline]
    pub fn count(&self) -> usize {
        self.published.load(Ordering::Acquire)
    }

    /// True if the vector is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    /// Append `value`. Returns the assigned index, or `None` if the
    /// pre-allocated capacity is exhausted.
    ///
    /// Concurrent-safe. Multiple writers can call this from different
    /// threads simultaneously - each claims a distinct slot by adding one to
    /// `reserved`. The reservation phase is wait-free. Writers that find the
    /// store full return `None`, and no slot is leaked.
    ///
    /// Slots are committed in claim order via the `published` counter:
    /// after writing the value, a writer commits its slot if it is next,
    /// along with every ready slot after it. Otherwise it marks its slot as
    /// ready, and waits until the slot is committed by itself or another
    /// writer. The value is therefore readable by every thread when `push`
    /// returns.
    ///
    /// This commit phase is *not* lock-free in the formal sense - a
    /// successor depends on its predecessors' values, so a writer preempted
    /// between reserving a slot and marking it will stall every higher-index
    /// writer until it resumes. In practice this is bounded by the cost of
    /// the `MaybeUninit::write` between reservation and commit, which is
    /// short for the value types used here.
    ///
    /// Waiting writers spin briefly via `std::hint::spin_loop`, which hints
    /// hardware backoff (e.g. PAUSE on x86). They then yield their core, and
    /// after that sleep between checks, for up to 1 ms at a time.
    pub fn push(&self, value: T) -> Option<usize> {
        // Step 1: claim a slot. The first check keeps pushes to a full
        // store from advancing `reserved` without limit. The second one is
        // for writers that saw room at the same time as others.
        let cap = self.slots.len();
        if self.reserved.0.load(Ordering::Relaxed) >= cap {
            return None;
        }
        let idx = self.reserved.0.fetch_add(1, Ordering::Relaxed);
        if idx >= cap {
            return None;
        }

        // Step 2: write the value into our exclusively-claimed slot.
        // SAFETY: idx < cap by the check above; no other thread can
        // claim this idx because `reserved` has already moved past it.
        // Readers and other writers do not access the slot until it is
        // marked or published, which happens below.
        unsafe {
            (*self.slots[idx].get()).write(value);
        }

        // Step 3: commit our slot if every predecessor has committed.
        // Otherwise, leave that to whoever commits the predecessors, or
        // to ourselves once we are next.
        if self.published.load(Ordering::Acquire) == idx {
            // Our slot is not marked, so no other thread can commit it, and
            // `published` stays at `idx` until this store.
            //
            // `Release` store synchronises with the `Acquire` load in
            // readers (`count`, `as_slice`, `get`) so the values of all
            // slots below `end` are visible to any reader that observes it.
            let end = self.ready_end(idx + 1);
            self.published.store(end, Ordering::Release);
        } else {
            self.wait_until_published(idx);
        }

        Some(idx)
    }

    /// Returns the first slot from `idx` onwards that is not marked as ready.
    #[inline]
    fn ready_end(&self, mut idx: usize) -> usize {
        // `Acquire` pairs with the `Release` store in `mark`, which follows
        // the write of the value. The bound also keeps `idx + 1` from
        // overflowing.
        while idx < self.slots.len()
            && self.marks.0[idx % MARKS].load(Ordering::Acquire) == idx + 1
        {
            idx += 1;
        }
        idx
    }

    /// Marks slot `idx` as ready. Its value must be written. `published` is a
    /// count that was read earlier, and does not exceed `idx`.
    ///
    /// Returns false, without marking the slot, if it is `MARKS` slots or more
    /// ahead of `published`. Its entry may then still be in use for an earlier
    /// slot.
    #[inline]
    fn mark(&self, idx: usize, published: usize) -> bool {
        if idx - published >= MARKS {
            return false;
        }
        self.marks.0[idx % MARKS].store(idx + 1, Ordering::Release);
        true
    }

    /// Commits slot `next`, which is marked, and every ready slot after it.
    /// Does nothing if another thread has committed it already.
    #[inline]
    fn publish_marked(&self, next: usize) {
        let end = self.ready_end(next + 1);
        // A failure means that `published` has moved past `next`. On success,
        // `Release` has the same purpose as in `push`. The callers have read
        // `next` from `published` with `Acquire`, which covers the values of
        // the slots before it.
        let _ = self.published.compare_exchange(
            next,
            end,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }

    /// Waits until slot `idx`, which is written, is committed. Commits it
    /// if it is next.
    fn wait_until_published(&self, idx: usize) {
        let mut marked = false;
        for _ in 0..SPINS {
            if self.check_published(idx, &mut marked, false) {
                return;
            }
            spin_loop();
        }
        self.wait_longer(idx, marked);
    }

    /// Makes one check for a waiting writer, and returns true once its slot
    /// `idx` is committed.
    ///
    /// Marks the slot when it is close enough to the committed ones, and
    /// commits it when it is next. With `help`, this also commits slots of
    /// other writers that are next and ready.
    #[inline]
    fn check_published(&self, idx: usize, marked: &mut bool, help: bool) -> bool {
        let next = self.published.load(Ordering::Acquire);
        if next > idx {
            return true;
        }
        if !*marked {
            *marked = self.mark(idx, next);
        }
        // Our slot is marked if it is next, as the distance is then zero.
        if next == idx || (help && self.ready_end(next) > next) {
            self.publish_marked(next);
            return self.published.load(Ordering::Acquire) > idx;
        }
        false
    }

    /// Continues to wait after spinning. The writer of the next slot has
    /// probably lost its core. Yielding lets it run, and helping commits the
    /// ready slots without it.
    ///
    /// Sleeping writers are not woken when their slot is committed. Others do
    /// not depend on them, because any writer can commit a marked slot.
    #[cold]
    fn wait_longer(&self, idx: usize, mut marked: bool) {
        for _ in 0..YIELDS {
            if self.check_published(idx, &mut marked, true) {
                return;
            }
            yield_now();
        }
        let mut pause = SHORTEST_SLEEP;
        while !self.check_published(idx, &mut marked, true) {
            if cfg!(target_family = "wasm") {
                // The main thread of a browser cannot sleep.
                spin_loop();
                continue;
            }
            sleep(pause);
            // Slots that are not marked yet can only be committed by their
            // own writer, which keeps checking often until then.
            if marked {
                pause = (pause * 2).min(LONGEST_SLEEP);
            }
        }
    }

    /// Returns the published prefix as a contiguous slice. Lock-free.
    /// The slice covers all slots committed at the moment of the call;
    /// commits happening concurrently with this call may publish new
    /// slots, but those will only appear in subsequent `as_slice`
    /// invocations.
    pub fn as_slice(&self) -> &[T] {
        let len = self.published.load(Ordering::Acquire);
        // SAFETY: slots [0, len) are fully initialised and published
        // - `len` was `Release`-stored in the published counter after all
        // of their values were written. The `Acquire` load above
        // synchronises with that store. See the module documentation.
        // `UnsafeCell<MaybeUninit<T>>` has the same layout as `T`, so
        // casting the base pointer is sound.
        unsafe { std::slice::from_raw_parts(self.slots.as_ptr() as *const T, len) }
    }

    /// Returns `&T` at logical index `idx`, or `None` if the slot has
    /// not yet been published. Lock-free.
    #[inline]
    pub fn get(&self, idx: usize) -> Option<&T> {
        let len = self.published.load(Ordering::Acquire);
        if idx >= len {
            return None;
        }
        // SAFETY: idx < published => slot is fully committed.
        Some(unsafe { (*self.slots[idx].get()).assume_init_ref() })
    }

    /// Returns an iterator over `(index, &T)` pairs covering the
    /// published prefix at the moment of the call.
    #[inline]
    pub fn iter(&self) -> Iter<'_, T> {
        Iter {
            slice: self.as_slice(),
            idx: 0,
        }
    }

    /// Returns the published prefix as a mutable contiguous slice.
    ///
    /// Requires `&mut self`, so the borrow checker forbids any
    /// concurrent `&self` operation (no concurrent `push`, `as_slice`,
    /// `get`, `iter`) for the lifetime of the returned slice. The
    /// `reserved`/`published` atomics are not modified by this method;
    /// only the contents of already-published slots are exposed for
    /// mutation. After the borrow ends, future concurrent `&self`
    /// operations observe the same atomic state as before, with the
    /// updated slot contents.
    ///
    /// Pair with `Arc::get_mut` (or `Arc::make_mut`) when the vec lives
    /// behind an `Arc`: an `&mut AppendOnlyVec` is only reachable when
    /// the Arc has a single strong reference, so no other holder can
    /// be reading or pushing.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // `published.get_mut()` is sound: we have unique access.
        let len = *self.published.get_mut();
        // SAFETY: slots [0, len) are fully initialised. `&mut self`
        // ensures exclusive access; no concurrent reader or writer
        // can observe a partially-mutated state.
        // `UnsafeCell<MaybeUninit<T>>` has the same layout as `T`, so
        // casting the base pointer to `*mut T` is sound.
        unsafe { std::slice::from_raw_parts_mut(self.slots.as_ptr() as *mut T, len) }
    }

    /// Returns a mutable iterator over the published prefix.
    ///
    /// Same `&mut self` exclusivity guarantee as `as_mut_slice`: no
    /// concurrent `&self` operation can run for the lifetime of the
    /// iterator. Use to edit existing entries in place when exclusive
    /// access is held.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }
}

unsafe impl<T: Send> Send for AppendOnlyVec<T> {}
unsafe impl<T: Send + Sync> Sync for AppendOnlyVec<T> {}

impl<T> std::ops::Index<usize> for AppendOnlyVec<T> {
    type Output = T;

    /// Panicking indexed access. Use [`get`](Self::get) for a fallible
    /// version. Panics if `idx` is out of range or not yet published.
    fn index(&self, idx: usize) -> &T {
        self.get(idx).unwrap_or_else(|| {
            panic!(
                "AppendOnlyVec index out of range or slot not yet published: {idx}"
            )
        })
    }
}

impl<T> std::ops::Deref for AppendOnlyVec<T> {
    type Target = [T];

    /// Deref to the published prefix. Lets the vector be used wherever
    /// a `&[T]` is expected; same lock-free semantics as `as_slice`.
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> Drop for AppendOnlyVec<T> {
    fn drop(&mut self) {
        // `published.get_mut()` is sound: we have unique access.
        let len = *self.published.get_mut();
        for i in 0..len {
            // SAFETY: i < published => slot is initialised.
            unsafe {
                (*self.slots[i].get()).assume_init_drop();
            }
        }
        // `Vec64<UnsafeCell<MaybeUninit<T>>>` drops the cells; their
        // contents are `MaybeUninit` (no Drop), so nothing more to do.
    }
}

/// Iterator returned by [`AppendOnlyVec::iter`].
pub struct Iter<'a, T> {
    slice: &'a [T],
    idx: usize,
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = (usize, &'a T);

    fn next(&mut self) -> Option<(usize, &'a T)> {
        if self.idx >= self.slice.len() {
            return None;
        }
        let i = self.idx;
        let v = &self.slice[i];
        self.idx += 1;
        Some((i, v))
    }
}

// -------- tests --------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::panic::catch_unwind;
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[test]
    fn push_under_cap_succeeds() {
        let v = AppendOnlyVec::<u32>::with_capacity(4);
        assert_eq!(v.push(10), Some(0));
        assert_eq!(v.push(20), Some(1));
        assert_eq!(v.count(), 2);
        assert_eq!(v.as_slice(), &[10, 20]);
    }

    #[test]
    fn push_past_cap_returns_none_and_leaves_state_unchanged() {
        let v = AppendOnlyVec::<u32>::with_capacity(2);
        assert_eq!(v.push(1), Some(0));
        assert_eq!(v.push(2), Some(1));
        // Cap reached; subsequent pushes return None without reserving
        // a slot. Count is unchanged.
        assert_eq!(v.push(3), None);
        assert_eq!(v.count(), 2);
        assert_eq!(v.as_slice(), &[1, 2]);
    }

    #[test]
    fn index_get_slice_agree() {
        let v = AppendOnlyVec::<String>::with_capacity(8);
        v.push("a".into());
        v.push("b".into());
        v.push("c".into());
        assert_eq!(&v[0], "a");
        assert_eq!(&v[1], "b");
        assert_eq!(v.get(2).map(String::as_str), Some("c"));
        assert!(v.get(3).is_none());
        let slice: &[String] = v.as_slice();
        assert_eq!(slice, &["a".to_string(), "b".into(), "c".into()]);
    }

    #[test]
    fn deref_to_slice() {
        let v = AppendOnlyVec::<u32>::with_capacity(4);
        v.push(7);
        v.push(8);
        let s: &[u32] = &*v;
        assert_eq!(s, &[7, 8]);
    }

    #[test]
    fn iter_yields_index_and_ref() {
        let v = AppendOnlyVec::<u32>::with_capacity(4);
        v.push(100);
        v.push(200);
        let pairs: Vec<(usize, u32)> = v.iter().map(|(i, x)| (i, *x)).collect();
        assert_eq!(pairs, vec![(0, 100), (1, 200)]);
    }

    #[test]
    fn iter_mut_edits_published_prefix() {
        let mut v = AppendOnlyVec::<String>::with_capacity(4);
        v.push("alpha".to_string());
        v.push("beta".to_string());
        v.push("gamma".to_string());

        for s in v.iter_mut() {
            s.make_ascii_uppercase();
        }

        assert_eq!(v.count(), 3);
        let snap: Vec<String> = v.iter().map(|(_, s)| s.clone()).collect();
        assert_eq!(snap, vec!["ALPHA", "BETA", "GAMMA"]);
    }

    #[test]
    fn as_mut_slice_covers_published_only() {
        let mut v = AppendOnlyVec::<u32>::with_capacity(8);
        v.push(1);
        v.push(2);
        v.push(3);
        let slice = v.as_mut_slice();
        assert_eq!(slice.len(), 3);
        for x in slice.iter_mut() {
            *x *= 10;
        }
        assert_eq!(v.as_slice(), &[10, 20, 30]);
    }

    #[test]
    fn iter_mut_empty_is_empty() {
        let mut v = AppendOnlyVec::<u32>::with_capacity(4);
        assert_eq!(v.iter_mut().count(), 0);
    }

    #[test]
    fn drop_releases_initialised_prefix() {
        // Arc<()> as a drop tracer: each clone bumps strong_count, drop
        // releases it. Push three clones, drop the vec, assert the count
        // returns to the original 1.
        let canary = Arc::new(());
        {
            let v = AppendOnlyVec::<Arc<()>>::with_capacity(8);
            v.push(canary.clone());
            v.push(canary.clone());
            v.push(canary.clone());
            assert_eq!(Arc::strong_count(&canary), 4);
        }
        assert_eq!(Arc::strong_count(&canary), 1);
    }

    /// Stress test: 16 threads each pushing 32 values against a cap of
    /// 256. Exactly 256 pushes succeed, 256 hit the cap. Count is
    /// exact; the published slice contains all 256 distinct accepted
    /// values with no leaks or torn writes.
    #[test]
    fn concurrent_push_honours_cap() {
        let v: Arc<AppendOnlyVec<u32>> = Arc::new(AppendOnlyVec::with_capacity(256));
        let mut handles = Vec::new();
        for t in 0..16u32 {
            let v = Arc::clone(&v);
            handles.push(thread::spawn(move || {
                let mut accepted = 0usize;
                for i in 0..32 {
                    if v.push(t * 32 + i).is_some() {
                        accepted += 1;
                    }
                }
                accepted
            }));
        }
        let total_accepted: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_accepted, 256);
        assert_eq!(v.count(), 256);
        let slice = v.as_slice();
        assert_eq!(slice.len(), 256);
        // All 512 distinct candidate values were either accepted or
        // rejected at the cap; no value is duplicated or lost.
        let mut seen = std::collections::HashSet::new();
        for &x in slice {
            assert!(seen.insert(x), "duplicate value in slice: {x}");
        }
    }

    /// Concurrent push interleaved with concurrent reads. Readers
    /// observe a strictly-growing prefix; every readable slot is
    /// fully published (no torn writes).
    #[test]
    fn concurrent_push_and_read() {
        let v: Arc<AppendOnlyVec<u64>> = Arc::new(AppendOnlyVec::with_capacity(10_000));
        let writers: Vec<_> = (0..8u64)
            .map(|t| {
                let v = Arc::clone(&v);
                thread::spawn(move || {
                    for i in 0..1_000 {
                        let _ = v.push(t * 1_000 + i);
                    }
                })
            })
            .collect();
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let v = Arc::clone(&v);
                thread::spawn(move || {
                    let mut last_len = 0;
                    for _ in 0..1_000 {
                        let s = v.as_slice();
                        assert!(s.len() >= last_len, "published prefix shrank");
                        last_len = s.len();
                        // Touch every element so a torn write would show
                        // up as a SEGV or assertion in MIRI.
                        let _sum: u64 = s.iter().sum();
                    }
                })
            })
            .collect();
        for w in writers {
            w.join().unwrap();
        }
        for r in readers {
            r.join().unwrap();
        }
        assert_eq!(v.count(), 8_000);
    }

    /// Threads and pushes for each, where Miri runs a smaller test.
    fn size(threads: usize, each: usize) -> (usize, usize) {
        if cfg!(miri) { (threads.min(4), each.min(6)) } else { (threads, each) }
    }

    /// Pushes from many threads, up to more than there are marks. Each value is
    /// readable when its `push` returns, while a reader checks that the readable
    /// part is complete, only grows, and does not move.
    #[test]
    fn pushed_values_are_readable_at_once() {
        for (threads, each) in [size(2, 5_000), size(8, 2_000), size(3 * MARKS, 50)] {
            let v = AppendOnlyVec::<String>::with_capacity(threads * each);
            let start = Barrier::new(threads);
            thread::scope(|scope| {
                for t in 0..threads {
                    let (v, start) = (&v, &start);
                    scope.spawn(move || {
                        start.wait();
                        let mut last = None;
                        for i in 0..each {
                            let value = format!("thread {t} value {i}");
                            let idx = v.push(value.clone()).expect("the capacity is sufficient");
                            assert_eq!(v.get(idx), Some(&value));
                            assert_eq!(v.as_slice()[idx], value);
                            assert!(last < Some(idx), "a thread's values are in order");
                            last = Some(idx);
                        }
                    });
                }
                scope.spawn(|| {
                    let first = v.as_slice().as_ptr();
                    let mut checked = 0;
                    while checked < threads * each {
                        let slice = v.as_slice();
                        assert!(slice.len() >= checked, "published prefix shrank");
                        assert_eq!(slice.as_ptr(), first);
                        assert!(slice[checked..].iter().all(|s| s.starts_with("thread ")));
                        checked = slice.len();
                        thread::yield_now();
                    }
                });
            });
            assert_eq!(v.count(), threads * each);
            let distinct: HashSet<&String> = v.as_slice().iter().collect();
            assert_eq!(distinct.len(), threads * each);
        }
    }

    /// Threads compete for the last slots many times. The capacity is filled
    /// exactly, and every other push returns `None`.
    #[test]
    fn full_store_rejects_every_other_push() {
        let rounds = if cfg!(miri) { 2 } else { 200 };
        let (threads, each) = size(16, 8);
        for round in 0..rounds {
            let cap = round % (threads * each + 1);
            let v = AppendOnlyVec::<Box<usize>>::with_capacity(cap);
            let start = Barrier::new(threads);
            let accepted: usize = thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let (v, start) = (&v, &start);
                        scope.spawn(move || {
                            start.wait();
                            (0..each).filter(|i| v.push(Box::new(t * each + i)).is_some()).count()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            assert_eq!((accepted, v.count()), (cap, cap));
            assert!(v.push(Box::new(0)).is_none());
            let distinct: HashSet<usize> = v.iter().map(|(_, x)| **x).collect();
            assert_eq!(distinct.len(), cap);
        }
    }

    /// Claims the next slot and writes its value, as `push` does before it
    /// commits. The writer is then paused, or never runs again.
    fn claim_and_write(v: &AppendOnlyVec<String>, value: &str) -> usize {
        let idx = v.reserved.0.fetch_add(1, Ordering::Relaxed);
        // SAFETY: no other thread claims this index, and the slot is not
        // readable yet.
        unsafe { (*v.slots[idx].get()).write(value.to_string()) };
        idx
    }

    /// A writer that stops after marking its slot does not hold up others.
    #[test]
    fn marked_slots_are_committed_by_other_writers() {
        let v = AppendOnlyVec::<String>::with_capacity(8);
        for value in ["a", "b"] {
            let idx = claim_and_write(&v, value);
            assert!(v.mark(idx, 0));
        }
        assert_eq!(v.count(), 0);
        thread::scope(|scope| {
            scope.spawn(|| assert_eq!(v.push("c".to_string()), Some(2)));
        });
        assert_eq!(v.as_slice(), &["a", "b", "c"]);
        assert_eq!(v.push("d".to_string()), Some(3));
    }

    /// Later writers wait for a slot that is claimed but not ready, and nothing
    /// after it is readable. They all finish once it is.
    #[test]
    fn later_writers_wait_for_an_unready_slot() {
        let v = AppendOnlyVec::<String>::with_capacity(2 * MARKS);
        // More writers than there are marks, where the test runs without Miri.
        let writers = if cfg!(miri) { 3 } else { MARKS + 10 };
        let paused = claim_and_write(&v, "first");
        thread::scope(|scope| {
            let handles: Vec<_> =
                (0..writers).map(|i| scope.spawn({ let v = &v; move || v.push(i.to_string()) })).collect();
            while v.reserved.0.load(Ordering::Relaxed) <= writers {
                thread::yield_now();
            }
            sleep(Duration::from_millis(20));
            assert!(handles.iter().all(|h| !h.is_finished()));
            assert!(v.is_empty());

            v.wait_until_published(paused);
            assert_eq!(v[0], "first");
            for handle in handles {
                assert!(handle.join().unwrap().is_some());
            }
        });
        assert_eq!(v.count(), writers + 1);
    }

    /// Slots that share an entry are never marked at the same time.
    #[test]
    fn slots_are_marked_within_reach_of_the_published_ones() {
        let v = AppendOnlyVec::<u8>::with_capacity(3 * MARKS);
        assert!(!v.mark(MARKS, 0));
        assert_eq!(v.ready_end(MARKS), MARKS);
        assert!(v.mark(MARKS - 1, 0));
        assert!(v.mark(MARKS, 1));
        assert!(!v.mark(MARKS + 5, 5));
        assert_eq!(v.ready_end(MARKS - 1), MARKS + 1);
        // The entry of slot `MARKS` does not count for slot 0, nor for the slot
        // that uses it next.
        assert_eq!(v.ready_end(0), 0);
        assert_eq!(v.ready_end(2 * MARKS), 2 * MARKS);
    }

    /// Threads keep pushing to a store that is full. Its count of claims stays
    /// close to the capacity, however often they try.
    #[test]
    fn pushes_to_a_full_store_do_not_add_up() {
        let (threads, each) = size(32, 20_000);
        for cap in [0, 1, 100] {
            let v = AppendOnlyVec::<String>::with_capacity(cap);
            let start = Barrier::new(threads);
            thread::scope(|scope| {
                for t in 0..threads {
                    let (v, start) = (&v, &start);
                    scope.spawn(move || {
                        start.wait();
                        for i in 0..each {
                            if let Some(idx) = v.push(format!("thread {t} value {i}")) {
                                assert!(idx < cap);
                            }
                            assert_eq!(v.capacity(), cap);
                            assert!(v.count() <= cap);
                        }
                    });
                }
            });
            assert_eq!(v.capacity(), cap);
            assert_eq!(v.count(), cap.min(threads * each));
            assert!(v.reserved.0.load(Ordering::Relaxed) <= cap + threads);
            assert!(v.iter().all(|(_, s)| s.starts_with("thread ")));
        }
    }

    /// The largest capacity leaves room for claims that find the store full.
    #[test]
    fn zero_sized_values_can_use_the_largest_capacity() {
        let max = isize::MAX as usize;
        assert!(catch_unwind(|| AppendOnlyVec::<()>::with_capacity(max + 1)).is_err());
        let v = AppendOnlyVec::<()>::with_capacity(max);
        v.reserved.0.store(max - 2, Ordering::Relaxed);
        v.published.store(max - 2, Ordering::Relaxed);
        assert_eq!(v.push(()), Some(max - 2));
        assert_eq!(v.push(()), Some(max - 1));
        assert_eq!(v.push(()), None);
        assert_eq!(v.push(()), None);
        assert_eq!(v.count(), max);
        // Dropping would visit every element.
        std::mem::forget(v);
    }


    /// Adds with several times more threads than cores.
    #[test]
    fn more_threads_than_cores_finish() {
        let cores = thread::available_parallelism().map_or(4, |n| n.get());
        let (threads, each) = size(cores * 4, 500);
        let v = AppendOnlyVec::<usize>::with_capacity(threads * each);
        thread::scope(|scope| {
            for t in 0..threads {
                let v = &v;
                scope.spawn(move || (0..each).for_each(|i| assert!(v.push(t * each + i).is_some())));
            }
        });
        let mut values = v.as_slice().to_vec();
        values.sort_unstable();
        assert!(values.iter().enumerate().all(|(i, &x)| i == x));
    }
}
