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

    /// Construct a vector with capacity for `cap` elements, where `push` starts at
    /// index `start`.
    ///
    /// # Safety
    /// The slots below `start` are uninitialised. They must be written through
    /// `slots_ptr` before anything reads them, which includes `as_slice`, `iter`, `get`
    /// for these indices, and dropping the vector when `T` needs to be dropped.
    pub unsafe fn new_at(cap: usize, start: usize) -> Self {
        assert!(start <= cap, "start exceeds the capacity");
        let mut v = Self::with_capacity(cap);
        *v.reserved.0.get_mut() = start;
        *v.published.get_mut() = start;
        v
    }

    /// Returns a pointer to the first slot.
    pub fn slots_ptr(&self) -> *mut T {
        self.slots.as_ptr() as *mut T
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

    /// Appends `value`, returning its assigned index or `None` if the
    /// pre-allocated capacity is exhausted.
    ///
    /// Supports concurrent writers without mutex-based synchronisation.
    /// Each writer reserves an exclusive slot by atomically incrementing
    /// `reserved`. The reservation phase is wait-free, and reservations
    /// beyond the allocated capacity are rejected without losing valid slots.
    ///
    /// Publication proceeds in reservation order through the `published`
    /// counter. After initialising its value, a writer publishes its slot and
    /// any subsequent contiguous ready slots if it is next in sequence.
    /// Otherwise, it marks its slot as ready and waits for publication by
    /// itself or another writer. The value is visible to readers when `push`
    /// returns.
    ///
    /// The publication phase is not lock-free. A writer suspended between
    /// reservation and readiness marking prevents subsequent slots from being
    /// published until it resumes. The work within this interval is minimal,
    /// consisting primarily of the `MaybeUninit::write` operation.
    ///
    /// Waiting writers initially use `std::hint::spin_loop` to issue a
    /// processor-specific spin-wait hint (e.g. PAUSE on x86). Extended waits
    /// progressively yield execution and sleep between checks, with sleep
    /// intervals capped at 1 ms.
    pub fn push(&self, value: T) -> Option<usize> {
        // Reserve an exclusive slot. The initial capacity check prevents
        // repeated calls against a full vector from advancing `reserved`.
        // The second check handles concurrent reservations that exhaust
        // the remaining capacity.
        let cap = self.slots.len();
        if self.reserved.0.load(Ordering::Relaxed) >= cap {
            return None;
        }
        let idx = self.reserved.0.fetch_add(1, Ordering::Relaxed);
        if idx >= cap {
            return None;
        }

        // Initialise the reserved slot.
        // SAFETY: The preceding capacity check establishes that `idx < cap`.
        // The atomic reservation guarantees exclusive ownership of the slot.
        // Neither readers nor other writers can access its value before
        // readiness marking or publication.
        unsafe {
            (*self.slots[idx].get()).write(value);
        }

        // Publish immediately if all preceding slots have been published.
        // Otherwise, defer publication until the preceding slots are ready.
        if self.published.load(Ordering::Acquire) == idx {
            // The slot has not been marked, so no other writer can publish
            // it. The publication boundary remains at `idx` until this store.
            //
            // The `Release` store synchronises with `Acquire` loads in
            // readers (`count`, `as_slice`, `get`), making all initialised
            // values below `end` visible to readers observing this boundary.
            let end = self.ready_end(idx + 1);
            self.published.store(end, Ordering::Release);
        } else {
            self.wait_until_published(idx);
        }

        Some(idx)
    }

    /// Returns the exclusive upper bound of the contiguous ready range
    /// beginning at `idx`, limited by the allocated capacity.
    #[inline]
    fn ready_end(&self, mut idx: usize) -> usize {
        // The `Acquire` load synchronises with the `Release` store in
        // `mark`, establishing visibility of the initialised value.
        // The capacity bound also ensures that `idx + 1` cannot overflow.
        while idx < self.slots.len()
            && self.marks.0[idx % MARKS].load(Ordering::Acquire) == idx + 1
        {
            idx += 1;
        }
        idx
    }

    /// Marks an initialised slot `idx` as ready for publication.
    ///
    /// `published` is a previously observed publication boundary that must
    /// not exceed `idx`.
    ///
    /// Returns `false` without modifying the readiness entry if the distance
    /// from `published` is greater than or equal to `MARKS`, as the entry may
    /// still be associated with an earlier unpublished slot.
    #[inline]
    fn mark(&self, idx: usize, published: usize) -> bool {
        if idx - published >= MARKS {
            return false;
        }
        self.marks.0[idx % MARKS].store(idx + 1, Ordering::Release);
        true
    }

    /// Publishes the marked slot `next` and all subsequent contiguous ready
    /// slots in a single atomic operation.
    ///
    /// Publication is skipped if another writer has already advanced the
    /// publication boundary beyond `next`.
    #[inline]
    fn publish_marked(&self, next: usize) {
        let end = self.ready_end(next + 1);
        // A failed exchange indicates that another writer has advanced the
        // publication boundary. On success, `Release` ordering establishes
        // visibility of the newly published values. Callers obtain `next`
        // through an `Acquire` load of `published`, preserving visibility
        // of all previously published values.
        let _ = self.published.compare_exchange(
            next,
            end,
            Ordering::Release,
            Ordering::Relaxed,
        );
    }

    /// Waits for the initialised slot `idx` to be published, attempting
    /// publication directly when the slot is next in sequence.
    ///
    /// Uses a bounded spin-wait before transitioning to extended backoff.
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

    /// Performs a single publication check for slot `idx`.
    ///
    /// Returns `true` once the slot has been published. Otherwise, attempts
    /// to mark the slot when it falls within the readiness window and
    /// publish it when it is next in sequence.
    ///
    /// When `help` is enabled, the writer also attempts to publish contiguous
    /// ready slots belonging to other writers.
    #[inline]
    fn check_published(&self, idx: usize, marked: &mut bool, help: bool) -> bool {
        let next = self.published.load(Ordering::Acquire);
        if next > idx {
            return true;
        }
        if !*marked {
            *marked = self.mark(idx, next);
        }
        // When `next == idx`, the distance from the publication boundary
        // is zero, guaranteeing that readiness marking succeeds.
        if next == idx || (help && self.ready_end(next) > next) {
            self.publish_marked(next);
            return self.published.load(Ordering::Acquire) > idx;
        }
        false
    }

    /// Applies progressive backoff after the initial spin-wait phase.
    ///
    /// Yielding execution allows preempted writers an opportunity to resume,
    /// particularly under thread oversubscription. Cooperative publication
    /// allows other writers to advance the publication boundary independently
    /// of the original writer of a marked slot.
    ///
    /// Sleeping writers observe publication on their next check rather than
    /// through explicit wake-up notifications. Publication of marked slots
    /// does not depend on their original writers remaining scheduled.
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
                // Browser main threads do not support blocking sleep.
                spin_loop();
                continue;
            }
            sleep(pause);
            // Maintain short polling intervals until the slot is marked,
            // as publication still depends on its original writer.
            // Apply bounded exponential backoff once cooperative
            // publication becomes possible.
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

    /// The first slots are written after later ones were pushed.
    #[test]
    fn new_at_pushes_from_the_start_index() {
        // SAFETY: the slots below 2 are written before they are read.
        let v = unsafe { AppendOnlyVec::<String>::new_at(4, 2) };
        assert_eq!((v.capacity(), v.count()), (4, 2));
        assert_eq!(v.push("c".to_string()), Some(2));
        assert_eq!(v.get(2).map(String::as_str), Some("c"));
        for (i, value) in ["a", "b"].into_iter().enumerate() {
            // SAFETY: the slot is allocated, and nothing else uses it yet.
            unsafe { v.slots_ptr().add(i).write(value.to_string()) };
        }
        assert_eq!(v.push("d".to_string()), Some(3));
        assert_eq!(v.push("e".to_string()), None);
        assert_eq!(v.as_slice(), &["a", "b", "c", "d"]);
    }

    #[test]
    fn new_at_accepts_every_start_within_the_capacity() {
        // SAFETY: integers don't need to be dropped, and the slots below the start are
        // not read.
        unsafe {
            let v = AppendOnlyVec::<u32>::new_at(3, 3);
            assert_eq!(v.push(1), None);
            let v = AppendOnlyVec::<u32>::new_at(3, 0);
            assert_eq!(v.push(1), Some(0));
            assert_eq!(v.as_slice(), &[1]);
            assert!(catch_unwind(|| AppendOnlyVec::<u32>::new_at(3, 4)).is_err());
        }
    }

    /// Values are freed once, in the slots that were written by pointer and the others.
    #[test]
    fn new_at_drops_every_value() {
        let canary = Arc::new(());
        {
            // SAFETY: the slot below 1 is written before the vector is dropped.
            let v = unsafe { AppendOnlyVec::<Arc<()>>::new_at(3, 1) };
            v.push(canary.clone());
            // SAFETY: the slot is allocated, and nothing else uses it yet.
            unsafe { v.slots_ptr().write(canary.clone()) };
            assert_eq!(Arc::strong_count(&canary), 3);
        }
        assert_eq!(Arc::strong_count(&canary), 1);
    }

    /// Threads push and read later slots while the first ones are written.
    #[test]
    fn first_slots_are_written_while_other_threads_push() {
        let (threads, each) = size(8, 2_000);
        let first = threads * each;
        // SAFETY: the slots below `first` are not read until the threads have finished.
        let v = unsafe { AppendOnlyVec::<String>::new_at(2 * first, first) };
        thread::scope(|scope| {
            for t in 0..threads {
                let v = &v;
                scope.spawn(move || {
                    for i in 0..each {
                        let value = format!("thread {t} value {i}");
                        let idx = v.push(value.clone()).expect("the capacity is sufficient");
                        assert!(idx >= first);
                        assert_eq!(v.get(idx), Some(&value));
                    }
                });
            }
            for i in 0..first {
                // SAFETY: the slot is allocated, and no other thread uses it.
                unsafe { v.slots_ptr().add(i).write(format!("first {i}")) };
            }
        });
        assert_eq!(v.count(), 2 * first);
        assert!(v.as_slice()[..first].iter().enumerate().all(|(i, s)| *s == format!("first {i}")));
        assert!(v.as_slice()[first..].iter().all(|s| s.starts_with("thread ")));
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
