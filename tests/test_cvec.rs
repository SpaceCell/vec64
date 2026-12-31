//! Tests for the behaviour of `CVec` that differs from `Vec64`.

use std::mem::{align_of, size_of};
use std::sync::Arc;

use vec64::{CVec, Vec64, vec64};

#[test]
fn converts_to_and_from_vec_without_copying() {
    let mut names = Vec::with_capacity(8);
    names.extend(["id", "price"].map(String::from));
    let (ptr, cap) = (names.as_ptr(), names.capacity());

    let list = CVec::from(names);
    assert_eq!((list.as_ptr(), list.len(), list.capacity()), (ptr, 2, cap));

    let names = Vec::from(list);
    assert_eq!((names.as_ptr(), names.len(), names.capacity()), (ptr, 2, cap));
    assert_eq!(names, ["id", "price"]);
}

#[test]
fn clone_returns_a_vec() {
    let list = CVec::from(vec![1, 2, 3]);
    let mut copy: Vec<i32> = list.clone();
    copy.push(4);
    assert_eq!(list, [1, 2, 3]);
    assert_eq!(copy, [1, 2, 3, 4]);
}

#[test]
fn clones_inside_other_types() {
    #[derive(Clone, Debug, Default, PartialEq)]
    struct Batches {
        rows: CVec<usize>,
        selection: Option<CVec<usize>>,
    }

    let batches = Batches { rows: vec![3, 5].into(), selection: Some(vec![1].into()) };
    let copy = batches.clone();
    assert_eq!(copy, batches);
    assert_ne!(copy.rows.as_ptr(), batches.rows.as_ptr());
}

#[test]
fn compares_with_vec_and_vec64() {
    let list = CVec::from(vec![1, 2]);
    assert_eq!(list, vec![1, 2]);
    assert_eq!(vec![1, 2], list);
    assert_ne!(list, vec![2, 1]);
    assert_eq!(list, vec64![1, 2]);
    assert_eq!(vec64![1, 2], list);
}

#[test]
fn functions_accept_a_vec_or_a_cvec() {
    fn total(list: impl Into<CVec<usize>>) -> usize {
        list.into().iter().sum()
    }

    assert_eq!(total(vec![1, 2]), 3);
    assert_eq!(total(CVec::from(vec![1, 2])), 3);
    assert_eq!(total([1, 2]), 3);
}

#[test]
fn edits_match_vec() {
    let mut list: CVec<String> = CVec::new();
    let mut expected: Vec<String> = Vec::new();
    macro_rules! both {
        ($($edit:tt)*) => {
            list.$($edit)*;
            expected.$($edit)*;
            assert_eq!(list, expected);
        };
    }
    both!(extend((0..20).map(|i| i.to_string())));
    both!(push("last".into()));
    both!(insert(3, "inserted".into()));
    both!(remove(0));
    both!(swap_remove(5));
    both!(retain(|text| text.len() < 3));
    both!(sort());
    both!(truncate(12));
    both!(shrink_to_fit());
    both!(resize(15, "new".into()));

    let replacements = ["x", "y"].map(String::from);
    assert!(list.drain(2..5).eq(expected.drain(2..5)));
    assert!(list.splice(1..2, replacements.clone()).eq(expected.splice(1..2, replacements)));
    assert!(
        list.extract_if(.., |text| text == "new").eq(expected.extract_if(.., |text| text == "new"))
    );
    assert_eq!(list.split_off(4), expected.split_off(4));
    assert_eq!(list, expected);
    assert!(list.into_iter().rev().eq(expected.into_iter().rev()));
}

#[test]
fn moves_elements_between_cvec_and_vec64() {
    let mut list = CVec::from(vec![Arc::new(1), Arc::new(2)]);
    let mut aligned: Vec64<Arc<i32>> = Vec64::new();
    aligned.extend(list.drain(1..));
    aligned.extend(list);
    assert_eq!(aligned.iter().map(|x| **x).collect::<Vec<_>>(), [2, 1]);
    assert!(aligned.iter().all(|x| Arc::strong_count(x) == 1));

    let list: CVec<Arc<i32>> = aligned.into_iter().collect();
    assert!(list.iter().all(|x| Arc::strong_count(x) == 1));
}

#[test]
fn has_the_same_layout_as_vec64() {
    assert_eq!(size_of::<CVec<u8>>(), size_of::<Vec64<u8>>());
    assert_eq!(align_of::<CVec<u8>>(), align_of::<Vec64<u8>>());
    assert_eq!(size_of::<Option<CVec<u8>>>(), size_of::<CVec<u8>>());
}
