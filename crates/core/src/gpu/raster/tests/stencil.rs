//! The stencil test and ops, on units and through a draw.

use super::*;
use crate::gpu::engine::threed::StencilFace;
use crate::gpu::renderer::Software;

const STENCIL_ENABLE: u32 = 0x4E0;
const FRONT_OP: u32 = 0x4E1;
const FRONT_REF: u32 = 0x4E5;
const TWO_SIDE_ENABLE: u32 = 0x565;
const BACK_OP: u32 = 0x566;
const BACK_REF: u32 = 0x3D5;
const FRONT_FACE: u32 = 0x647;

const NEVER: u32 = 0x200;
const EQUAL: u32 = 0x202;
const ALWAYS: u32 = 0x207;
const KEEP: u32 = 0x1E00;
const REPLACE: u32 = 0x1E01;
const INCR: u32 = 0x8507;
const INVERT: u32 = 0x150A;

fn face(func: u32, reference: u8, compare_mask: u8, write_mask: u8) -> StencilFace {
    StencilFace {
        func,
        reference,
        compare_mask,
        write_mask,
        fail: KEEP,
        zfail: KEEP,
        zpass: KEEP,
    }
}

#[test]
fn every_op_gives_its_known_value_in_both_numberings() {
    let f = face(ALWAYS, 0x5A, 0xFF, 0xFF);
    // (GL code, D3D code, stored, result)
    let cases = [
        (KEEP, 1, 0x33, 0x33),
        (0, 2, 0x33, 0x00),
        (REPLACE, 3, 0x33, 0x5A),
        (0x1E02, 4, 0xFF, 0xFF),
        (0x1E02, 4, 0x10, 0x11),
        (0x1E03, 5, 0x00, 0x00),
        (0x1E03, 5, 0x10, 0x0F),
        (INVERT, 6, 0x0F, 0xF0),
        (INCR, 7, 0xFF, 0x00),
        (INCR, 7, 0x01, 0x02),
        (0x8508, 8, 0x00, 0xFF),
        (0x8508, 8, 0x02, 0x01),
    ];
    for (gl, d3d, stored, result) in cases {
        assert_eq!(f.apply(gl, stored), result, "GL {gl:#x} on {stored:#x}");
        assert_eq!(f.apply(d3d, stored), result, "D3D {d3d} on {stored:#x}");
    }
}

#[test]
fn an_op_changes_only_the_bits_the_write_mask_allows() {
    let f = face(ALWAYS, 0xFF, 0xFF, 0x0F);
    assert_eq!(f.apply(REPLACE, 0xA0), 0xAF);
    assert_eq!(f.apply(0, 0xAB), 0xA0);
    assert_eq!(f.apply(INVERT, 0xA5), 0xAA);
}

#[test]
fn the_comparison_reads_only_the_masked_bits_of_reference_and_stored_value() {
    let f = face(EQUAL, 0x1F, 0x0F, 0xFF);
    assert!(f.passes(0xAF));
    assert!(f.passes(0x0F));
    assert!(!f.passes(0xAE));
    assert!(!face(NEVER, 0, 0, 0xFF).passes(0));
}

struct Stencil {
    func: u32,
    reference: u32,
    ops: [u32; 3],
}

fn enable(h: &mut Harness, front: Stencil) {
    h.engine.regs.set(STENCIL_ENABLE, 1);
    set_face(h, FRONT_OP, FRONT_REF, FRONT_REF + 1, FRONT_REF + 2, front);
}

fn set_face(
    h: &mut Harness,
    op: u32,
    reference: u32,
    compare_mask: u32,
    write_mask: u32,
    face: Stencil,
) {
    for (i, code) in face.ops.into_iter().enumerate() {
        h.engine.regs.set(op + i as u32, code);
    }
    h.engine.regs.set(op + 3, face.func);
    h.engine.regs.set(reference, face.reference);
    h.engine.regs.set(compare_mask, 0xFF);
    h.engine.regs.set(write_mask, 0xFF);
}

/// A harness whose depth test always passes, with a fullscreen triangle of `color`.
fn harness(depth_func: u32) -> Harness {
    let mut h = Harness::new();
    h.depth_target(depth_func);
    h.triangle([1.0, 0.0, 0.0, 1.0]);
    h
}

fn drawn(h: &mut Harness) -> usize {
    h.target().iter().filter(|&&t| t != 0).count()
}

fn stencils(h: &mut Harness) -> Vec<u32> {
    h.depth().iter().map(|word| word & 0xFF).collect()
}

fn covered_pixels() -> usize {
    let mut h = harness(ALWAYS);
    h.draw_with(&mut Software).unwrap();
    drawn(&mut h)
}

#[test]
fn a_failed_stencil_test_runs_the_fail_op_and_draws_nothing() {
    let covered = covered_pixels();
    assert!(covered > 0);
    let mut h = harness(ALWAYS);
    enable(
        &mut h,
        Stencil {
            func: EQUAL,
            reference: 7,
            ops: [INCR, KEEP, KEEP],
        },
    );
    h.draw_with(&mut Software).unwrap();
    assert_eq!(drawn(&mut h), 0);
    let stencil = stencils(&mut h);
    assert_eq!(stencil.iter().filter(|&&s| s == 1).count(), covered);
    assert_eq!(
        stencil.iter().filter(|&&s| s == 0).count(),
        stencil.len() - covered
    );
}

#[test]
fn a_passing_test_runs_the_zpass_op_and_draws() {
    let covered = covered_pixels();
    let mut h = harness(ALWAYS);
    enable(
        &mut h,
        Stencil {
            func: ALWAYS,
            reference: 0x42,
            ops: [KEEP, KEEP, REPLACE],
        },
    );
    h.draw_with(&mut Software).unwrap();
    assert_eq!(drawn(&mut h), covered);
    assert_eq!(
        stencils(&mut h).iter().filter(|&&s| s == 0x42).count(),
        covered
    );
}

#[test]
fn a_failed_depth_test_runs_the_zfail_op_and_leaves_depth_alone() {
    let covered = covered_pixels();
    let mut h = harness(NEVER);
    enable(
        &mut h,
        Stencil {
            func: ALWAYS,
            reference: 0,
            ops: [KEEP, INVERT, REPLACE],
        },
    );
    h.draw_with(&mut Software).unwrap();
    assert_eq!(drawn(&mut h), 0);
    assert_eq!(
        stencils(&mut h).iter().filter(|&&s| s == 0xFF).count(),
        covered
    );
    assert!(h.depth().iter().all(|word| word >> 8 == 0));
}

#[test]
fn the_stencil_is_tested_with_the_depth_test_off() {
    let covered = covered_pixels();
    let mut h = harness(NEVER);
    h.engine.regs.set(crate::gpu::testing::DEPTH_TEST_ENABLE, 0);
    enable(
        &mut h,
        Stencil {
            func: ALWAYS,
            reference: 9,
            ops: [KEEP, KEEP, REPLACE],
        },
    );
    h.draw_with(&mut Software).unwrap();
    assert_eq!(drawn(&mut h), covered);
    assert_eq!(
        stencils(&mut h).iter().filter(|&&s| s == 9).count(),
        covered
    );
}

#[test]
fn a_second_draw_compares_against_the_stencil_the_first_left() {
    let covered = covered_pixels();
    let mut h = harness(ALWAYS);
    enable(
        &mut h,
        Stencil {
            func: ALWAYS,
            reference: 0xF0,
            ops: [KEEP, KEEP, REPLACE],
        },
    );
    h.draw_with(&mut Software).unwrap();

    set_face(
        &mut h,
        FRONT_OP,
        FRONT_REF,
        FRONT_REF + 1,
        FRONT_REF + 2,
        Stencil {
            func: EQUAL,
            reference: 0xF7,
            ops: [KEEP, KEEP, INVERT],
        },
    );
    h.engine.regs.set(FRONT_REF + 1, 0xF0);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(
        stencils(&mut h).iter().filter(|&&s| s == 0x0F).count(),
        covered
    );
}

#[test]
fn two_sided_stencil_picks_the_face_the_triangle_shows() {
    let reference_after = |front_face: u32, two_sided: bool| {
        let mut h = harness(ALWAYS);
        let face = |reference| Stencil {
            func: ALWAYS,
            reference,
            ops: [KEEP, KEEP, REPLACE],
        };
        enable(&mut h, face(3));
        set_face(
            &mut h,
            BACK_OP,
            BACK_REF,
            BACK_REF + 2,
            BACK_REF + 1,
            face(4),
        );
        h.engine.regs.set(TWO_SIDE_ENABLE, two_sided as u32);
        h.engine.regs.set(FRONT_FACE, front_face);
        h.draw_with(&mut Software).unwrap();
        *stencils(&mut h).iter().max().unwrap()
    };
    // The harness triangle is wound clockwise through its mirroring viewport.
    assert_eq!(reference_after(0x900, true), 3);
    assert_eq!(reference_after(0x901, true), 4);
    assert_eq!(
        reference_after(0x901, false),
        3,
        "one-sided uses the front's"
    );
}
