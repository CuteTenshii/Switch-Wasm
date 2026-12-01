use super::*;
use crate::ir::Block;

fn block_of(ops: Vec<Op>) -> Block {
    let words = vec![0u32; ops.len()];
    Block::new(0x1000, ops, words, Vec::new(), None, vec![1])
}

const LAYOUT: Layout = Layout {
    regs: 0,
    nzcv: 2048,
    fpsr: 2092,
    fpcr: 2180,
    fpscr_nzcv: 2184,
    pc: 2084,
    fuel: 2088,
    memory: 2096,
    blocks: 2052,
    block_pages: 0,
    block_watched: 2048,
    read_watch_lo: 2056,
    read_watch_hi: 2064,
    watch_lo: 2072,
    watch_hi: 2080,
    pair_lock: 2176,
    vregs: 4096,
    exclusive: 2112,
    tpidr: 2144,
    tpidr_rw: 2152,
    core: 2160,
    clock_at: 2164,
    origin: 2168,
    hops: 2188,
    last: 2192,
    slots: 2196,
    self_return: 0x0800_0000,
    clock_hz: 1_020_000_000,
};

#[test]
fn an_unwritable_op_refuses_the_whole_block() {
    let good = block_of(vec![Op::MovConst { rd: 0, val: 7 }]);
    assert!(emit_block(&good, LAYOUT, true).is_ok());

    let ops = vec![
        Op::MovConst { rd: 0, val: 7 },
        Op::Interpret { insn: 0xD503201F },
    ];
    let words = vec![0, 0xD503201F];
    let bad = Block::new(0x1000, ops, words, Vec::new(), None, vec![1]);
    assert_eq!(emit_block(&bad, LAYOUT, true), Err(Refused::Op(0xD503201F)));
}

#[test]
fn a_followed_branch_adds_nothing_to_the_block() {
    use crate::ir::{Branch, Exit};

    let ops = vec![Op::Nop, Op::MovConst { rd: 0, val: 7 }];
    let exits = vec![Branch::new(0, Exit::Jump { target: 0x2000 })];
    let followed = Block::new(0x1000, ops.clone(), vec![0, 0], exits, None, vec![1]);
    let straight = Block::new(0x1000, ops, vec![0, 0], Vec::new(), None, vec![1]);
    assert_eq!(
        emit_block(&followed, LAYOUT, true),
        emit_block(&straight, LAYOUT, true)
    );
}

#[test]
fn an_exit_past_the_body_refuses_rather_than_being_dropped() {
    use crate::ir::{Branch, Exit};

    let ops = vec![Op::MovConst { rd: 0, val: 7 }];
    let exits = vec![Branch::new(4, Exit::Cond { cond: 0, target: 8 })];
    let b = Block::new(0x1000, ops, vec![0], exits, None, vec![1]);
    assert_eq!(emit_block(&b, LAYOUT, true), Err(Refused::ControlFlow));
}

fn i32_const(v: u32) -> Vec<u8> {
    let mut out = vec![0x41];
    crate::wasm::sleb(&mut out, i64::from(v as i32));
    out
}

fn contains(bytes: &[u8], want: &[u8]) -> bool {
    bytes.windows(want.len()).any(|w| w == want)
}

#[test]
fn every_conditional_branch_leaves_for_its_target_and_reads_its_operands() {
    use crate::ir::{Branch, Exit};

    let emitted = |exit: Exit| {
        // Ops before and after the branch.
        let ops = vec![Op::MovConst { rd: 0, val: 7 }, Op::Nop, Op::Nop];
        let branch = Branch::new(1, exit);
        let retired = branch.at + u32::from(branch.span);
        let b = Block::new(0x1000, ops, vec![0; 3], vec![branch], None, vec![1]);
        let bytes = emit_block(&b, LAYOUT, true).unwrap_or_else(|e| panic!("{exit:?}: {e:?}"));
        assert!(
            contains(&bytes, &i32_const(0x2000)),
            "{exit:?} has no target"
        );
        assert!(
            contains(&bytes, &i32_const(retired | LEFT)),
            "{exit:?} does not leave having retired {retired}"
        );
        bytes
    };
    let pairs = [
        (
            Exit::Cond {
                cond: 0,
                target: 0x2000,
            },
            Exit::Cond {
                cond: 1,
                target: 0x2000,
            },
        ),
        (
            Exit::Cbz {
                rt: 3,
                sf: true,
                nz: false,
                target: 0x2000,
            },
            Exit::Cbz {
                rt: 3,
                sf: true,
                nz: true,
                target: 0x2000,
            },
        ),
        (
            Exit::Tbz {
                rt: 3,
                bit: 40,
                nz: true,
                target: 0x2000,
            },
            Exit::Tbz {
                rt: 3,
                bit: 40,
                nz: false,
                target: 0x2000,
            },
        ),
        (
            Exit::Tbz {
                rt: 3,
                bit: 40,
                nz: true,
                target: 0x2000,
            },
            Exit::Tbz {
                rt: 3,
                bit: 41,
                nz: true,
                target: 0x2000,
            },
        ),
        (
            Exit::CmpImm {
                rn: 3,
                imm: 0x20,
                carry: 1,
                sf: false,
                cond: 11,
                target: 0x2000,
            },
            Exit::CmpImm {
                rn: 3,
                imm: 0x20,
                carry: 1,
                sf: false,
                cond: 10,
                target: 0x2000,
            },
        ),
        (
            Exit::CmpReg {
                rn: 3,
                rm: 4,
                carry: 1,
                sf: true,
                cond: 11,
                target: 0x2000,
            },
            Exit::CmpReg {
                rn: 3,
                rm: 4,
                carry: 1,
                sf: true,
                cond: 10,
                target: 0x2000,
            },
        ),
    ];
    for (exit, other) in pairs {
        assert_ne!(
            emitted(exit),
            emitted(other),
            "{exit:?} and {other:?} emit alike"
        );
    }
}

/// A fused compare retires two instructions with the branch.
#[test]
fn a_fused_compare_retires_the_pair() {
    use crate::ir::{Branch, Exit};

    let pair = Branch::new(
        0,
        Exit::CmpImm {
            rn: 3,
            imm: 1,
            carry: 1,
            sf: true,
            cond: 0,
            target: 0x2000,
        },
    );
    assert_eq!(pair.span, 2);
    let b = Block::new(
        0x1000,
        vec![Op::Nop, Op::Nop],
        vec![0; 2],
        vec![pair],
        None,
        vec![1],
    );
    let bytes = emit_block(&b, LAYOUT, true).expect("a fused compare is written");
    assert!(
        contains(&bytes, &i32_const(2 | LEFT)),
        "the leave does not report the pair"
    );
}
