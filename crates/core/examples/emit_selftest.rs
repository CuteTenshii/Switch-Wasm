//! Emitted wasm against the interpreter on adversarial operands and memory:
//! `emit_selftest`. Needs no title or keys, so it runs in CI.
//!
//! Encodings are swept from [`switch_jit::emits`], never hand-assembled.
//!
//! ```text
//! cargo run --release --example emit_selftest
//! node tools/emit_difftest.mjs --out=target/emit-selftest
//! ```

mod common;

use clap::Parser;

use common::emit::{self, LAYOUT, POOL_AT};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use switch_arm::disasm::disassemble;
use switch_core::cpu::Cpu;
use switch_jit::{defers, emits};

/// Slot of the `n`th window page, scattered so page-boundary checks are exercised.
/// [`WINDOW_PAGES`] is prime, so the stepping reaches every slot.
const SCATTER: u32 = 7;
fn pool_slot(page: u32) -> u32 {
    (page * SCATTER) % WINDOW_PAGES
}

/// The guest window, starting at zero so small register seeds are addresses.
const WINDOW_AT: u32 = 0;
const WINDOW_PAGES: u32 = 17;
const PAGE_BYTES: u32 = 4096;
const WINDOW_BYTES: u32 = WINDOW_PAGES * PAGE_BYTES;

/// Where the test program is mapped, inside that window.
const CODE_AT: u32 = 0x1000;

/// The read watchpoint, armed for every case.
const READ_WATCH_AT: u32 = 0x40;
const READ_WATCH_BYTES: u32 = 0x40;

/// The write watchpoint, over a range distinct from the read one.
const WATCH_AT: u32 = 0xC0;
const WATCH_BYTES: u32 = 0x40;

/// The cached page; stores there must hand back. Re-armed per case.
const WATCHED_PAGE_AT: u32 = 3 * PAGE_BYTES;

/// Two write-protected pages with writable pages between, which stores see
/// through the cached-pages bitmap.
const READONLY_ONE: (u32, u32) = (5 * PAGE_BYTES, 6 * PAGE_BYTES);
const READONLY_TWO: (u32, u32) = (8 * PAGE_BYTES, 9 * PAGE_BYTES);

/// What `MRS` of the thread registers reads; small enough for the manifest's numbers.
const TPIDR_SEED: u64 = 0x1234_5678_9ABC;
const TPIDR_RW_SEED: u64 = 0x0FED_CBA9_8765;

/// The clock at the block's start, by seed set: the edges of the tick
/// conversion's quotient and remainder, and values whose 64-bit product overflows.
const CLOCK_SEEDS: [u64; 6] = [
    0,
    1_019_999_999,
    1_020_000_000,
    0x2000_0000_0000_0123,
    0xFFFF_FFFF_FFFF_F000,
    0x7FFF_FFFF_FFFF_FFFF,
];

/// `MSR NZCV, X0`: the preamble that seeds the flags.
const MSR_NZCV_X0: u32 = 0xD51B_4200;

/// `RET`, ending the translated block after the last instruction under test.
const RET: u32 = 0xD65F_03C0;

/// Instructions of one form per block.
const PER_FORM: usize = 16;

/// An instruction's form: its disassembly with registers and immediates
/// replaced, which keys a bucket.
fn form(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'0' && i + 1 < b.len() && b[i + 1] | 0x20 == b'x' {
            i += 2;
            while i < b.len() && b[i].is_ascii_hexdigit() {
                i += 1;
            }
            out.push('_');
        } else if b[i].is_ascii_digit() {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            out.push('_');
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

/// Random fills per 11-bit encoding-group prefix (bits 31:21) during the sweep.
const FILLS: usize = 256;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    shared: common::Shared,
    /// Where the modules and the manifest are written.
    #[arg(
        short = 'o',
        long,
        default_value = "target/emit-selftest",
        value_name = "DIR"
    )]
    out: String,
}

fn main() {
    let out_dir = common::parse::<Cli>(|cli| common::Flags::default().with(&cli.shared)).out;
    let buckets = survey();

    std::fs::create_dir_all(&out_dir).expect("cannot create the output directory");
    std::fs::write(format!("{out_dir}/guest.bin"), window_bytes())
        .expect("cannot write the window");

    let mut manifest = String::new();
    let mut cases = 0usize;
    let mut faulted = 0usize;
    let mut refused = 0usize;
    let mut rewrote = 0usize;
    let mut handed_back = 0usize;
    let mut pinned = 0usize;
    let all_flags: Vec<u8> = (0u8..16).collect();

    let mut groups: Vec<(String, Vec<Vec<u32>>)> = buckets
        .into_iter()
        .map(|(form, encodings)| {
            // Instructions that can hand back get their own block.
            let bodies = if encodings.iter().copied().any(defers) {
                encodings.iter().map(|&e| vec![e]).collect()
            } else {
                vec![encodings]
            };
            (form, bodies)
        })
        .collect();
    groups.extend(fused_sequences());

    for (form, bodies) in &groups {
        let bucket_hands_back = bodies.iter().flatten().copied().any(defers);
        // NZCV does not affect memory accesses, so those run under one setting.
        let flags: &[u8] = if bucket_hands_back {
            &all_flags[..1]
        } else {
            &all_flags
        };

        for body in bodies {
            let hands_back = body.iter().copied().any(defers);
            let mut program = vec![MSR_NZCV_X0];
            program.extend_from_slice(body);
            program.push(RET);
            let code = code_bytes(&program);
            let start = baseline(&code);
            let mut cpu = mapped_cpu(&code);
            let block_at = CODE_AT + 4;

            // The code page is part of each case's starting state.
            manifest.push_str("code ");
            for b in &code {
                let _ = write!(manifest, "{b:02x}");
            }
            manifest.push('\n');

            for set in 0..SEEDS {
                for &nzcv in flags {
                    // A case before this one may have stored over the preamble.
                    cpu.mem
                        .map(u64::from(WINDOW_AT), &start)
                        .expect("the window is mapped");
                    seed(&mut cpu, set, nzcv);
                    for i in 0..32 {
                        cpu.set_vreg(i, emit::kind_seed(i, seed_kind(set)));
                    }

                    cpu.set_fpsr(0);
                    // Every rounding mode, which only FRINTX and FRINTI read.
                    let fpcr = ((set % 4) as u32) << 22;
                    cpu.set_fpcr(fpcr);
                    cpu.set_thread_pointers(TPIDR_SEED, TPIDR_RW_SEED);
                    cpu.cycles = CLOCK_SEEDS[set % CLOCK_SEEDS.len()];
                    // The fuel is zero, so the origin is the clock itself.
                    let origin = cpu.cycles;
                    let before = cpu.reg_slots();
                    let nzcv_before = cpu.nzcv();
                    let Ok((module, path)) = cpu.emit_block_at(block_at, LAYOUT) else {
                        refused += 1;
                        continue;
                    };
                    let mut ops = path.len() - 1;

                    // Reset the window through `map` (ignoring read-only ranges) and re-arm the
                    // cached page before each block.
                    cpu.mem
                        .map(u64::from(WINDOW_AT), &start)
                        .expect("the window is mapped");
                    cpu.mem.take_read_hit();
                    cpu.mem.take_watch_hit();
                    cpu.mem.mark_code_page(u64::from(WATCHED_PAGE_AT));
                    cpu.mem.dirty_code_pages(0);
                    arm_monitor(&mut cpu, body[0], set);
                    let monitor_before = cpu.exclusive_state();
                    let mut fault = false;
                    // A terminator that faults (a branch above 4 GiB, where no code is) after the
                    // body ran: the block retires the body and hands the terminator back.
                    let mut terminator_fault = false;
                    // A branch taken before the end leaves the block there.
                    let mut took = false;
                    for i in 0..ops {
                        if cpu.step().is_err() {
                            fault = true;
                            terminator_fault = i > 0 && i + 1 == ops;
                            break;
                        }
                        if path[i + 1] != u32::MAX && cpu.get_pc() != path[i + 1] {
                            took = true;
                            ops = i + 1;
                            break;
                        }
                    }
                    if fault && !hands_back && !terminator_fault {
                        faulted += 1;
                        continue;
                    }
                    // A store over the block's own terminator; real code pages hand back.
                    let ended = path.last() == Some(&u32::MAX);
                    let left = took || ended;
                    if ended
                        && !took
                        && cpu.mem.read_u32(u64::from(path[ops - 1])).ok() != Some(RET)
                    {
                        rewrote += 1;
                        continue;
                    }

                    // Faults, watched reads and writes, and cached-page stores must all hand
                    // back with no state change.
                    let body_must_hand_back = cpu.mem.take_read_hit().is_some()
                        || cpu.mem.take_watch_hit().is_some()
                        || cpu
                            .mem
                            .dirty_code_pages(0)
                            .is_none_or(|pages| !pages.is_empty());
                    let must_hand_back = (fault && !terminator_fault) || body_must_hand_back;

                    let name = format!("case{cases:05}");
                    std::fs::write(format!("{out_dir}/{name}.wasm"), &module)
                        .expect("cannot write a module");
                    // A written terminator leaves with the interpreter's pc.
                    let mode = match (hands_back, must_hand_back, left) {
                        (false, false, _) if terminator_fault => format!("upto:{}", ops - 1),
                        (true, false, _) if terminator_fault => format!("maybe-upto:{}", ops - 1),
                        (false, _, false) => "exact".into(),
                        (false, _, true) => format!("left:{:#010x}", cpu.get_pc()),
                        (true, false, false) => "maybe".into(),
                        (true, false, true) => format!("maybe-left:{:#010x}", cpu.get_pc()),
                        (true, true, _) => {
                            pinned += 1;
                            "none".into()
                        }
                    };
                    let _ = write!(
                        manifest,
                        "{name} {block_at:#010x} {ops} {mode} {nzcv_before:#010x} {:#010x}",
                        cpu.nzcv()
                    );
                    for v in before {
                        let _ = write!(manifest, " {v:016x}");
                    }
                    manifest.push_str(" |");
                    for v in cpu.reg_slots() {
                        let _ = write!(manifest, " {v:016x}");
                    }
                    manifest.push_str(" !");
                    manifest.push_str(&memory_delta(&cpu, &start));
                    manifest.push_str(&emit::vreg_delta(&cpu, |i| {
                        emit::kind_seed(i, seed_kind(set))
                    }));
                    if let Some(kind) = seed_kind(set) {
                        let _ = write!(manifest, " {kind}");
                    }
                    let _ = write!(
                        manifest,
                        " fpsr:0:{:x} fpcr:{fpcr:x} clock:{origin:x}",
                        cpu.fpsr()
                    );
                    let monitor_after = cpu.exclusive_state();
                    let _ = write!(
                        manifest,
                        " excl:{:x}:{}:{:x}:{:x}:{:x}:{}:{:x}:{:x}",
                        monitor_before.0,
                        u8::from(monitor_before.1),
                        monitor_before.2[0],
                        monitor_before.2[1],
                        monitor_after.0,
                        u8::from(monitor_after.1),
                        monitor_after.2[0],
                        monitor_after.2[1],
                    );
                    manifest.push('\n');
                    cases += 1;
                }
            }
        }
        if bucket_hands_back {
            handed_back += 1;
        }
        println!(
            "  {form:<34} {:>3} encodings   {}",
            bodies.iter().map(Vec::len).sum::<usize>(),
            disassemble(bodies[0][0])
        );
    }

    let header = emit::header()
        + &format!(
            "tpidr_values {TPIDR_SEED} {TPIDR_RW_SEED}\n\
         code_at {CODE_AT}\n\
         read_watch {READ_WATCH_AT} {}\n\
         watch {WATCH_AT} {}\n\
         watched_page {WATCHED_PAGE_AT} {} {}\n\
         wasm_pages {}\n\
         {}",
            READ_WATCH_AT + READ_WATCH_BYTES,
            WATCH_AT + WATCH_BYTES,
            READONLY_ONE.0,
            READONLY_TWO.0,
            (POOL_AT + WINDOW_BYTES).div_ceil(64 * 1024),
            page_lines(),
        );
    std::fs::write(format!("{out_dir}/manifest.txt"), header + &manifest)
        .expect("cannot write the manifest");

    println!(
        "{cases} cases over {} forms written to {out_dir}/ \
         ({handed_back} forms able to hand an instruction back, \
         {pinned} cases where it has to, \
         {refused} blocks the emitter refused, {faulted} that faulted, \
         {rewrote} that stored over their terminator)",
        groups.len()
    );
    println!("now run: node tools/emit_difftest.mjs --out={out_dir}");
}

/// What the vector registers hold for a seed set besides noise: `specials` or `doubles`.
fn seed_kind(set: usize) -> Option<&'static str> {
    match set {
        SPECIALS_SET => Some("specials"),
        DOUBLES_SET => Some("doubles"),
        _ => None,
    }
}

/// The byte at guest address `a`, distinct across load widths and signs.
fn pattern(a: u32) -> u8 {
    (splitmix(u64::from(a) ^ 0xA5A5_5A5A_1234_4321) >> 27) as u8
}

/// The guest window's starting contents, in guest order.
fn window_bytes() -> Vec<u8> {
    (0..WINDOW_BYTES).map(|a| pattern(WINDOW_AT + a)).collect()
}

/// Where each window page goes, in `guest.bin` order.
fn page_lines() -> String {
    let mut slots: Vec<u32> = (0..WINDOW_PAGES).map(pool_slot).collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(
        slots.len(),
        WINDOW_PAGES as usize,
        "the scatter has to be a permutation or two guest pages share a slot"
    );
    let mut out = String::new();
    for page in 0..WINDOW_PAGES {
        let guest = WINDOW_AT + page * PAGE_BYTES;
        let wasm = POOL_AT + pool_slot(page) * PAGE_BYTES;
        let _ = writeln!(out, "page {guest} {wasm}");
    }
    out
}

fn code_bytes(program: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(program.len() * 4);
    for insn in program {
        out.extend_from_slice(&insn.to_le_bytes());
    }
    out
}

/// A `Cpu` with the window mapped and filled, `code` loaded and the watchpoint armed.
fn mapped_cpu(code: &[u8]) -> Cpu {
    let cpu = common::new_cpu();
    cpu.mem
        .map_zero(u64::from(WINDOW_AT), u64::from(WINDOW_BYTES))
        .expect("cannot map the guest window");
    cpu.mem
        .write_bytes(u64::from(WINDOW_AT), &window_bytes())
        .expect("cannot fill the guest window");
    cpu.mem
        .map(u64::from(CODE_AT), code)
        .expect("cannot write the code");
    cpu.mem
        .mark_readonly(u64::from(READONLY_ONE.0), u64::from(READONLY_ONE.1));
    cpu.mem
        .mark_readonly(u64::from(READONLY_TWO.0), u64::from(READONLY_TWO.1));
    cpu.mem
        .watch_reads(u64::from(READ_WATCH_AT), u64::from(READ_WATCH_BYTES));
    cpu.mem
        .watch_writes(u64::from(WATCH_AT), u64::from(WATCH_BYTES));
    cpu
}

/// The window as a case starts: the shared pattern with this body's code.
fn baseline(code: &[u8]) -> Vec<u8> {
    let mut out = window_bytes();
    let at = (CODE_AT - WINDOW_AT) as usize;
    out[at..at + code.len()].copy_from_slice(code);
    out
}

/// The window bytes the block changed, as `offset:hex` runs.
fn memory_delta(cpu: &Cpu, baseline: &[u8]) -> String {
    let mut now = vec![0u8; WINDOW_BYTES as usize];
    cpu.mem
        .read_into(u64::from(WINDOW_AT), &mut now)
        .expect("the window is mapped");
    let mut out = String::new();
    let mut at = 0usize;
    while at < now.len() {
        if now[at] == baseline[at] {
            at += 1;
            continue;
        }
        let start = at;
        while at < now.len() && now[at] != baseline[at] {
            at += 1;
        }
        let _ = write!(out, " {start}:");
        for b in &now[start..at] {
            let _ = write!(out, "{b:02x}");
        }
    }
    out
}

/// The encodings the emitter can write, grouped by [`form`].
/// The bucket an encoding belongs to. The disassembler names no Advanced SIMD form; those are
/// keyed by encoding.
fn bucket_key(insn: u32) -> String {
    let text = disassemble(insn);
    if text.starts_with(".word") {
        format!(".word {:08x}", insn & !(0x1F | 0x1F << 5 | 0x1F << 16))
    } else {
        form(&text)
    }
}

fn survey() -> BTreeMap<String, Vec<u32>> {
    let mut rng = 0x243F_6A88_85A3_08D3u64;
    let mut buckets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for prefix in 0u32..(1 << 11) {
        for _ in 0..FILLS {
            let insn = (prefix << 21) | (next(&mut rng) as u32 & 0x1F_FFFF);
            if !emits(insn) {
                continue;
            }
            let slot = buckets.entry(bucket_key(insn)).or_default();
            if slot.len() < PER_FORM {
                slot.push(insn);
            }
        }
    }
    // Random fills almost never land on one system register; sweep the generic
    // timer's (`MRS Xt, S3_3_C14_C0_<op2>`), which read the clock, a form each.
    for op2 in 0..8u32 {
        for rt in 0..32u32 {
            let insn = 0xD53B_E000 | op2 << 5 | rt;
            if !emits(insn) {
                continue;
            }
            let slot = buckets
                .entry(format!("mrs x_, s3_3_c14_c0_{op2}"))
                .or_default();
            if slot.len() < PER_FORM {
                slot.push(insn);
            }
        }
    }
    // Nor do they land on the scalar FRINTs, whose opcode and fixed bits are 11 matching bits.
    for ftype in 0..2u32 {
        for opcode in [8, 9, 10, 11, 12, 14, 15u32] {
            for pick in 0..PER_FORM as u32 {
                let insn = 0x1E20_4000 | ftype << 22 | opcode << 15 | (pick * 5 % 32) << 5 | pick;
                if !emits(insn) {
                    continue;
                }
                let slot = buckets
                    .entry(format!("frint ftype {ftype} opcode {opcode}"))
                    .or_default();
                if slot.len() < PER_FORM {
                    slot.push(insn);
                }
            }
        }
    }
    buckets
}

const SUBS_IMM: u32 = 0x7100_0000;
const SUBS_REG: u32 = 0x6B00_0000;
const ADDS_REG: u32 = 0x2B00_0000;
const ADD_REG: u32 = 0x0B00_0000;
const ANDS_REG: u32 = 0x6A00_0000;
const CSEL: u32 = 0x9A80_0000;
const B_COND: u32 = 0x5400_0000;
const NOP: u32 = 0xD503_201F;

/// How many compare-and-branch sequences are drawn from the full space.
const SEQUENCES: usize = 600;

/// `cmp` and `b.cond` pairs with something between them, each leaving at a taken branch to the
/// final `RET`. The pair is what the translator fuses; what follows decides whether its flags
/// are held back or built at once.
fn fused_sequences() -> Vec<(String, Vec<Vec<u32>>)> {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut pick = |n: u64| (next(&mut rng) % n) as u32;
    let mut groups = Vec::new();
    for _ in 0..SEQUENCES {
        let sf = pick(2) << 31;
        let compare = |kind: u32, rn: u32, rm: u32, imm: u32| match kind {
            0 => sf | SUBS_IMM | imm << 10 | rn << 5 | 31,
            _ => sf | SUBS_REG | rm << 16 | rn << 5 | 31,
        };
        let mut seq = vec![];
        let kind = pick(2);
        let rn = 1 + pick(4);
        let rm = if pick(3) == 0 { rn } else { 1 + pick(4) };
        seq.push(compare(kind, rn, rm, [0, 1, 0xFFF, 0x7F][pick(4) as usize]));
        let first = seq.len();
        seq.push(B_COND | pick(16));
        let middle = pick(4);
        match middle {
            1 => seq.push(sf | ADD_REG | 3 << 16 | 2 << 5 | 2),
            2 => seq.push(CSEL | 3 << 16 | pick(16) << 12 | 2 << 5 | 5),
            3 => seq.push(sf | ANDS_REG | 3 << 16 | 2 << 5 | 5),
            _ => {}
        }
        let tail = pick(4);
        let second = seq.len();
        match tail {
            0 => seq.push(compare(0, 2, 0, [0, 1, 0xFFF][pick(3) as usize])),
            1 => seq.push(compare(1, 2, if pick(2) == 0 { 2 } else { 3 }, 0)),
            2 => seq.push(sf | ADDS_REG | 3 << 16 | 2 << 5 | 6),
            _ => {}
        }
        if tail < 2 {
            seq.push(B_COND | pick(16));
        }
        // A branch to the next instruction would be taken and not taken at once.
        seq.push(NOP);
        let end = 1 + seq.len();
        for at in [first, second] {
            if seq.get(at).is_some_and(|w| w & 0xFF00_0010 == B_COND) {
                let offset = (end - (1 + at)) as u32;
                seq[at] |= offset << 5;
            }
        }
        let form = format!(
            "fused compare sf {} kind {kind} middle {middle} tail {tail}",
            sf >> 31
        );
        groups.push((form, vec![seq]));
    }
    groups
}

/// How many register-content sets each block is run under.
const SEEDS: usize = 12;

/// The set whose vector registers hold zeros, infinities and NaNs instead of noise.
const SPECIALS_SET: usize = SEEDS - 1;

/// The set whose vector registers hold ordinary doubles.
const DOUBLES_SET: usize = SEEDS - 2;

/// Arm the monitor for an exclusive load or store at the address its base register holds:
/// not at all, with what memory holds, or with something else, by seed set.
fn arm_monitor(cpu: &mut Cpu, insn: u32, set: usize) {
    let group = (insn >> 21) & 0x1FF;
    let exclusive = matches!(group, 0b001000000..=0b001000011);
    let pair = group & 1 == 1;
    let rn = ((insn >> 5) & 0x1F) as usize;
    if !exclusive || rn == 31 || set.is_multiple_of(3) {
        cpu.set_exclusive(false, 0, [0, 0]);
        return;
    }
    let addr = cpu.reg_slots()[rn];
    let size = (insn >> 30) & 0b11;
    let held = match (pair, size) {
        (_, 0) => cpu.mem.read_u8(addr).map(|v| [u64::from(v), 0]),
        (_, 1) => cpu.mem.read_u16(addr).map(|v| [u64::from(v), 0]),
        (false, 2) => cpu.mem.read_u32(addr).map(|v| [u64::from(v), 0]),
        (false, _) => cpu.mem.read_u64(addr).map(|v| [v, 0]),
        (true, 2) => cpu.mem.read_u64(addr).map(|v| [v, 0]),
        (true, _) => cpu
            .mem
            .read_u64(addr)
            .and_then(|lo| Ok([lo, cpu.mem.read_u64(addr.wrapping_add(8))?])),
    };
    match held {
        // A mismatch in either doubleword must fail the store.
        Ok([lo, hi]) => {
            let value = match set % 3 {
                1 => [lo, hi],
                _ if set.is_multiple_of(2) && pair && size == 3 => [lo, hi ^ 1],
                _ => [lo ^ 1, hi],
            };
            cpu.set_exclusive(true, addr, value);
        }
        Err(_) => cpu.set_exclusive(false, 0, [0, 0]),
    }
}

/// Seed flags first (the preamble clobbers `X0`), then the register file.
fn seed(cpu: &mut Cpu, set: usize, nzcv: u8) {
    cpu.set_reg(0, u64::from(nzcv) << 28);
    cpu.set_pc(CODE_AT);
    cpu.step().expect("the preamble cannot fault");
    assert_eq!(
        cpu.nzcv() >> 28,
        u32::from(nzcv),
        "the preamble did not set the flags, so every conditional form here is \
         being tested under one setting"
    );
    for i in 0..31u8 {
        cpu.set_reg(i, seed_value(set, u64::from(i)));
    }
    cpu.set_pc_and_sp(CODE_AT + 4, seed_value(set, 31));
}

/// Register `i` under set `set`: adversarial seeds for `SDIV` overflow and
/// shift amounts around 32 and 64.
fn seed_value(set: usize, i: u64) -> u64 {
    let even = i.is_multiple_of(2);
    match set {
        0 => 0,
        1 => u64::MAX,
        2 => {
            if even {
                1 << 63
            } else {
                u64::MAX
            }
        }
        3 => {
            if even {
                0x8000_0000
            } else {
                0xFFFF_FFFF
            }
        }
        4 => i,
        5 => 32 + i,
        6 => 63 + i,
        7 | 11 => splitmix(0x9E37_79B9_7F4A_7C15 ^ i),
        8 => splitmix(0xD1B5_4A32_D192_ED03 ^ i),
        9 => {
            if even {
                splitmix(i)
            } else {
                i % 65
            }
        }
        // The last bytes of any page but the window's last, so accesses straddle
        // into a mapped page.
        _ => {
            let page = i % u64::from(WINDOW_PAGES - 1);
            (page + 1) * u64::from(PAGE_BYTES) - i % 9
        }
    }
}

/// SplitMix64, so runs are reproducible.
fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix(*state)
}
