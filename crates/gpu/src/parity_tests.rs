//! Device output against the software rasterizer.

use crate::tests::device;

use switch_core::gpu::engine::twod::Engine2D;
use switch_core::gpu::renderer::{Blit, BlitRoute, Renderer, Software, Submit};
use switch_core::gpu::surface::{self, blend, taps, ColorFormat, Layout, Surface};
use switch_core::gpu::testing::{self, Harness};

/// A solid white triangle over a multisample mode, by both renderers; only coverage can differ.
fn compare(mode: u32, samples_x: u32, samples_y: u32, set_up: impl Fn(&mut Harness)) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let colour = [1.0f32, 1.0, 1.0, 1.0];

    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::new();
        h.multisample(mode, samples_x, samples_y);
        set_up(&mut h);
        h.triangle(colour);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    let before = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    // Surface any device rejection before comparing.
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(
        got, want,
        "mode {mode} ({samples_x}x{samples_y}) came out differently on the device"
    );
}

/// One draw, rendered by both renderers, colour and depth.
fn agrees(set_up: impl Fn(&mut Harness)) {
    agrees_shading(Harness::new, |_| {}, set_up);
}

/// [`agrees`] with a custom fragment shader, and `tune` applied to the device.
fn agrees_shading(
    new: impl Fn() -> Harness,
    tune: impl Fn(&mut super::Gpu),
    set_up: impl Fn(&mut Harness),
) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    tune(&mut gpu);
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = new();
        set_up(&mut h);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        (h.target(), h.depth())
    };
    let want = build(None);
    let before = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got.0, want.0, "the colour surface differs");
    assert_eq!(got.1, want.1, "the depth surface differs");
}

/// A 10-10-10-2 colour attribute renders the same on both renderers.
#[test]
fn a_10_10_10_2_colour_reaches_the_same_pixels_on_both_renderers() {
    const UNORM: u32 = 2;
    const SNORM: u32 = 1;
    for (ty, word) in [
        // Magenta, opaque: red and blue at their largest, alpha 3 of 3.
        (UNORM, 0x3ff | 0x3ff << 20 | 0b11 << 30),
        // Through snorm: 511 is 1, -512 clamps to -1 then 0, and a two-bit 1 is 1.
        (SNORM, 0x1ff | 0x200 << 10 | 0x1ff << 20 | 0b01 << 30),
    ] {
        let set_up = move |h: &mut Harness| {
            h.triangle([0.0; 4]);
            // Attribute 1, the colour: offset 16, size 0x30.
            h.engine
                .regs
                .set(0x458 + 1, (16 << 7) | (0x30 << 21) | (ty << 27));
            let vertices = h.base + 0x400;
            for vertex in 0..3u64 {
                h.vmm
                    .write_u32(&h.mem, vertices + vertex * 32 + 16, word)
                    .unwrap();
            }
        };
        agrees(set_up);
        let mut h = Harness::new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        assert_eq!(h.texel(1, 1), 0xffff_00ff, "type {ty}: opaque magenta");
    }
}

/// A colour through local memory (`st.64 l[RZ + 0x10]` and back) renders the same on both.
#[test]
fn a_colour_through_local_memory_reaches_the_same_pixels_on_both_renderers() {
    use switch_shader::isa::{self, MemSize};
    use switch_shader::testing::block;
    use switch_shader::Op;
    const ALWAYS: u64 = 7 << 16;
    const RZ: u64 = 0xff << 8;
    let at = 0x10u64 << 20;
    let stl = ((0xef50u64 | 5) << 48) | at | ALWAYS | RZ;
    let ldl = ((0xef40u64 | 5) << 48) | at | ALWAYS | RZ;
    assert_eq!(
        isa::decode(stl).op,
        Op::Stl {
            addr: 0xff,
            offset: 0x10,
            src: 0,
            size: MemSize::B64
        }
    );
    assert_eq!(
        isa::decode(ldl).op,
        Op::Ldl {
            dst: 0,
            addr: 0xff,
            offset: 0x10,
            size: MemSize::B64
        }
    );
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let shader = move || {
        let mut bytes = block(
            (0xe1a0070f, 0x00240401),
            (0xcff7ff00, 0xe003ff87), // ipa pass $r0 a[0x7c]
            (0x00470003, 0x50800000), // mufu rcp $r3 $r0
            (0x0037ff00, 0xe043ff88), // ipa $r0 a[0x80] $r3
        );
        bytes.extend(block(
            (0xb0400341, 0x055c8400),
            (0x4037ff01, 0xe043ff88), // ipa $r1 a[0x84] $r3
            (0x8037ff02, 0xe043ff88), // ipa $r2 a[0x88] $r3
            (0xc037ff03, 0xe043ff88), // ipa $r3 a[0x8c] $r3
        ));
        bytes.extend(block(
            (0xffe1ffef, 0x001f8000),
            split(stl),
            split(ldl),
            (0x0007000f, 0xe3000000), // exit
        ));
        bytes
    };
    let set_up = |h: &mut Harness| h.triangle([1.0, 0.0, 1.0, 1.0]);
    agrees_shading(
        move || Harness::with_fragment_shader(shader()),
        |_| {},
        set_up,
    );
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xffff_00ff, "red survived the round trip");
}

/// `lea.hi`'s 64-bit negate and shift, done on two words in WGSL, gives what the interpreter
/// gives: each channel is 1.0 only when its `lea` produced the expected word.
#[test]
fn lea_computes_the_same_words_on_both_renderers() {
    use switch_shader::isa::{self, ICmp};
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let lea_hi = |dst: u64, a: u64, b: u64, hi: u64, shift: u64, neg: u64| {
        0x5bdfu64 << 48 | hi << 39 | neg << 37 | shift << 28 | b << 20 | PT | a << 8 | dst
    };
    let lea_neg = |dst: u64, a: u64, b: u64, shift: u64| {
        0x5bd7u64 << 48 | 1 << 45 | shift << 39 | b << 20 | PT | a << 8 | dst
    };
    // iset.eq.u32.and.bf dst, a, b, pt
    let iset = |dst: u64, a: u64, b: u64| {
        0x5b54u64 << 48 | 1 << 44 | 7 << 39 | b << 20 | PT | a << 8 | dst
    };
    let leas = [
        // A borrow out of the low word: (0:2) negated, shifted right by one.
        lea_hi(6, 8, 3, 9, 31, 1),
        // No borrow: (1:0) negated.
        lea_hi(7, 10, 3, 11, 31, 1),
        // A shift of zero takes the high word whole.
        lea_hi(12, 4, 3, 5, 0, 0),
        lea_neg(13, 14, 3, 4),
    ];
    for word in leas {
        assert!(matches!(isa::decode(word).op, Op::Lea { .. }), "{word:#x}");
    }
    assert!(matches!(
        isa::decode(iset(0, 6, 16)).op,
        Op::Iset {
            cmp: ICmp::Eq,
            bf: true,
            ..
        }
    ));
    let words = [
        mov32i(3, 0x10),
        mov32i(8, 2),
        mov32i(9, 0),
        mov32i(10, 0),
        mov32i(11, 1),
        mov32i(4, 0x1234),
        mov32i(5, 7),
        mov32i(14, 3),
        leas[0],
        leas[1],
        leas[2],
        leas[3],
        mov32i(16, 0xf),
        mov32i(17, 0x8000_0010),
        mov32i(18, 0x17),
        mov32i(19, 0xffff_ffe0),
        iset(0, 6, 16),
        iset(1, 7, 17),
        iset(2, 12, 18),
        iset(3, 13, 19),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| h.triangle([0.0; 4]);
    agrees_shading(
        move || Harness::with_fragment_shader(shader()),
        |_| {},
        set_up,
    );
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xffff_ffff, "every lea matched");
}

/// Put `words` in guest memory and name them in the fragment stage's bank 0 at `c0[0x110]`.
fn bind_global(h: &mut Harness, words: &[u32]) {
    let constants = h.base + 0x1500;
    let buffer = h.base + 0x1a00;
    for (word, &value) in words.iter().enumerate() {
        h.vmm
            .write_u32(&h.mem, buffer + word as u64 * 4, value)
            .unwrap();
    }
    h.vmm
        .write_u32(&h.mem, constants + 0x110, buffer as u32)
        .unwrap();
    h.vmm
        .write_u32(&h.mem, constants + 0x114, (buffer >> 32) as u32)
        .unwrap();
    let mut ctx = switch_core::gpu::exec::ExecCtx {
        mem: &h.mem,
        vmm: &h.vmm,
        as_id: h.as_id,
        host1x: &mut h.host1x,
        stats: &mut h.stats,
        trace: false,
    };
    for (method, arg) in [
        (0x8E0, 0x200),
        (0x8E1, (constants >> 32) as u32),
        (0x8E2, constants as u32),
        (0x900 + 4 * 8 + 4, 1),
    ] {
        h.engine.write(method, arg, true, &mut ctx).unwrap();
    }
}

/// A `ldg` through a constant-bank descriptor reads the address the add made, even
/// when the shader rewrites the register the offset came from before loading.
#[test]
fn a_global_load_reads_where_the_address_points_after_its_offset_register_changes() {
    use switch_shader::isa::{self, MemSize};
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    const ONE: u32 = 0x3f80_0000;
    const HALF: u32 = 0x3f00_0000;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    // iadd dst, a, c0[word * 4], carrying out of the low half or into the high one.
    let iadd_c0 = |dst: u64, a: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | a << 8 | dst
    };
    let ldg = |dst: u64, addr: u64| 0xeed0u64 << 48 | 4 << 48 | PT | addr << 8 | dst;
    let words = [
        mov32i(7, 16),
        iadd_c0(10, 7, 0x110 / 4, 0, 1),
        iadd_c0(11, RZ, 0x114 / 4, 1, 0),
        // The offset register changes; the address pair does not.
        mov32i(7, 0),
        ldg(0, 10),
        mov32i(12, 20),
        // The offset register is the address register itself.
        iadd_c0(12, 12, 0x110 / 4, 0, 1),
        iadd_c0(13, RZ, 0x114 / 4, 1, 0),
        ldg(1, 12),
        mov32i(2, 0),
        mov32i(3, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    assert_eq!(
        isa::decode(ldg(0, 10)).op,
        Op::Ldg {
            dst: 0,
            addr: 10,
            offset: 0,
            size: MemSize::B32
        }
    );
    assert!(matches!(
        isa::decode(iadd_c0(10, 7, 0x110 / 4, 0, 1)).op,
        Op::Iadd {
            dst: 10,
            a: 7,
            cout: true,
            cin: false,
            ..
        }
    ));
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.triangle([0.0; 4]);
        // Every word but the two the offsets name reads as one half.
        let words: Vec<u32> = (0..16)
            .map(|word| if word == 4 || word == 5 { ONE } else { HALF })
            .collect();
        bind_global(h, &words);
    };
    agrees_shading(
        move || Harness::with_fragment_shader(shader()),
        |_| {},
        set_up,
    );
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xff00_ffff, "both loads read one");
}

/// `red` on a descriptor's buffer lands in guest memory as the rasterizer leaves it: one
/// add per covered fragment, and an or of a bit.
#[test]
fn a_global_reduction_leaves_the_same_words_in_guest_memory_on_both_renderers() {
    use switch_shader::testing::block;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let iadd_c0 = |dst: u64, a: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | a << 8 | dst
    };
    // red.<op>.u32 [addr + offset], src with the operation in bits 23..26.
    let red = |op: u64, offset: u64, addr: u64, src: u64| {
        0xebf8u64 << 48 | offset << 28 | op << 23 | PT | addr << 8 | src
    };
    // iscadd.cc dst, a, c0[word * 4], shift: the scaled index added to the descriptor.
    let iscadd_c0 = |dst: u64, a: u64, word: u64, shift: u64| {
        0x4c18u64 << 48 | 1 << 47 | shift << 39 | word << 20 | PT | a << 8 | dst
    };
    assert!(matches!(
        switch_shader::isa::decode(iscadd_c0(10, 7, 0x110 / 4, 2)).op,
        switch_shader::Op::Iscadd {
            cout: true,
            shift: 2,
            ..
        }
    ));
    let words = [
        mov32i(7, 1),
        iscadd_c0(10, 7, 0x110 / 4, 2),
        iadd_c0(11, RZ, 0x114 / 4, 1, 0),
        mov32i(2, 1),
        mov32i(3, 4),
        red(0, 0, 10, 2),
        red(6, 4, 10, 3),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, 0x3f80_0000),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.triangle([0.0; 4]);
        bind_global(h, &[100, 1, 3]);
    };
    let words_after = |h: &Harness| -> Vec<u32> {
        (0..3u64)
            .map(|word| h.vmm.read_u32(&h.mem, h.base + 0x1a00 + word * 4).unwrap())
            .collect()
    };
    let mut want = Harness::with_fragment_shader(shader());
    set_up(&mut want);
    want.draw_with(&mut Software).expect("the draw");
    let covered = words_after(&want)[1] - 1;
    assert!(covered > 0, "the triangle covers fragments");
    assert_eq!(words_after(&want)[0], 100, "a word left alone");
    assert_eq!(words_after(&want)[2], 7, "the or");

    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut got = Harness::with_fragment_shader(shader());
    set_up(&mut got);
    let before = gpu.fallbacks;
    got.draw_with(&mut gpu).expect("the draw");
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    assert_eq!(
        words_after(&got),
        [100, 1, 3],
        "nothing lands before the flush"
    );
    // A second draw before the flush works on the words the first left on the device.
    got.draw_with(&mut gpu).expect("the second draw");
    assert_eq!(gpu.fallbacks, before, "the second draw fell back");
    got.flush_with(&mut gpu);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    let twice = words_after(&got);
    assert_eq!(twice[1] - 1, 2 * covered, "both draws counted");
    assert_eq!(twice[2], 7);
}

const PT: u64 = 7 << 16;
const RZ: u64 = 0xff;

fn mov32i(dst: u64, imm: u32) -> u64 {
    0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst
}

/// `body` between a prologue that points `r10` at the global buffer and an `exit`, drawn by
/// both renderers over `initial` words; returns the words the rasterizer leaves. `size` is the
/// descriptor's byte size, 0 for none. A second descriptor at `c0[0x120]` names the same
/// buffer with no size. The program has to fit the harness's 0x100 bytes before
/// its vertex buffer.
fn global_words_after_both(body: &[u64], initial: &[u32], size: u32) -> Vec<u32> {
    global_words_after_both_aliased(body, initial, size, 0)
}

/// [`global_words_after_both`] with the second descriptor `alias_at` bytes into the buffer.
fn global_words_after_both_aliased(
    body: &[u64],
    initial: &[u32],
    size: u32,
    alias_at: u64,
) -> Vec<u32> {
    use switch_shader::testing::block;
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let mut words = vec![iadd_c0(10, 0x110 / 4, 0, 1), iadd_c0(11, 0x114 / 4, 1, 0)];
    words.extend_from_slice(body);
    words.extend([mov32i(3, 0x3f80_0000), 0xe300_0000_0007_000f]);
    assert!(words.len() <= 24, "{} instructions", words.len());
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.triangle([0.0; 4]);
        bind_global(h, initial);
        let (constants, buffer) = (h.base + 0x1500, h.base + 0x1a00);
        let alias = buffer + alias_at;
        for (at, word) in [
            (0x118, size),
            (0x120, alias as u32),
            (0x124, (alias >> 32) as u32),
        ] {
            h.vmm.write_u32(&h.mem, constants + at, word).unwrap();
        }
    };
    let words_after = |h: &Harness| -> Vec<u32> {
        (0..initial.len() as u64)
            .map(|word| h.vmm.read_u32(&h.mem, h.base + 0x1a00 + word * 4).unwrap())
            .collect()
    };
    let mut want = Harness::with_fragment_shader(shader());
    set_up(&mut want);
    want.draw_with(&mut Software).expect("the draw");
    let want = words_after(&want);

    let Some((_serial, mut gpu)) = device() else {
        return want;
    };
    let mut got = Harness::with_fragment_shader(shader());
    set_up(&mut got);
    let before = gpu.fallbacks;
    got.draw_with(&mut gpu).expect("the draw");
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    got.flush_with(&mut gpu);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(words_after(&got), want, "the device left other words");
    want
}

/// Every global atomic the device runs lands the word the rasterizer leaves, signed and float
/// reductions and the compare-exchange forms included. Each is applied once per covered fragment.
#[test]
fn global_atomics_leave_the_same_words_on_both_renderers() {
    use switch_shader::isa::{self, AtomOp, AtomSpace, AtomType};
    use switch_shader::Op;
    let red = |op: u64, ty: u64, word: u64, src: u64| {
        0xebf8u64 << 48 | (word * 4) << 28 | op << 23 | ty << 20 | PT | 10 << 8 | src
    };
    let atom = |op: u64, word: u64, src: u64| {
        0xedu64 << 56 | op << 52 | (word * 4) << 28 | src << 20 | PT | 10 << 8 | RZ
    };
    let cas =
        |word: u64, src: u64| 0xeef0u64 << 48 | (word * 4) << 28 | src << 20 | PT | 10 << 8 | RZ;
    let (add, min, max, xor, exch) = (0, 1, 2, 7, 8);
    let (u32_, s32, f32_) = (0, 1, 3);
    for (word, op, ty) in [
        (red(add, u32_, 0, 2), AtomOp::Add, AtomType::U32),
        (red(min, s32, 1, 2), AtomOp::Min, AtomType::S32),
        (red(add, f32_, 5, 2), AtomOp::Add, AtomType::F32),
        (atom(exch, 9, 2), AtomOp::Exch, AtomType::U32),
        (cas(10, 2), AtomOp::Cas, AtomType::U32),
    ] {
        let Op::Atom {
            op: got_op,
            ty: got_ty,
            space: AtomSpace::Global,
            ..
        } = isa::decode(word).op
        else {
            panic!("{word:#x} is not a global atomic");
        };
        assert_eq!((got_op, got_ty), (op, ty), "{word:#x}");
    }
    let one = 1.0f32.to_bits();
    let initial = [
        5,
        10,
        0xffff_fff0,
        0,
        3,
        one,
        one,
        (-2.0f32).to_bits(),
        0xff,
        1,
        7,
    ];
    let counted = global_words_after_both(
        &[
            mov32i(2, 3),
            red(add, u32_, 0, 2),
            mov32i(2, 0xffff_fffe),
            red(min, s32, 1, 2),
            mov32i(2, 4),
            red(max, s32, 2, 2),
            mov32i(2, 0.5f32.to_bits()),
            red(add, f32_, 5, 2),
        ],
        &initial,
        0,
    );
    let covered = (f32::from_bits(counted[5]) - 1.0) * 2.0;
    assert!(covered >= 1.0, "the triangle covers fragments");
    let covered = covered as u32;
    assert_eq!(counted[0], 5 + 3 * covered, "add");
    assert_eq!(counted[1], 0xffff_fffe, "signed min");
    assert_eq!(counted[2], 4, "signed max");

    let rest = global_words_after_both(
        &[
            mov32i(2, 0x0f),
            red(xor, u32_, 8, 2),
            mov32i(2, 0x77),
            atom(exch, 9, 2),
            mov32i(2, 7),
            mov32i(3, 9),
            cas(10, 2),
        ],
        &initial,
        0,
    );
    assert_eq!(
        rest[8],
        0xff ^ if covered % 2 == 1 { 0x0f } else { 0 },
        "xor"
    );
    assert_eq!(rest[9], 0x77, "exch");
    assert_eq!(rest[10], 9, "cas");
}

/// A draw that writes a buffer through one descriptor and reads it through another binds it
/// twice, both writable as WebGPU asks, and leaves the words the rasterizer does.
#[test]
fn a_buffer_a_draw_writes_and_reads_through_two_descriptors_runs_on_the_device() {
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let stg = |byte: u64, src: u64| 0xeed8u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | src;
    let ldg = |byte: u64, dst: u64| 0xeed0u64 << 48 | 4 << 48 | byte << 20 | PT | 12 << 8 | dst;
    let words = global_words_after_both(
        &[
            iadd_c0(12, 0x120 / 4, 0, 1),
            iadd_c0(13, 0x124 / 4, 1, 0),
            mov32i(2, 0x5566_7788),
            stg(4, 2),
            ldg(0, 4),
            stg(8, 4),
        ],
        &[0x1122_3344, 0, 0],
        0,
    );
    assert_eq!(words, [0x1122_3344, 0x5566_7788, 0x1122_3344]);
}

/// A draw whose vertex stage reads a buffer held on the device that its fragment stage writes
/// runs there, the vertex stage reading a copy made before the draw, since it cannot bind
/// storage writable.
#[test]
fn a_vertex_read_of_a_buffer_the_fragment_stage_writes_runs_on_the_device() {
    use switch_shader::isa::{self, MemSize};
    use switch_shader::testing::block;
    use switch_shader::Op;
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let stg = |byte: u64, src: u64| 0xeed8u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | src;
    let ldg = |byte: u64, dst: u64| 0xeed0u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | dst;
    assert_eq!(
        isa::decode(ldg(8, 4)).op,
        Op::Ldg {
            dst: 4,
            addr: 10,
            offset: 8,
            size: MemSize::B32
        }
    );
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let sched = (0xfc20070f, 0x081f8441);
    // `gl_Position = aPosition; vColor = vec4(uintBitsToFloat(buffer[2]), 0, 0, 1);`
    let vertex = [
        (0x0807ff00, 0xefd9ff80), // ld b128 $r0 a[0x80]  (aPosition)
        (0x0707ff00, 0xeff1ff80), // st b128 a[0x70] $r0  (gl_Position)
        split(iadd_c0(10, 0x110 / 4, 0, 1)),
        split(iadd_c0(11, 0x114 / 4, 1, 0)),
        split(ldg(8, 4)),
        split(mov32i(5, 0)),
        split(mov32i(6, 0)),
        split(mov32i(7, 0x3f80_0000)),
        (0x0807ff04, 0xeff1ff80), // st b128 a[0x80] $r4  (vColor)
        (0x0007000f, 0xe3000000), // exit
    ];
    let vertex: Vec<u8> = vertex
        .chunks(3)
        .flat_map(|slots| {
            let nop = (0x00070f00, 0x50b00000);
            block(
                sched,
                slots[0],
                slots.get(1).copied().unwrap_or(nop),
                slots.get(2).copied().unwrap_or(nop),
            )
        })
        .collect();
    // `oColor = vColor; buffer[0] = 0x55667788;`
    let mut fragment = switch_shader::testing::solid_fragment_shader();
    fragment.truncate(fragment.len() - 32);
    fragment.extend(block(
        (0xffe1ffef, 0x001f8000),
        split(iadd_c0(10, 0x110 / 4, 0, 1)),
        split(iadd_c0(11, 0x114 / 4, 1, 0)),
        split(mov32i(8, 0x5566_7788)),
    ));
    fragment.extend(block(
        (0xffe1ffef, 0x001f8000),
        split(stg(0, 8)),
        (0x0007000f, 0xe3000000), // exit
        (0xff87000f, 0xe2400fff), // bra (padding, never reached)
    ));
    // A quarter: off the halfway points between unorm steps, where devices may round either way.
    let quarter = 0.25f32.to_bits();
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(fragment.clone());
        h.set_vertex_shader(&vertex);
        h.triangle([0.0; 4]);
        bind_global(&mut h, &[0, 0, quarter, 0]);
        // The same bank for the vertex stage, whose `Bind` block is the first.
        let mut ctx = switch_core::gpu::exec::ExecCtx {
            mem: &h.mem,
            vmm: &h.vmm,
            as_id: h.as_id,
            host1x: &mut h.host1x,
            stats: &mut h.stats,
            trace: false,
        };
        h.engine.write(0x900 + 4, 1, true, &mut ctx).unwrap();
        // The second draw finds the buffer the first wrote held on the device.
        h.draw_with(renderer).expect("the first draw");
        h.draw_with(renderer).expect("the second draw");
        h.flush_with(renderer);
        let words: Vec<u32> = (0..4u64)
            .map(|word| h.vmm.read_u32(&h.mem, h.base + 0x1a00 + word * 4).unwrap())
            .collect();
        (h.target(), words)
    };
    let want = build(&mut Software);
    assert_eq!(
        want.1,
        [0x5566_7788, 0, quarter, 0],
        "the rasterizer's words"
    );
    assert!(
        want.0.contains(&0xff00_0040),
        "the rasterizer did not draw the word the vertex stage read: {:x?}",
        want.0
    );
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want);
}

/// A draw that only reads a buffer an earlier draw in the same pass writes opens a pass of its
/// own: a pass is one usage scope, and a buffer bound writable in it cannot be bound read-only.
#[test]
fn a_draw_reading_a_buffer_the_pass_writes_opens_a_pass_of_its_own() {
    use switch_shader::testing::block;
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let stg = |byte: u64, src: u64| 0xeed8u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | src;
    let ldg = |byte: u64, dst: u64| 0xeed0u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | dst;
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    // `gl_Position = aPosition; vColor = vec4(uintBitsToFloat(buffer[2]), 0, 0, 1);`
    let vertex: Vec<u8> = [
        (0x0807ff00, 0xefd9ff80), // ld b128 $r0 a[0x80]  (aPosition)
        (0x0707ff00, 0xeff1ff80), // st b128 a[0x70] $r0  (gl_Position)
        split(iadd_c0(10, 0x110 / 4, 0, 1)),
        split(iadd_c0(11, 0x114 / 4, 1, 0)),
        split(ldg(8, 4)),
        split(mov32i(5, 0)),
        split(mov32i(6, 0)),
        split(mov32i(7, 0x3f80_0000)),
        (0x0807ff04, 0xeff1ff80), // st b128 a[0x80] $r4  (vColor)
        (0x0007000f, 0xe3000000), // exit
    ]
    .chunks(3)
    .flat_map(|slots| {
        block(
            (0xfc20070f, 0x081f8441),
            slots[0],
            slots.get(1).copied().unwrap_or(nop),
            slots.get(2).copied().unwrap_or(nop),
        )
    })
    .collect();
    // The first draw's fragment program also writes `buffer[0]`; the second's only shades.
    let mut writing = switch_shader::testing::solid_fragment_shader();
    writing.truncate(writing.len() - 32);
    writing.extend(block(
        (0xffe1ffef, 0x001f8000),
        split(iadd_c0(10, 0x110 / 4, 0, 1)),
        split(iadd_c0(11, 0x114 / 4, 1, 0)),
        split(mov32i(8, 0x5566_7788)),
    ));
    writing.extend(block(
        (0xffe1ffef, 0x001f8000),
        split(stg(0, 8)),
        (0x0007000f, 0xe3000000), // exit
        (0xff87000f, 0xe2400fff), // bra (padding, never reached)
    ));
    let shading = switch_shader::testing::solid_fragment_shader();
    const SHADING_AT: u32 = 0x2800;
    // A quarter: off the halfway points between unorm steps, where devices may round either way.
    let quarter = 0.25f32.to_bits();
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(writing.clone());
        h.set_vertex_shader(&vertex);
        h.triangle([0.0; 4]);
        bind_global(&mut h, &[0, 0, quarter, 0]);
        let program = h.base + u64::from(SHADING_AT);
        let mut ctx = h.ctx();
        for (i, word) in shading.as_chunks::<4>().0.iter().enumerate() {
            ctx.write_u32(program + i as u64 * 4, u32::from_le_bytes(*word))
                .unwrap();
        }
        // The same bank for the vertex stage, whose `Bind` block is the first.
        let mut ctx = switch_core::gpu::exec::ExecCtx {
            mem: &h.mem,
            vmm: &h.vmm,
            as_id: h.as_id,
            host1x: &mut h.host1x,
            stats: &mut h.stats,
            trace: false,
        };
        h.engine.write(0x900 + 4, 1, true, &mut ctx).unwrap();
        h.draw_with(renderer).expect("the writing draw");
        // SetProgram[Fragment]'s offset, at the program that only shades.
        h.engine.regs.set(0x800 + 5 * 0x10 + 1, SHADING_AT);
        h.draw_with(renderer).expect("the reading draw");
        h.flush_with(renderer);
        let words: Vec<u32> = (0..4u64)
            .map(|word| h.vmm.read_u32(&h.mem, h.base + 0x1a00 + word * 4).unwrap())
            .collect();
        (h.target(), words)
    };
    let want = build(&mut Software);
    assert_eq!(
        want.1,
        [0x5566_7788, 0, quarter, 0],
        "the rasterizer's words"
    );
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "a draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want);
}

/// A draw reading through a descriptor that points inside a buffer written on the device
/// reads it there, from the word the address names.
#[test]
fn a_read_inside_a_buffer_written_on_the_device_reads_it_there() {
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let stg = |byte: u64, src: u64| 0xeed8u64 << 48 | 4 << 48 | byte << 20 | PT | 10 << 8 | src;
    let ldg = |byte: u64, dst: u64| 0xeed0u64 << 48 | 4 << 48 | byte << 20 | PT | 12 << 8 | dst;
    let words = global_words_after_both_aliased(
        &[
            iadd_c0(12, 0x120 / 4, 0, 1),
            iadd_c0(13, 0x124 / 4, 1, 0),
            mov32i(2, 0x5566_7788),
            stg(4, 2),
            // The second word past the alias, the buffer's third.
            ldg(4, 4),
            stg(12, 4),
        ],
        &[0x11, 0, 0x33, 0],
        0,
        4,
    );
    assert_eq!(words, [0x11, 0x5566_7788, 0x33, 0x33]);
}

/// A draw writing through a descriptor that covers a buffer an earlier draw wrote on the device,
/// and more, works on one buffer holding both: it reads what the earlier draw wrote.
#[test]
fn a_write_over_a_held_buffer_and_past_it_reads_what_that_buffer_holds() {
    use switch_shader::testing::block;
    let iadd_c0 = |dst: u64, word: u64, cin: u64, cout: u64| {
        0x4c10u64 << 48 | cout << 47 | cin << 43 | word << 20 | PT | RZ << 8 | dst
    };
    let stg = |byte: u64, base: u64, src: u64| {
        0xeed8u64 << 48 | 4 << 48 | byte << 20 | PT | base << 8 | src
    };
    let ldg = |byte: u64, base: u64, dst: u64| {
        0xeed0u64 << 48 | 4 << 48 | byte << 20 | PT | base << 8 | dst
    };
    let program = |body: &[u64]| -> Vec<u8> {
        let mut words = body.to_vec();
        words.extend([mov32i(3, 0x3f80_0000), 0xe300_0000_0007_000f]);
        let split = |w: u64| (w as u32, (w >> 32) as u32);
        let nop = (0x00070f00, 0x50b00000);
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect()
    };
    // Through the 8-byte descriptor at `c0[0x120]`, two words into the buffer.
    let inner = program(&[
        iadd_c0(12, 0x120 / 4, 0, 1),
        iadd_c0(13, 0x124 / 4, 1, 0),
        mov32i(2, 0xaaaa_0001),
        stg(0, 12, 2),
    ]);
    // Through the sizeless one at `c0[0x110]`, running from the buffer's start to the
    // mapping's end: the third word into the second.
    let outer = program(&[
        iadd_c0(10, 0x110 / 4, 0, 1),
        iadd_c0(11, 0x114 / 4, 1, 0),
        ldg(8, 10, 4),
        stg(4, 10, 4),
    ]);
    const OUTER_AT: u32 = 0x2800;
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(inner.clone());
        h.triangle([0.0; 4]);
        bind_global(&mut h, &[0x11, 0x22, 0x33, 0x44]);
        let (constants, buffer) = (h.base + 0x1500, h.base + 0x1a00);
        let inside = buffer + 8;
        let outer_at = h.base + u64::from(OUTER_AT);
        let mut ctx = h.ctx();
        for (at, word) in [
            (0x118, 0),
            (0x120, inside as u32),
            (0x124, (inside >> 32) as u32),
            (0x128, 8),
        ] {
            ctx.write_u32(constants + at, word).unwrap();
        }
        for (i, word) in outer.as_chunks::<4>().0.iter().enumerate() {
            ctx.write_u32(outer_at + i as u64 * 4, u32::from_le_bytes(*word))
                .unwrap();
        }
        h.draw_with(renderer).expect("the inner draw");
        // SetProgram[Fragment]'s offset, at the outer program.
        h.engine.regs.set(0x800 + 5 * 0x10 + 1, OUTER_AT);
        h.draw_with(renderer).expect("the outer draw");
        h.flush_with(renderer);
        (0..4u64)
            .map(|word| h.vmm.read_u32(&h.mem, buffer + word * 4).unwrap())
            .collect::<Vec<u32>>()
    };
    let want = build(&mut Software);
    assert_eq!(
        want,
        [0x11, 0xaaaa_0001, 0xaaaa_0001, 0x44],
        "the rasterizer's words"
    );
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "a draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want);
}

/// Global stores of every size, and narrow loads read back through them, land the words the
/// rasterizer leaves, including a 16-bit store straddling two words.
#[test]
fn global_stores_and_narrow_loads_leave_the_same_words_on_both_renderers() {
    use switch_shader::isa::{self, MemSize};
    use switch_shader::Op;
    let stg = |size: u64, byte: u64, src: u64| {
        0xeed8u64 << 48 | size << 48 | byte << 20 | PT | 10 << 8 | src
    };
    let ldg = |size: u64, byte: u64, dst: u64| {
        0xeed0u64 << 48 | size << 48 | byte << 20 | PT | 10 << 8 | dst
    };
    let (u8_, s8, u16_, s16, b32, b64) = (0, 1, 2, 3, 4, 5);
    assert_eq!(
        isa::decode(stg(u16_, 7, 2)).op,
        Op::Stg {
            addr: 10,
            offset: 7,
            src: 2,
            size: MemSize::U16
        }
    );
    assert_eq!(
        isa::decode(ldg(s16, 7, 4)).op,
        Op::Ldg {
            dst: 4,
            addr: 10,
            offset: 7,
            size: MemSize::S16
        }
    );
    let mut initial = vec![0u32; 12];
    initial[1] = 0x0102_0304;
    initial[2] = 0xffff_ffff;
    initial[3] = 0xffff_ffff;
    initial[6] = 0xaaaa_aaaa;
    initial[7] = 0xbbbb_bbbb;
    initial[8] = 0x8081_7f00;
    initial[9] = 0xab;
    let stored = global_words_after_both(
        &[
            mov32i(2, 0x1122_3344),
            stg(b32, 0, 2),
            mov32i(2, 0xaa),
            stg(u8_, 4 + 1, 2),
            mov32i(2, 0xbeef),
            stg(u16_, 8 + 3, 2),
            mov32i(2, 0xa0a0_a0a0),
            mov32i(3, 0xb0b0_b0b0),
            stg(b64, 16, 2),
            mov32i(2, 0x1122_3344),
            stg(b32, 6 * 4 + 2, 2),
        ],
        &initial,
        0,
    );
    assert_eq!(stored[0], 0x1122_3344, "b32");
    assert_eq!(stored[1], 0x0102_aa04, "u8 beside its neighbours");
    assert_eq!(stored[2], 0xefff_ffff, "u16 straddling, low byte");
    assert_eq!(stored[3], 0xffff_ffbe, "u16 straddling, high byte");
    assert_eq!(stored[4..6], [0xa0a0_a0a0, 0xb0b0_b0b0], "b64");
    assert_eq!(
        stored[6..8],
        [0x3344_aaaa, 0xbbbb_1122],
        "b32 off the word boundary"
    );

    let loaded = global_words_after_both(
        &[
            ldg(s8, 8 * 4 + 2, 4),
            stg(b32, 0, 4),
            ldg(u16_, 8 * 4 + 3, 4),
            stg(b32, 4, 4),
            ldg(s16, 8 * 4 + 3, 4),
            stg(b32, 8, 4),
            ldg(u8_, 8 * 4 + 1, 4),
            stg(b32, 12, 4),
        ],
        &initial,
        0,
    );
    assert_eq!(loaded[0], 0xffff_ff81, "s8");
    assert_eq!(loaded[1], 0xab80, "u16 straddling");
    assert_eq!(loaded[2], 0xffff_ab80, "s16 straddling");
    assert_eq!(loaded[3], 0x7f, "u8");
}

/// A byte store through a descriptor sized under a word runs on the device and leaves the
/// rest of its word alone.
#[test]
fn a_byte_store_to_a_one_byte_buffer_runs_on_the_device() {
    let stg_u8 = 0xeed8u64 << 48 | PT | 10 << 8 | 2;
    let stored =
        global_words_after_both(&[mov32i(2, 0xaa), stg_u8], &[0x1111_1111, 0x2222_2222], 1);
    assert_eq!(stored, [0x1111_11aa, 0x2222_2222]);
}

/// The register form of `iadd3` adds the same halves and shifts the same sums on both renderers.
#[test]
fn iadd3_half_selects_and_shifts_give_the_same_words_on_both_renderers() {
    use switch_shader::isa::{self, Iadd3Shift};
    use switch_shader::Op;
    let (all, lower, upper) = (0, 1, 2);
    let (none, right, left) = (0, 1, 2);
    let iadd3 = |dst: u64, [a, b, c]: [u64; 3], halves: [u64; 3], shift: u64, aneg: u64| {
        0x5cc0u64 << 48
            | aneg << 51
            | c << 39
            | shift << 37
            | halves[0] << 35
            | halves[1] << 33
            | halves[2] << 31
            | b << 20
            | PT
            | a << 8
            | dst
    };
    let stg = |word: u64, src: u64| 0xeedcu64 << 48 | (word * 4) << 20 | PT | 10 << 8 | src;
    assert!(matches!(
        isa::decode(iadd3(5, [2, 3, 4], [all; 3], right, 0)).op,
        Op::Iadd3 {
            shift: Iadd3Shift::Right,
            ..
        }
    ));
    let words = global_words_after_both(
        &[
            mov32i(2, 0xffff_0001),
            mov32i(3, 0x0001_8000),
            mov32i(4, 0x1234_5678),
            iadd3(5, [2, 3, 4], [all; 3], right, 0),
            stg(0, 5),
            iadd3(5, [2, 3, 4], [all; 3], left, 0),
            stg(1, 5),
            iadd3(5, [2, 3, 4], [upper, lower, upper], none, 0),
            stg(2, 5),
            iadd3(5, [2, 3, 4], [lower; 3], right, 1),
            stg(3, 5),
            iadd3(5, [4, 3, 2], [all; 3], right, 0),
            stg(4, 5),
        ],
        &[0; 5],
        0,
    );
    assert_eq!(
        words,
        [
            0x1_0000 + 0x1234_5678,
            0x8001_0000 + 0x1234_5678,
            0xffff + 0x8000 + 0x1234,
            0x1_0000 + 0x5678,
            0x1235u32.wrapping_add(0xffff_0001),
        ]
    );
}

/// A shader reading its quad neighbour's register reads the same on both renderers,
/// with native quad operations and with the browser's `QUAD_SWAP`.
#[test]
fn a_shuffling_fragment_shader_reads_the_same_neighbour_the_rasterizer_reads() {
    for web_limits in [false, true] {
        agrees_shading(
            || Harness::with_fragment_shader(testing::derivative_fragment_shader()),
            move |gpu| gpu.set_web_limits(web_limits),
            |h| {
                h.depth_target(0x0207);
                // Red ramps across the target, so neighbours differ by a sixteenth.
                h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
                h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
                h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            },
        );
    }
}

/// A `vote` counts the quad's four lanes on both renderers, ballot bits in lane order.
#[test]
fn a_quad_vote_gives_the_same_verdicts_and_ballot_on_both_renderers() {
    use switch_shader::isa::{self, ICmp, VoteMode};
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    // `@guard mov32i`.
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    // isetp.<cmp>.u32 p<p0>, pt, r<a>, r<b>
    let isetp = |p0: u64, cmp: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | cmp << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    // vote.<mode> r<dst>, p<pred>, p0
    let vote = |mode: u64, pred: u64, dst: u64| (0x50d8u64 | mode) << 48 | pred << 45 | dst;
    const LT: u64 = 1;
    const EQ: u64 = 2;
    assert!(matches!(
        isa::decode(isetp(0, LT, 0, 5)).op,
        Op::Isetp {
            cmp: ICmp::Lt,
            p0: 0,
            ..
        }
    ));
    assert!(matches!(
        isa::decode(isetp(3, EQ, 4, 6)).op,
        Op::Isetp {
            cmp: ICmp::Eq,
            p0: 3,
            ..
        }
    ));
    assert!(matches!(
        isa::decode(vote(1, 1, 4)).op,
        Op::Vote {
            mode: VoteMode::Any,
            pred: 1,
            dst: 4,
            ..
        }
    ));
    const ONE: u32 = 0x3f80_0000;
    // `vColor.r`, a ramp across the target, as `derivative_fragment_shader` reads it.
    let words = [
        0xe003ff87_cff7ff00u64,
        0x5080_0000_0047_0003,
        0xe043ff88_0037ff00,
        mov32i(5, 0x3f00_0000),
        isetp(0, LT, 0, 5),
        vote(1, 1, 4),
        vote(0, 2, RZ),
        mov32i(6, 5),
        isetp(3, EQ, 4, 6),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, ONE),
        mov32i_if(1, 0, ONE),
        mov32i_if(2, 1, ONE),
        mov32i_if(3, 2, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    };
    for web_limits in [false, true] {
        agrees_shading(
            || Harness::with_fragment_shader(shader()),
            move |gpu| gpu.set_web_limits(web_limits),
            set_up,
        );
    }
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let seen: std::collections::BTreeSet<u32> = h.target().into_iter().collect();
    assert!(
        seen.len() >= 3,
        "quads that agree and quads that split both occur: {seen:x?}"
    );
}

/// A fragment's lane id and lane masks name its place in its quad on both renderers, as its
/// shuffles and votes do.
#[test]
fn a_fragments_lane_registers_name_its_place_in_its_quad_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    let s2r = |dst: u64, sr: u64| 0xf0c8u64 << 48 | sr << 20 | PT | dst;
    // isetp.eq.u32 p<p0>, pt, r<a>, r<b>, p<src>
    let isetp_eq = |p0: u64, a: u64, b: u64, src: u64| {
        0x5b60u64 << 48 | 2 << 49 | src << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    assert!(matches!(
        isa::decode(s2r(4, 0x39)).op,
        Op::S2r { dst: 4, sr: 0x39 }
    ));
    const ONE: u32 = 0x3f80_0000;
    let words = [
        s2r(4, 0x39),
        s2r(5, 0x38),
        s2r(6, 0x3A),
        s2r(7, 0x00),
        s2r(8, 0x3C),
        mov32i(11, 2),
        mov32i(12, 7),
        mov32i(14, 0xffff_fff8),
        isetp_eq(0, 4, RZ, 7),
        isetp_eq(1, 5, 11, 7),
        isetp_eq(2, 6, 12, 7),
        isetp_eq(2, 7, 11, 2),
        isetp_eq(3, 8, 14, 7),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, 0),
        mov32i_if(0, 0, ONE),
        mov32i_if(1, 1, ONE),
        mov32i_if(2, 2, ONE),
        mov32i_if(3, 3, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    };
    for web_limits in [false, true] {
        agrees_shading(
            || Harness::with_fragment_shader(shader()),
            move |gpu| gpu.set_web_limits(web_limits),
            set_up,
        );
    }
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let lanes = [0x0000_00ff, 0x0000_ff00, 0x00ff_0000, 0xff00_0000];
    let mut by_place = std::collections::BTreeMap::new();
    for (i, &pixel) in h.target().iter().enumerate() {
        if pixel == 0 {
            continue;
        }
        let (x, y) = (
            i as u32 % testing::TARGET_WIDTH,
            i as u32 / testing::TARGET_WIDTH,
        );
        assert!(lanes.contains(&pixel), "pixel ({x}, {y}) is {pixel:#010x}");
        let seen = *by_place.entry((x & 1, y & 1)).or_insert(pixel);
        assert_eq!(seen, pixel, "pixel ({x}, {y}) differs from its quad place");
    }
    let named: std::collections::BTreeSet<u32> = by_place.values().copied().collect();
    assert_eq!(
        named.len(),
        4,
        "every lane names itself once: {by_place:x?}"
    );
}

/// `a[0x3fc]` tells a fragment which way its triangle faces, the same on both renderers.
#[test]
fn a_fragment_reads_its_facing_the_same_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    // ipa.pass r<dst>, a[0x3fc]
    let ipa_facing = |dst: u64| 0xe000_0000_0000_ff00 | 0x3fc << 28 | 0xff << 20 | PT | dst;
    let isetp_eq = |p0: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | 2 << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    assert!(matches!(
        isa::decode(ipa_facing(4)).op,
        Op::Ipa {
            dst: 4,
            offset: 0x3fc,
            mul: None,
            ..
        }
    ));
    const ONE: u32 = 0x3f80_0000;
    let words = [
        ipa_facing(4),
        mov32i(5, u32::MAX),
        isetp_eq(0, 4, 5),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, ONE),
        mov32i_if(0, 0, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let corners = [
        [-1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [-1.0, -1.0, 0.0, 1.0],
    ];
    let winding = |order: [usize; 3]| {
        move |h: &mut Harness| {
            for (slot, &corner) in order.iter().enumerate() {
                h.write_vertex(slot as u32, corners[corner], [0.0, 0.0, 0.0, 1.0]);
            }
        }
    };
    let mut reds = Vec::new();
    for order in [[0, 1, 2], [0, 2, 1]] {
        for web_limits in [false, true] {
            agrees_shading(
                || Harness::with_fragment_shader(shader()),
                move |gpu| gpu.set_web_limits(web_limits),
                winding(order),
            );
        }
        let mut h = Harness::with_fragment_shader(shader());
        winding(order)(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let covered: std::collections::BTreeSet<u32> =
            h.target().into_iter().filter(|&p| p != 0).collect();
        assert_eq!(covered.len(), 1, "one facing per triangle: {covered:x?}");
        reds.push(covered.into_iter().next().unwrap() & 0xff);
    }
    reds.sort_unstable();
    assert_eq!(reds, [0, 0xff], "the two windings face opposite ways");
}

/// `p2r` and `cset` read predicates and flags the same way on both renderers.
#[test]
fn p2r_and_cset_give_the_same_words_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    let isetp_eq = |p0: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | 2 << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    // r2p[.cc] pr, r<src>, imm
    let r2p =
        |src: u64, mask: u64, cc: u64| 0x38f0u64 << 48 | cc << 40 | mask << 20 | PT | src << 8;
    // p2r[.cc] r<dst>, r<src>, imm, byte
    let p2r = |dst: u64, src: u64, mask: u64, cc: u64, byte: u64| {
        0x38e8u64 << 48 | byte << 41 | cc << 40 | mask << 20 | PT | src << 8 | dst
    };
    // cset[.bf].<test>.and r<dst>, cc, pt
    let cset =
        |dst: u64, test: u64, bf: u64| 0x5098u64 << 48 | bf << 44 | 7 << 39 | PT | test << 8 | dst;
    assert!(matches!(
        isa::decode(p2r(4, 1, 0x7f, 0, 1)).op,
        Op::P2r { .. }
    ));
    assert!(matches!(isa::decode(cset(5, 10, 1)).op, Op::Cset { .. }));
    const ONE: u32 = 0x3f80_0000;
    let words = [
        mov32i(1, u32::MAX),
        mov32i(2, 0b101),
        mov32i(3, 1),
        r2p(2, 0x7f, 0),
        p2r(4, 1, 0x7f, 0, 1),
        r2p(3, 0xf, 1),
        cset(5, 10, 1),
        cset(6, 5, 0),
        p2r(7, RZ, 0xf, 1, 0),
        mov32i(8, 0xffff_85ff),
        mov32i(9, ONE),
        isetp_eq(0, 4, 8),
        isetp_eq(1, 5, 9),
        isetp_eq(2, 6, RZ),
        isetp_eq(3, 7, 3),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, 0),
        mov32i_if(0, 0, ONE),
        mov32i_if(1, 1, ONE),
        mov32i_if(2, 2, ONE),
        mov32i_if(3, 3, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    };
    for web_limits in [false, true] {
        agrees_shading(
            || Harness::with_fragment_shader(shader()),
            move |gpu| gpu.set_web_limits(web_limits),
            set_up,
        );
    }
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let covered: Vec<u32> = h.target().into_iter().filter(|&p| p != 0).collect();
    assert!(!covered.is_empty(), "the triangle covers pixels");
    assert!(
        covered.iter().all(|&p| p == 0xffff_ffff),
        "every word came out as expected: {covered:x?}"
    );
}

/// `vmad` and `vsetp` pick, extend and compare bytes and halves the same way on both renderers.
#[test]
fn video_ops_give_the_same_words_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    // Eden's three bits from 36 (a) or 28 (b): the selector's low bit, then the width.
    const BYTE0: u64 = 0b000;
    const BYTE2: u64 = 0b010;
    const BYTE3: u64 = 0b011;
    const SHORT0: u64 = 0b100;
    const SHORT1: u64 = 0b101;
    const WORD: u64 = 0b110;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    let isetp_eq = |p0: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | 2 << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    // vmad r<dst>, r<a>.<am>, (r<b>.<bm> | imm), r<c>, with the signs as two bits.
    let vmad = |dst: u64, a: u64, am: u64, b: Result<u64, u64>, bm: u64, c: u64, signs: u64| {
        let b = match b {
            Ok(reg) => 1 << 50 | bm << 28 | reg << 20,
            Err(imm) => imm << 20,
        };
        0x5fu64 << 56 | signs << 48 | c << 39 | am << 36 | b | PT | a << 8 | dst
    };
    // vsetp.<cmp>.and p<pa>, p<pb>, r<a>.<am>, (r<b>.<bm> | imm), p<src>
    let vsetp = |pa: u64,
                 pb: u64,
                 a: u64,
                 am: u64,
                 b: Result<u64, u64>,
                 bm: u64,
                 cmp: u64,
                 src: u64,
                 signs: u64| {
        let b = match b {
            Ok(reg) => 1 << 50 | bm << 28 | reg << 20,
            Err(imm) => imm << 20,
        };
        0x50f0u64 << 48
            | signs << 48
            | cmp << 43
            | src << 39
            | am << 36
            | b
            | PT
            | a << 8
            | pa << 3
            | pb
    };
    let (lt, ge) = (1, 18);
    let words = [
        mov32i(1, 0x80ff_7f81),
        mov32i(2, 0xfffe_0003),
        // (-1) * (-2) + 0xfffe0003
        vmad(4, 1, BYTE2, Ok(2), SHORT1, 2, 0b11),
        // 0x81 * 0x1234 + 0xfffe0003, wrapping
        vmad(5, 1, BYTE0, Err(0x1234), 0, 2, 0b00),
        // 0x80ff7f81 * -5 + 0xfffe0003, wrapping
        vmad(6, 1, WORD, Err(0xfffb), 0, 2, 0b10),
        mov32i(8, 0xfffe_0005),
        mov32i(9, 0x0007_2c37),
        mov32i(10, 0x7b00_827e),
        isetp_eq(0, 4, 8),
        isetp_eq(1, 5, 9),
        isetp_eq(2, 6, 10),
        // -128 < 3, signed as b is
        vsetp(0, 7, 1, BYTE3, Ok(2), SHORT0, lt, 0, 0b11),
        // 0xffffff80 < 3 unsigned is false; the second result is its negation
        vsetp(7, 1, 1, BYTE3, Ok(2), SHORT0, lt, 1, 0b01),
        // 0xfffe >= 0x1034, whose bits 8 and 9, the selector, are clear
        vsetp(2, 7, 2, SHORT1, Err(0x1034), 0, ge, 2, 0b00),
        // -128 < 0: selector 1 of the immediate is past its 16 bits; selector 0 is -768
        vsetp(3, 7, 1, BYTE3, Err(0xfd00), 0, lt, 7, 0b11),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, 0),
        mov32i_if(0, 0, 0x3f80_0000),
        mov32i_if(1, 1, 0x3f80_0000),
        mov32i_if(2, 2, 0x3f80_0000),
        mov32i_if(3, 3, 0x3f80_0000),
        0xe300_0000_0007_000f, // exit
    ];
    for (at, word) in [(2, words[2]), (11, words[11]), (14, words[14])] {
        assert!(
            matches!(isa::decode(word).op, Op::Vmad { .. } | Op::Vsetp { .. }),
            "word {at} is {:?}",
            isa::decode(word).op
        );
    }
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    };
    agrees_shading(|| Harness::with_fragment_shader(shader()), |_| {}, set_up);
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let covered: Vec<u32> = h.target().into_iter().filter(|&p| p != 0).collect();
    assert!(!covered.is_empty(), "the triangle covers pixels");
    assert!(
        covered.iter().all(|&p| p == 0xffff_ffff),
        "every word came out as expected: {covered:x?}"
    );
}

/// A funnel shift keeps the same word, clamps and fills the same way on both renderers.
#[test]
fn a_funnel_shift_gives_the_same_words_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const RZ: u64 = 0xff;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    let isetp_eq = |p0: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | 2 << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    // shf.l.w.u32 dst, lo, r<shift>, hi
    let shf_l_wrap = |dst: u64, lo: u64, shift: u64, hi: u64| {
        0x5bf8u64 << 48 | 1 << 50 | hi << 39 | shift << 20 | PT | lo << 8 | dst
    };
    // shf.<dir>.<max> dst, lo, imm, hi
    let shf_imm = |opcode: u64, max: u64, dst: u64, lo: u64, imm: u64, hi: u64| {
        opcode << 48 | hi << 39 | max << 37 | imm << 20 | PT | lo << 8 | dst
    };
    assert!(matches!(
        isa::decode(shf_imm(0x38f8, 3, 7, RZ, 36, 6)).op,
        Op::Shf { left: false, .. }
    ));
    const ONE: u32 = 0x3f80_0000;
    let words = [
        mov32i(1, 0xabc),
        mov32i(2, 1),
        mov32i(3, 5),
        mov32i(6, 0x8000_0000),
        shf_l_wrap(4, RZ, 3, 2),
        shf_imm(0x36f8, 0, 5, 1, 40, RZ),
        shf_imm(0x38f8, 3, 7, RZ, 36, 6),
        shf_imm(0x38f8, 2, 8, RZ, 36, 6),
        mov32i(9, 0x20),
        mov32i(10, 0xf800_0000),
        mov32i(11, 0x0800_0000),
        isetp_eq(0, 4, 9),
        isetp_eq(1, 5, 1),
        isetp_eq(2, 7, 10),
        isetp_eq(3, 8, 11),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, 0),
        mov32i_if(0, 0, ONE),
        mov32i_if(1, 1, ONE),
        mov32i_if(2, 2, ONE),
        mov32i_if(3, 3, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| {
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    };
    for web_limits in [false, true] {
        agrees_shading(
            || Harness::with_fragment_shader(shader()),
            move |gpu| gpu.set_web_limits(web_limits),
            set_up,
        );
    }
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let covered: Vec<u32> = h.target().into_iter().filter(|&p| p != 0).collect();
    assert!(!covered.is_empty(), "the triangle covers pixels");
    assert!(
        covered.iter().all(|&p| p == 0xffff_ffff),
        "every shift gave its word: {covered:x?}"
    );
}

/// `bfe.brev` reverses the source before extracting, the same on both renderers.
#[test]
fn a_reversing_bit_field_extract_gives_the_same_word_on_both_renderers() {
    use switch_shader::isa;
    use switch_shader::testing::block;
    use switch_shader::Op;
    const PT: u64 = 7 << 16;
    const ONE: u32 = 0x3f80_0000;
    let mov32i = |dst: u64, imm: u32| 0x0100_0000_0000_0000 | (u64::from(imm) << 20) | PT | dst;
    let mov32i_if = |guard: u64, dst: u64, imm: u32| {
        0x0100_0000_0000_0000 | (u64::from(imm) << 20) | guard << 16 | dst
    };
    // bfe.brev r<dst>, r<a>, 32 << 8 (the whole word from bit 0)
    let bfe_brev = |dst: u64, a: u64| 0x3800u64 << 48 | 1 << 40 | 0x2000 << 20 | PT | a << 8 | dst;
    let isetp_eq = |p0: u64, a: u64, b: u64| {
        0x5b60u64 << 48 | 2 << 49 | 7 << 39 | b << 20 | PT | a << 8 | p0 << 3 | 7
    };
    assert!(matches!(
        isa::decode(bfe_brev(5, 4)).op,
        Op::Bfe {
            dst: 5,
            a: 4,
            brev: true,
            signed: false,
            ..
        }
    ));
    let words = [
        mov32i(4, 1),
        mov32i(6, 0x8000_0000),
        bfe_brev(5, 4),
        isetp_eq(0, 5, 6),
        mov32i(0, 0),
        mov32i(1, 0),
        mov32i(2, 0),
        mov32i(3, ONE),
        mov32i_if(0, 0, ONE),
        0xe300_0000_0007_000f, // exit
    ];
    let split = |w: u64| (w as u32, (w >> 32) as u32);
    let nop = (0x00070f00, 0x50b00000);
    let shader = move || {
        words
            .chunks(3)
            .flat_map(|slots| {
                let slot = |i: usize| slots.get(i).map_or(nop, |&w| split(w));
                block((0xffe1ffef, 0x001f8000), slot(0), slot(1), slot(2))
            })
            .collect::<Vec<u8>>()
    };
    let set_up = |h: &mut Harness| h.triangle([0.0; 4]);
    agrees_shading(
        move || Harness::with_fragment_shader(shader()),
        |_| {},
        set_up,
    );
    let mut h = Harness::with_fragment_shader(shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xff00_00ff, "bit 0 became bit 31");
}

/// A `tld4` gathers the same four texels in the same order on both renderers.
#[test]
fn a_gather_reads_the_texels_the_rasterizer_reads() {
    for component in [0, 1] {
        let set_up = |h: &mut Harness| {
            h.bindless_texture();
            // `TexCbIndex`: the bank the bindless fixture writes its handle into.
            h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        };
        let new = move || {
            Harness::with_fragment_shader(switch_shader::testing::gather_fragment_shader(component))
        };

        // The reference must be the image's channel, or two empty renders would agree.
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let channel = |texel: u32| (texel >> (8 * component)) & 0xff;
        let size = testing::BINDLESS_TEXTURE_SIZE;
        let values: Vec<u32> = (0..size * size)
            .map(|i| channel(testing::bindless_texel(i % size, i / size)))
            .collect();
        let drawn: Vec<u32> = h.target().into_iter().filter(|&c| c != 0).collect();
        assert!(
            !drawn.is_empty(),
            "component {component}: nothing was drawn"
        );
        for pixel in &drawn {
            for byte in pixel.to_le_bytes() {
                assert!(
                    values.contains(&u32::from(byte)),
                    "component {component}: {pixel:#010x} holds {byte:#x}, no texel's value"
                );
            }
        }

        agrees_shading(new, |_| {}, set_up);
    }
}

/// A `tld4.aoffi` whose offset sits in a register moves the gather by the same texels on both
/// renderers.
#[test]
fn a_register_gather_offset_reads_the_texels_the_rasterizer_reads() {
    let set_up = |h: &mut Harness| {
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    };
    for component in [0, 1] {
        let plain = {
            let mut h = Harness::with_fragment_shader(
                switch_shader::testing::gather_fragment_shader(component),
            );
            set_up(&mut h);
            h.draw_with(&mut Software).expect("the draw");
            h.target()
        };
        let new = move || {
            Harness::with_fragment_shader(switch_shader::testing::gather_offset_fragment_shader(
                component,
            ))
        };
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        assert_ne!(
            h.target(),
            plain,
            "component {component}: the offset moved nothing"
        );

        agrees_shading(new, |_| {}, set_up);
    }
}

/// The bindless fixture's triangle with `corners` as the colour attribute each vertex carries.
fn colour_triangle(h: &mut Harness, corners: [[f32; 4]; 3]) {
    h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
    h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], corners[0]);
    h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], corners[1]);
    h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], corners[2]);
}

/// `tlds` forms with integer coordinates: a plain fetch, one moved by an offset register, an array
/// layer, a volume slice and a fetch outside the image read what the rasterizer reads.
#[test]
fn a_tlds_fetches_the_texel_the_rasterizer_fetches() {
    use testing::{bindless_texel, tlds_fragment_shader};
    type SetUp = fn(&mut Harness);
    type Form<'a> = (&'a str, u64, &'a [(u8, u32)], SetUp, u32);
    // The packed offset `0xe1` is +1 in x and -2 in y; a layer sits in its register's low half.
    let forms: [Form; 5] = [
        (
            "plain",
            2,
            &[(4, 3), (6, 5)],
            Harness::bindless_texture,
            bindless_texel(3, 5),
        ),
        (
            "offset",
            4,
            &[(4, 2), (5, 6), (6, 0xe1)],
            Harness::bindless_texture,
            bindless_texel(3, 4),
        ),
        (
            "array layer",
            8,
            &[(4, 0xabcd_0002), (6, 4), (7, 1)],
            Harness::bindless_array_texture,
            bindless_texel(6, 1),
        ),
        (
            "volume slice",
            7,
            &[(4, 1), (5, 2), (6, 2)],
            Harness::bindless_volume_texture,
            bindless_texel(3, 2),
        ),
        (
            "outside the image",
            4,
            &[(4, 0), (5, 3), (6, 0xf)],
            Harness::bindless_texture,
            0,
        ),
    ];
    for (name, encoding, set, image, texel) in forms {
        let set_up = move |h: &mut Harness| {
            image(h);
            colour_triangle(h, [[0.0; 4]; 3]);
        };
        let new = || Harness::with_fragment_shader(tlds_fragment_shader(encoding, set));
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let drawn: std::collections::BTreeSet<u32> = h.target().into_iter().collect();
        let want: std::collections::BTreeSet<u32> = [0, texel].into();
        assert_eq!(drawn, want, "{name}: the texel the registers name");

        agrees_shading(new, |_| {}, set_up);
    }
}

/// A `tlds` naming its level in a register reads that level, as a depth pyramid does, on both
/// renderers; a level past the chain reads zero.
#[test]
fn a_tlds_fetches_the_level_its_register_names() {
    use testing::{bindless_texel, tlds_fragment_shader};
    let set_up = |h: &mut Harness| {
        h.bindless_mipmapped_texture();
        colour_triangle(h, [[0.0; 4]; 3]);
    };
    for (level, texel) in [(0, bindless_texel(2, 3)), (1, bindless_texel(5, 4)), (2, 0)] {
        // Encoding 5: x and y from r4 and r5, the level from r6.
        let set = [(4, 2), (5, 3), (6, level)];
        let new = move || Harness::with_fragment_shader(tlds_fragment_shader(5, &set));
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let drawn: std::collections::BTreeSet<u32> = h.target().into_iter().collect();
        let want: std::collections::BTreeSet<u32> = [0, texel].into();
        assert_eq!(drawn, want, "level {level}: the texel the registers name");

        agrees_shading(new, |_| {}, set_up);
    }
}

/// `tld`, the general texel fetch, reads what the rasterizer reads in each form `tlds` has: a plain
/// fetch, an offset one, an array layer, a volume slice, a fetch outside the image and a level.
#[test]
fn a_tld_fetches_the_texel_the_rasterizer_fetches() {
    use testing::{bindless_texel, tld_fragment_shader};
    type SetUp = fn(&mut Harness);
    type Form<'a> = (&'a str, u64, &'a [(u8, u32)], SetUp, u32);
    const TWO_D: u64 = 2 << 28;
    const AOFFI: u64 = 1 << 35;
    const LOD: u64 = 1 << 55;
    // The packed offset `0xe1` is +1 in x and -2 in y; a layer sits in its register's low half.
    let forms: [Form; 7] = [
        (
            "plain",
            TWO_D,
            &[(4, 3), (5, 5)],
            Harness::bindless_texture,
            bindless_texel(3, 5),
        ),
        (
            "offset",
            TWO_D | AOFFI,
            &[(4, 2), (5, 6), (6, 0xe1)],
            Harness::bindless_texture,
            bindless_texel(3, 4),
        ),
        (
            "array layer",
            3 << 28,
            &[(4, 0xabcd_0002), (5, 4), (6, 1)],
            Harness::bindless_array_texture,
            bindless_texel(6, 1),
        ),
        (
            "volume slice",
            4 << 28,
            &[(4, 1), (5, 2), (6, 2)],
            Harness::bindless_volume_texture,
            bindless_texel(3, 2),
        ),
        (
            "outside the image",
            TWO_D | AOFFI,
            &[(4, 0), (5, 3), (6, 0xf)],
            Harness::bindless_texture,
            0,
        ),
        (
            "level 1",
            TWO_D | LOD,
            &[(4, 2), (5, 3), (6, 1)],
            Harness::bindless_mipmapped_texture,
            bindless_texel(5, 4),
        ),
        (
            "past the levels",
            TWO_D | LOD,
            &[(4, 2), (5, 3), (6, 2)],
            Harness::bindless_mipmapped_texture,
            0,
        ),
    ];
    for (name, form, set, image, texel) in forms {
        let set_up = move |h: &mut Harness| {
            image(h);
            colour_triangle(h, [[0.0; 4]; 3]);
        };
        let new = || Harness::with_fragment_shader(tld_fragment_shader(form, set));
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let drawn: std::collections::BTreeSet<u32> = h.target().into_iter().collect();
        let want: std::collections::BTreeSet<u32> = [0, texel].into();
        assert_eq!(drawn, want, "{name}: the texel the registers name");

        agrees_shading(new, |_| {}, set_up);
    }
}

/// `txq.b` reports the same size on both renderers for the texture its handle register names,
/// at the level its next register names. The shader draws `1 / size` so the size shows.
#[test]
fn a_bindless_size_query_reports_the_size_the_rasterizer_reports() {
    type SetUp = fn(&mut Harness);
    // i2f.f32.u32 and mufu.rcp of r0 and r1, the width and height.
    let i2f =
        |reg: u64| testing::encode(0x5cb8, &[(0, 8, reg), (20, 8, reg), (8, 2, 2), (10, 2, 2)]);
    let rcp = |reg: u64| 0x5080_0000_0047_0000 | reg << 8 | reg;
    let ops = [
        0xef94_0030_0107_ff04, // ld b32 $r4 c3[0x10], the handle
        0xdf50_0081_8047_0400, // txq.b $r0 $r4 dimension 0x3
        i2f(0),
        i2f(1),
        rcp(0),
        rcp(1),
    ];
    let levels: [(u32, SetUp, u32); 2] = [
        (0, Harness::bindless_texture, 0xff00_2020),
        (1, Harness::bindless_mipmapped_texture, 0xff00_4040),
    ];
    for (level, image, colour) in levels {
        let set_up = move |h: &mut Harness| {
            image(h);
            colour_triangle(h, [[0.0; 4]; 3]);
        };
        let set = [(5, level), (2, 0), (3, 1.0f32.to_bits())];
        let new = || Harness::with_fragment_shader(testing::alu_fragment_shader(&set, &ops));
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let drawn: std::collections::BTreeSet<u32> = h.target().into_iter().collect();
        assert_eq!(drawn, [0, colour].into(), "level {level}");

        agrees_shading(new, |_| {}, set_up);
    }
}

/// `tld4` forms beyond the plain gather: a shadow gather, a gather with an offset per texel and a
/// cube gather read what the rasterizer reads.
#[test]
fn the_other_gather_forms_read_the_texels_the_rasterizer_reads() {
    // Texture coordinates over the image, and a direction `(x, y, 1)` that stays in the +z
    // face, clear of its edges and of the 0.125 steps where a footprint changes texel.
    const UV: [[f32; 4]; 3] = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ];
    const DIRECTION: [[f32; 4]; 3] = [
        [-0.43, -0.43, 1.0, 1.0],
        [0.43, -0.43, 1.0, 1.0],
        [-0.43, 0.43, 1.0, 1.0],
    ];
    // Directions `(x, y, 1)` whose gather footprint runs over the +z face's left and right edges
    // onto -x and +x, short of a corner.
    const SEAM: [[f32; 4]; 3] = [
        [-0.95, -0.43, 1.0, 1.0],
        [0.95, -0.43, 1.0, 1.0],
        [-0.95, 0.43, 1.0, 1.0],
    ];
    type Shader = fn() -> Vec<u8>;
    type SetUp = fn(&mut Harness);
    let forms: [(&str, Shader, SetUp, Option<Shader>); 7] = [
        (
            "shadow gather",
            switch_shader::testing::gather_compare_fragment_shader,
            |h| {
                h.bindless_depth_texture();
                colour_triangle(h, UV);
            },
            None,
        ),
        (
            "per-texel offsets",
            || switch_shader::testing::gather_ptp_fragment_shader(1),
            |h| {
                h.bindless_texture();
                colour_triangle(h, UV);
            },
            Some(|| switch_shader::testing::gather_fragment_shader(1)),
        ),
        (
            "cube shadow gather",
            switch_shader::testing::gather_cube_compare_fragment_shader,
            |h| {
                h.bindless_depth_cube_texture();
                colour_triangle(h, DIRECTION);
            },
            None,
        ),
        (
            "cube gather",
            || switch_shader::testing::gather_cube_fragment_shader(2),
            |h| {
                h.bindless_cube_texture();
                colour_triangle(h, DIRECTION);
            },
            None,
        ),
        (
            "cube gather over a seam",
            || switch_shader::testing::gather_cube_fragment_shader(2),
            |h| {
                h.bindless_cube_texture();
                colour_triangle(h, SEAM);
            },
            Some(|| switch_shader::testing::gather_cube_fragment_shader(1)),
        ),
        (
            "cube shadow gather over a seam",
            switch_shader::testing::gather_cube_compare_fragment_shader,
            |h| {
                h.bindless_depth_cube_texture();
                colour_triangle(h, SEAM);
            },
            None,
        ),
        (
            "cube array gather of the second cube",
            || testing::gather_cube_array_fragment_shader(2, 1),
            |h| {
                h.bindless_cube_array_texture();
                colour_triangle(h, DIRECTION);
            },
            Some(|| testing::gather_cube_array_fragment_shader(2, 0)),
        ),
    ];
    for (name, shader, set_up, plain) in forms {
        let software = |shader: Shader| {
            let mut h = Harness::with_fragment_shader(shader());
            set_up(&mut h);
            h.draw_with(&mut Software).expect("the draw");
            h.target()
        };
        let drawn = software(shader);
        let distinct: std::collections::BTreeSet<u32> =
            drawn.iter().copied().filter(|&c| c != 0).collect();
        assert!(distinct.len() >= 4, "{name}: only {distinct:x?} was drawn");
        if let Some(plain) = plain {
            assert_ne!(drawn, software(plain), "{name}: the variant drew the same");
        }

        agrees_shading(|| Harness::with_fragment_shader(shader()), |_| {}, set_up);
    }
}

/// A one-layer image sampled as a cube, or as the second cube of an array, reads its one layer
/// for every face, as the rasterizer clamps a face to the image.
#[test]
fn a_one_layer_image_sampled_as_a_cube_reads_its_layer_on_every_face() {
    // Directions over the +z face's edges onto -x and +x, so three faces are read.
    const SEAM: [[f32; 4]; 3] = [
        [-0.95, -0.43, 1.0, 1.0],
        [0.95, -0.43, 1.0, 1.0],
        [-0.95, 0.43, 1.0, 1.0],
    ];
    type Shader = fn() -> Vec<u8>;
    let shaders: [(&str, Shader); 2] = [
        ("cube", || {
            switch_shader::testing::gather_cube_fragment_shader(2)
        }),
        ("cube array", || {
            testing::gather_cube_array_fragment_shader(2, 1)
        }),
    ];
    for (name, shader) in shaders {
        let set_up = |h: &mut Harness| {
            h.bindless_texture();
            colour_triangle(h, SEAM);
        };
        let mut h = Harness::with_fragment_shader(shader());
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let distinct: std::collections::BTreeSet<u32> =
            h.target().into_iter().filter(|&c| c != 0).collect();
        assert!(distinct.len() >= 4, "{name}: only {distinct:x?} was drawn");

        agrees_shading(|| Harness::with_fragment_shader(shader()), |_| {}, set_up);
    }
}

/// A `tex.aoffi` with an immediate offset samples the same texel on both renderers.
#[test]
fn a_constant_texel_offset_samples_what_the_rasterizer_samples() {
    let set_up = |h: &mut Harness| {
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    };
    let new = || Harness::with_fragment_shader(testing::offset_fragment_shader());

    let mut h = new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let size = testing::BINDLESS_TEXTURE_SIZE;
    let texels: Vec<u32> = (0..size * size)
        .map(|i| testing::bindless_texel(i % size, i / size))
        .collect();
    let drawn: std::collections::BTreeSet<u32> =
        h.target().into_iter().filter(|&c| c != 0).collect();
    assert!(drawn.len() >= 8, "only {drawn:x?} was drawn");
    assert!(drawn.iter().all(|c| texels.contains(c)), "{drawn:x?}");

    agrees_shading(new, |_| {}, set_up);
}

/// The distinct colours the rasterizer draws for a shader sampling the mipmapped bindless image
/// through a sampler with the given mip filter, bias and level range, with the device drawing
/// the same to within `slack` in each channel. The image's level 0 is `bindless_texel(x, y)`
/// and its level 1 `bindless_texel(7 - x, 7 - y)` over 4x4.
fn mip_colours_within(
    shader: Vec<u8>,
    (mip, bias, min, max): (u32, u32, u32, u32),
    slack: u32,
) -> std::collections::BTreeSet<u32> {
    let set_up = move |h: &mut Harness| {
        h.bindless_mip_texture(mip, bias, min, max);
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    };
    let new = move || Harness::with_fragment_shader(shader.clone());
    let mut h = new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let want = h.target();
    let Some((_serial, mut gpu)) = device() else {
        return want.into_iter().filter(|&c| c != 0).collect();
    };
    let mut h = new();
    set_up(&mut h);
    h.draw_with(&mut gpu).expect("the draw");
    h.flush_with(&mut gpu);
    assert_eq!(gpu.fallbacks, 0, "fell back: {:?}", gpu.last_fallback);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    for (at, (got, want)) in h.target().into_iter().zip(&want).enumerate() {
        let channel = |c: u32, i: u32| ((c >> (8 * i)) & 0xff) as i32;
        for i in 0..4 {
            assert!(
                (channel(got, i) - channel(*want, i)).unsigned_abs() <= slack,
                "pixel {at}: {got:#x} on the device, {want:#x} on the rasterizer"
            );
        }
    }
    want.into_iter().filter(|&c| c != 0).collect()
}

fn mip_colours(shader: Vec<u8>, sampler: (u32, u32, u32, u32)) -> std::collections::BTreeSet<u32> {
    mip_colours_within(shader, sampler, 0)
}

fn level_texels(level: u32) -> std::collections::BTreeSet<u32> {
    let size = testing::BINDLESS_TEXTURE_SIZE >> level;
    (0..size * size)
        .map(|i| match level {
            0 => testing::bindless_texel(i % size, i / size),
            _ => testing::bindless_texel(7 - i % size, 7 - i / size),
        })
        .collect()
}

/// Whether `colours` are what a sample of mip level `level` of the bindless image draws: level 1
/// is the 4x4 texels `level_texels` names, which level 0's 8x8 repeats and then goes beyond.
fn reads_level(colours: &std::collections::BTreeSet<u32>, level: u32) -> bool {
    let (read, other) = (level_texels(level), level_texels(1 - level));
    !colours.is_empty() && colours.is_subset(&read) && (level == 1 || !colours.is_subset(&other))
}

/// An explicit level, a bias and the sampler's own range choose the mip level a `tex` reads, on
/// both renderers.
#[test]
fn an_explicit_level_samples_the_mip_level_it_names() {
    let nearest = (2, 0, 0, 0xfff);
    let linear = (3, 0, 0, 0xfff);
    let colours = |blod, lod: f32, sampler| {
        mip_colours(testing::lod_fragment_shader(blod, 1.0, lod), sampler)
    };
    // `.LL`: level 0, level 1, and past the two the last.
    assert!(reads_level(&colours(3, 0.0, nearest), 0));
    assert!(reads_level(&colours(3, 1.0, nearest), 1));
    assert!(reads_level(&colours(3, 4.0, nearest), 1));
    // Nearest mips pick the nearer level, and blend nothing. Not at 0.5: Vulkan leaves that tie
    // to the driver, so the rasterizer's own tests pin it.
    assert!(reads_level(&colours(3, 0.25, nearest), 0));
    assert!(reads_level(&colours(3, 0.75, nearest), 1));
    // Linear mips blend the two levels, so the colours are neither level's alone.
    let blended = mip_colours_within(testing::lod_fragment_shader(3, 1.0, 0.5), linear, 1);
    assert!(!blended.is_subset(&level_texels(0)) && !blended.is_subset(&level_texels(1)));
    // `.LZ` is level 0, and the sampler's bias moves even that.
    assert!(reads_level(&colours(1, 3.0, nearest), 0));
    assert!(reads_level(&colours(1, 0.0, (2, 256, 0, 0xfff)), 1));
    // A sampler range that starts at level 1, or ends at level 0, overrides the sample's level.
    assert!(reads_level(&colours(3, 0.0, (2, 0, 256, 0xfff)), 1));
    assert!(reads_level(&colours(3, 1.0, (2, 0, 0, 0)), 0));
    // No mip filter reads level 0 whatever the level.
    assert!(reads_level(&colours(3, 1.0, (1, 0, 0, 0xfff)), 0));
}

/// A `tex` with no level of its own takes it from the pixels around it. The image is 8 texels
/// across and the target 16 pixels across and 8 down, so a scale of 1 is a footprint of 1 texel
/// along its longer side, and each doubling is one level more.
#[test]
fn an_implicit_level_is_chosen_by_the_footprint_of_the_quad() {
    let nearest = (2, 0, 0, 0xfff);
    let colours = |blod, scale, bias: f32| {
        mip_colours(testing::lod_fragment_shader(blod, scale, bias), nearest)
    };
    assert!(reads_level(&colours(0, 1.0, 0.0), 0));
    assert!(reads_level(&colours(0, 2.0, 0.0), 1));
    assert!(reads_level(&colours(2, 1.0, 1.0), 1));
    assert!(reads_level(&colours(2, 1.0, 0.0), 0));
}

/// A `tmml` answers the raw level of detail and the level its sampler reads, in 8.8 fixed point,
/// the same on both renderers. The shader draws each over 1024 in red and green.
#[test]
fn a_level_of_detail_query_answers_the_levels_both_renderers_sample() {
    // The image is 8 texels across and the target 16 pixels across and 8 down, so a scale of 1.5
    // is a footprint of 1.5 texels, level of detail log2(1.5) = 0.585, or 149 in 8.8.
    let unorm = |fixed: u32| (fixed as f32 / 1024.0 * 255.0).round() as u32;
    let colour = |raw: u32, level: u32| 0xff00_0000 | unorm(level) << 8 | unorm(raw);
    let linear = (3, 0, 0, 0xfff);
    let cases = [
        ("linear", 1.5, linear, true, colour(149, 149)),
        (
            "nearest picks the level",
            1.5,
            (2, 0, 0, 0xfff),
            true,
            colour(149, 256),
        ),
        ("clamped to the chain", 6.0, linear, true, colour(661, 256)),
        (
            "with the sampler's bias",
            1.5,
            (3, 256, 0, 0xfff),
            true,
            colour(405, 256),
        ),
        ("no mip filter", 1.5, (1, 0, 0, 0xfff), true, colour(0, 0)),
        ("the level alone", 1.5, linear, false, colour(0, 149)),
    ];
    for (name, scale, sampler, both, want) in cases {
        let shader = testing::tmml_fragment_shader(scale, both);
        let drawn: std::collections::BTreeSet<u32> = [0, want].into();
        assert_eq!(
            mip_colours(shader, sampler),
            drawn.into_iter().filter(|&c| c != 0).collect(),
            "{name}"
        );
    }
}

/// A blend by the constant's alpha alone weighs every channel by that alpha on both renderers,
/// whatever the constant's colour.
#[test]
fn a_constant_alpha_blend_weighs_every_channel_by_the_alpha() {
    let set_up = |h: &mut Harness| {
        let constant = [0.9f32, 0.9, 0.9, 0.25];
        for (i, c) in constant.into_iter().enumerate() {
            h.engine.regs.set(0x4C7 + i as u32, c.to_bits());
        }
        // ConstantAlpha and OneMinusConstantAlpha for colour, One and Zero for alpha, all added.
        for (reg, value) in [
            (0x4D0, 0x8006),
            (0x4D1, 0xc003),
            (0x4D2, 0xc004),
            (0x4D3, 0x8006),
            (0x4D4, 0x4001),
            (0x4D6, 0x4000),
            (0x4D8, 1),
        ] {
            h.engine.regs.set(reg, value);
        }
        h.triangle([1.0; 4]);
    };
    let mut h = Harness::new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    // 0.25 of white over the zeroed target, opaque.
    assert!(
        h.target().contains(&0xff40_4040),
        "the reference drew no blend"
    );

    agrees_shading(Harness::new, |_| {}, set_up);
}

/// A `tex.aoffi` of a volume moves the sample by whole slices too, on both renderers.
#[test]
fn a_constant_volume_offset_moves_the_sample_by_slices() {
    let in_slice = |slice: u32| {
        move |h: &mut Harness| {
            h.bindless_volume_texture();
            let w = (slice as f32 + 0.5) / testing::BINDLESS_LAYERS as f32;
            colour_triangle(
                h,
                [[0.0, 0.0, w, 1.0], [1.0, 0.0, w, 1.0], [0.0, 1.0, w, 1.0]],
            );
        }
    };
    let software = |offset: u32, slice: u32| {
        let mut h = Harness::with_fragment_shader(testing::offset_volume_fragment_shader(offset));
        in_slice(slice)(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        h.target()
    };
    // x +1, y -1, and z +1 or 0.
    let (deeper, flat) = (0x1f1, 0x0f1);
    let drawn = software(deeper, 0);
    assert!(drawn.iter().any(|&c| c != 0), "nothing was drawn");
    assert_eq!(drawn, software(flat, 1), "not the next slice");
    assert_ne!(drawn, software(flat, 0), "the slice did not move");

    agrees_shading(
        || Harness::with_fragment_shader(testing::offset_volume_fragment_shader(deeper)),
        |_| {},
        in_slice(0),
    );
}

/// An integer image's words, gathered and offset-sampled, reach the same pixels on both renderers
/// and the pixels its float twin draws.
#[test]
fn an_integer_image_gathers_and_offset_samples_the_words_the_rasterizer_reads() {
    let set_up = |integer: bool| {
        move |h: &mut Harness| {
            if integer {
                h.bindless_uint_texture();
            } else {
                h.bindless_texture();
            }
            h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        }
    };
    type Shader = fn() -> Vec<u8>;
    let shaders: [(&str, Shader); 3] = [
        ("gather", || {
            switch_shader::testing::gather_fragment_shader(1)
        }),
        ("register gather offset", || {
            switch_shader::testing::gather_offset_fragment_shader(2)
        }),
        ("constant sample offset", testing::offset_fragment_shader),
    ];
    for (name, shader) in shaders {
        let software = |integer: bool| {
            let mut h = Harness::with_fragment_shader(shader());
            set_up(integer)(&mut h);
            h.draw_with(&mut Software).expect("the draw");
            h.target()
        };
        let (float, integer) = (software(false), software(true));
        assert!(integer.iter().any(|&c| c != 0), "{name}: nothing was drawn");
        assert_eq!(integer, float, "{name}: the words are not the texels");

        agrees_shading(
            || Harness::with_fragment_shader(shader()),
            |_| {},
            set_up(true),
        );
    }
}

/// An integer image read through a swizzle that moves, zeroes and sets channels to one gives
/// the same pixels on both renderers, for samples, offset samples and gathers.
#[test]
fn an_integer_image_reads_through_its_swizzle_on_both_renderers() {
    // `B, R, ZERO, ONE_INT` in TIC 1's word 0.
    let swizzle = (4 << 19) | (2 << 22) | (6 << 28);
    let set_up = move |h: &mut Harness| {
        h.bindless_uint_texture();
        let tic = h.base + 0x1400 + 32;
        let mut ctx = h.ctx();
        let word = ctx.read_u32(tic).unwrap();
        ctx.write_u32(tic, (word & !(0xfff << 19)) | swizzle)
            .unwrap();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    };
    type Shader = fn() -> Vec<u8>;
    let shaders: [Shader; 4] = [
        testing::bindless_fragment_shader,
        || switch_shader::testing::gather_fragment_shader(1),
        || switch_shader::testing::gather_offset_fragment_shader(2),
        testing::offset_fragment_shader,
    ];
    let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert!(
        h.target().iter().any(|&c| c != 0),
        "the sample drew nothing"
    );
    // The gather of channel 2 reads the zeroed channel, so its pixels are all zero.
    for shader in shaders {
        agrees_shading(|| Harness::with_fragment_shader(shader()), |_| {}, set_up);
    }
}

/// An 8-byte half-float colour on a 6-byte stride takes its alpha from the next vertex's red,
/// on both renderers.
#[test]
fn an_attribute_running_into_the_next_vertex_draws_alike() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // 0.2, 0.4 and 0.8 as halves, off the eight-bit half-way points.
    const RED: u16 = 0x3266;
    const GREEN: u16 = 0x3666;
    const BLUE: u16 = 0x3a66;
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::new();
        let colours = h.base + 0x600;
        // Attribute 1 from array 1: offset 0, R16G16B16A16, float.
        h.engine.regs.set(0x458 + 1, 1 | (0x03 << 21) | (7 << 27));
        h.engine.regs.set(0x704, 6 | (1 << 12));
        h.engine.regs.set(0x705, (colours >> 32) as u32);
        h.engine.regs.set(0x706, colours as u32);
        h.engine.regs.set(0x7C2, (colours >> 32) as u32);
        h.engine.regs.set(0x7C3, colours as u32 + 4 * 6 - 1);
        h.triangle([1.0, 1.0, 1.0, 1.0]);
        let mut ctx = h.ctx();
        // A fourth red past the third vertex is the third vertex's alpha.
        for vertex in 0..4u64 {
            for (i, half) in [RED, GREEN, BLUE].into_iter().enumerate() {
                let at = colours + vertex * 6 + i as u64 * 2;
                let word = ctx.read_u32(at & !3).unwrap();
                let shift = (at & 3) * 8;
                let word = (word & !(0xffff << shift)) | (u32::from(half) << shift);
                ctx.write_u32(at & !3, word).unwrap();
            }
        }
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    assert!(
        want.contains(&0x33cc_6633),
        "the reference lacks alpha 0.2 from the next red: {want:x?}"
    );
    let fallbacks = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// Vertex arrays past the device's buffer count are interleaved into one buffer and draw alike.
#[test]
fn vertex_arrays_past_the_device_limit_are_folded_and_draw_alike() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // Off the eight-bit half-way points, so both renderers round alike.
    let colour = [0.2f32, 0.4, 0.8, 1.0];
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::new();
        // The colour comes from array 1, 16 bytes a vertex, apart from array 0's positions.
        let colours = h.base + 0x600;
        h.engine.regs.set(0x458 + 1, 1 | (0x01 << 21) | (7 << 27));
        h.engine.regs.set(0x704, 16 | (1 << 12));
        h.engine.regs.set(0x705, (colours >> 32) as u32);
        h.engine.regs.set(0x706, colours as u32);
        h.engine.regs.set(0x7C2, (colours >> 32) as u32);
        h.engine.regs.set(0x7C3, colours as u32 + 3 * 16 - 1);
        // Array 0 still carries a colour, which must not be the one drawn.
        h.triangle([1.0, 1.0, 1.0, 1.0]);
        let mut ctx = h.ctx();
        for vertex in 0..3u64 {
            for (i, c) in colour.iter().enumerate() {
                ctx.write_u32(colours + vertex * 16 + i as u64 * 4, c.to_bits())
                    .unwrap();
            }
        }
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    assert!(want.contains(&0xffcc_6633), "the reference: {want:x?}");
    // Two arrays against a limit of one forces the fold.
    gpu.vertex_buffer_limit = 1;
    let fallbacks = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A held depth surface sampled as a colour texture reads the device's depth, not stale memory:
/// a float one whether or not a stencil byte shares its texels, and a `Z16` one as `R16`, with and
/// without the device's 16-bit norm formats.
#[test]
fn a_held_depth_surface_samples_as_the_depth_it_holds() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (float, unorm) = (7 << 7, 2 << 7);
    for (zt_format, tic_format, web_limits, name) in [
        (0x0A, 0x2f | float, false, "ZF32"),
        (0x19, 0x30 | float, false, "ZF32_X24S8"),
        (0x13, 0x3a | unorm, false, "Z16"),
        (0x13, 0x3a | unorm, true, "Z16 widened"),
    ] {
        gpu.set_web_limits(web_limits);
        let build = |gpu: Option<&mut super::Gpu>| {
            let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
            h.bindless_texture();
            h.depth_target(0x0207);
            // Neither tested nor written, so the draw samples it without attaching it.
            h.engine.regs.set(0x3FA, zt_format);
            h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
            h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
            h.engine.regs.set(0x364, 0.25f32.to_bits());
            // The image descriptor, pointed at the depth surface.
            let (tic, depth) = (h.base + 0x1400 + 32, h.base + 0x1000);
            let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
            let mut ctx = h.ctx();
            for (word, value) in [
                (0, tic_format | identity),
                (1, depth as u32),
                (2, (depth >> 32) as u32 | (3 << 21)),
                (3, 0),
                (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
                (5, testing::TARGET_HEIGHT - 1),
            ] {
                ctx.write_u32(tic + word * 4, value).unwrap();
            }
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
            match gpu {
                Some(gpu) => {
                    h.clear_depth_with(gpu).expect("the clear");
                    h.draw_with(gpu).expect("the draw");
                    h.flush_with(gpu);
                }
                None => {
                    h.clear_depth_with(&mut Software).expect("the clear");
                    h.draw_with(&mut Software).expect("the draw");
                }
            }
            h.target()
        };
        let want = build(None);
        assert!(
            want.contains(&0xff00_0040),
            "{name}: the reference did not draw the cleared depth: {want:x?}"
        );
        let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
        let got = build(Some(&mut gpu));
        assert_eq!(
            gpu.fallbacks, fallbacks,
            "{name}: the draw fell back: {:?}",
            gpu.last_fallback
        );
        assert_eq!(
            gpu.drawn,
            drawn + 1,
            "{name}: the draw did not run on the device"
        );
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(
            gpu.device_error(),
            None,
            "{name}: the device rejected the pass"
        );
        assert_eq!(got, want, "{name}: the colour surface differs");
    }
}

/// A size query of a depth surface held on the device answers the surface's size without
/// reading its texels out of guest memory, which a query never looks at.
#[test]
fn a_size_query_of_a_held_surface_reads_no_texels() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // i2f.f32.u32 and mufu.rcp of r0 and r1, the width and height, drawn as `1 / size`.
    let i2f =
        |reg: u64| testing::encode(0x5cb8, &[(0, 8, reg), (20, 8, reg), (8, 2, 2), (10, 2, 2)]);
    let rcp = |reg: u64| 0x5080_0000_0047_0000 | reg << 8 | reg;
    let ops = [
        0xef94_0030_0107_ff04, // ld b32 $r4 c3[0x10], the handle
        0xdf50_0081_8047_0400, // txq.b $r0 $r4 dimension 0x3
        i2f(0),
        i2f(1),
        rcp(0),
        rcp(1),
    ];
    let set = [(5, 0), (2, 0), (3, 1.0f32.to_bits())];
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::alu_fragment_shader(&set, &ops));
        h.bindless_texture();
        h.depth_target(0x0207);
        // ZF32, neither tested nor written, so the draw only asks its size.
        h.engine.regs.set(0x3FA, 0x0A);
        h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
        h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
        let (tic, depth) = (h.base + 0x1400 + 32, h.base + 0x1000);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (0, 0x2f | (7 << 7) | identity),
            (1, depth as u32),
            (2, (depth >> 32) as u32 | (3 << 21)),
            (3, 0),
            (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
            (5, testing::TARGET_HEIGHT - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0; 4]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [0.0; 4]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0; 4]);
        match gpu {
            Some(gpu) => {
                h.clear_depth_with(gpu).expect("the clear");
                let read = gpu.texture_misses;
                h.draw_with(gpu).expect("the draw");
                assert_eq!(
                    gpu.texture_misses, read,
                    "the query read the surface's texels"
                );
                h.flush_with(gpu);
            }
            None => {
                h.clear_depth_with(&mut Software).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        h.target()
    };
    let want = build(None);
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert!(
        want.iter().any(|&texel| texel != 0),
        "the reference drew no size: {want:x?}"
    );
    assert_eq!(got, want, "the colour surface differs");
}

/// A depth surface last drawn as a crop beside a narrower colour target samples whole: the
/// crop's corner over the rest, which is the full surface the device holds or, when it never
/// drew it, guest memory. A layer of a shadow map array samples so too, out of the corner of a
/// padded surface, after post-processing draws beside the last cascade.
#[test]
fn a_depth_surface_held_as_a_crop_samples_at_its_full_size() {
    use switch_shader::isa::{self, TexDim};
    use switch_shader::Op;
    let (low, high) = testing::BINDLESS_ARRAY_TEX;
    let tex = isa::decode(u64::from(high) << 32 | u64::from(low)).op;
    assert!(
        matches!(
            tex,
            Op::Tex {
                dim: TexDim::T2dArray,
                layer: Some(0),
                coords: [1, 2, _],
                handle_reg: Some(4),
                ..
            }
        ),
        "the array sample decodes as {tex:?}"
    );
    for drawn_whole in [true, false] {
        for (layers, width) in [
            (1, testing::TARGET_WIDTH),
            (2, testing::TARGET_WIDTH),
            (1, testing::TARGET_WIDTH - 4),
        ] {
            depth_held_as_a_crop_samples_at_its_full_size(drawn_whole, layers, width);
        }
    }
}

/// `layers` and `width` describe the image sampled: an array of the depth surface and a layer
/// after it, or its padded corner.
fn depth_held_as_a_crop_samples_at_its_full_size(drawn_whole: bool, layers: u32, width: u32) {
    let shape = format!("drawn whole {drawn_whole}, {layers} layer(s) {width} wide");
    const COLOUR_ADDRESS_LOW: u32 = 0x201;
    const COLOUR_PITCH: u32 = 0x202;
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(if layers > 1 {
            testing::bindless_array_fragment_shader()
        } else {
            testing::bindless_fragment_shader()
        });
        h.bindless_texture();
        h.depth_target(0x0207);
        h.engine.regs.set(0x3FA, 0x0A); // ZF32
        h.engine.regs.set(0x364, 0.25f32.to_bits());
        let corners = |h: &mut Harness, z: f32| {
            h.write_vertex(0, [-1.0, 1.0, z, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, z, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, z, 1.0], [0.0, 1.0, 0.0, 1.0]);
        };
        let (wide, narrow) = (h.base as u32, (h.base + 0x3000) as u32);
        corners(&mut h, 0.75);
        if drawn_whole {
            h.clear_depth_with(renderer).expect("the depth clear");
            h.draw_with(renderer).expect("the full draw");
        } else {
            // Guest memory's depth, which the device only ever holds a crop of.
            let depth = h.base + 0x1000;
            let mut ctx = h.ctx();
            for y in 0..testing::TARGET_HEIGHT {
                for x in 0..testing::TARGET_WIDTH {
                    let at = depth + u64::from(surface::gob_offset(x * 4, y));
                    ctx.write_u32(at, (0.125 * f32::from(x as u8 % 4)).to_bits())
                        .unwrap();
                }
            }
        }
        // Half as wide: the depth surface is drawn as its left half.
        h.engine.regs.set(COLOUR_ADDRESS_LOW, narrow);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 2);
        corners(&mut h, 0.5);
        h.draw_with(renderer).expect("the cropped draw");
        // Sampled whole, and neither tested nor written, so it is not attached.
        h.engine.regs.set(COLOUR_ADDRESS_LOW, wide);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 4);
        h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
        h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
        let (tic, depth) = (h.base + 0x1400 + 32, h.base + 0x1000);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (0, 0x2f | (7 << 7) | identity),
            (1, depth as u32),
            (2, (depth >> 32) as u32 | (3 << 21)),
            (3, 0),
            // `TextureType` 1 is a 2D image, 5 a 2D array.
            (4, (width - 1) | (if layers > 1 { 5 } else { 1 } << 23)),
            (5, (testing::TARGET_HEIGHT - 1) | ((layers - 1) << 16)),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        corners(&mut h, 0.0);
        h.draw_with(renderer).expect("the draw sampling the depth");
        h.flush_with(renderer);
        h.target()
    };
    let want = build(&mut Software);
    let reds: std::collections::BTreeSet<u32> = want.iter().map(|&texel| texel & 0xff).collect();
    assert!(
        reds.len() > 2,
        "{shape}: the reference did not sample both depths: {want:x?}"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "{shape}: a draw fell back: {:?}",
        gpu.last_fallback
    );
    let draws = if drawn_whole { 3 } else { 2 };
    assert_eq!(
        gpu.drawn,
        drawn + draws,
        "{shape}: a draw did not run on the device"
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(
        gpu.device_error(),
        None,
        "{shape}: the device rejected a pass"
    );
    assert_eq!(got, want, "{shape}: the colour surface differs");
}

/// A held `Z24S8` surface sampled as `S8D24` by `draws` draws: the colour target they draw.
fn sample_held_packed_depth(gpu: Option<&mut super::Gpu>, draws: usize) -> Vec<u32> {
    let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
    h.bindless_texture();
    h.depth_target(0x0207);
    // Neither tested nor written, so the draw samples it without attaching it.
    h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
    h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
    h.engine.regs.set(0x364, 0.25f32.to_bits());
    let (tic, depth) = (h.base + 0x1400 + 32, h.base + 0x1000);
    let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    let mut ctx = h.ctx();
    for (word, value) in [
        (
            0,
            0x29 | (4 << 7) | (4 << 10) | (4 << 13) | (4 << 16) | identity,
        ),
        (1, depth as u32),
        (2, (depth >> 32) as u32 | (3 << 21)),
        (3, 0),
        (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
        (5, testing::TARGET_HEIGHT - 1),
    ] {
        ctx.write_u32(tic + word * 4, value).unwrap();
    }
    h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    match gpu {
        Some(gpu) => {
            h.clear_depth_with(gpu).expect("the clear");
            for _ in 0..draws {
                h.draw_with(gpu).expect("the draw");
            }
            h.flush_with(gpu);
        }
        None => {
            h.clear_depth_with(&mut Software).expect("the clear");
            for _ in 0..draws {
                h.draw_with(&mut Software).expect("the draw");
            }
        }
    }
    h.target()
}

/// A held `Z24S8` surface sampled as `S8D24` reads the device's depth as guest memory would hold it.
#[test]
fn a_held_packed_depth_surface_samples_its_depth_in_green() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| sample_held_packed_depth(gpu, 1);
    let want = build(None);
    assert!(
        want.contains(&0xff00_4000),
        "the reference did not draw the cleared depth in green: {want:x?}"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// Draws sampling a held packed depth surface that has not changed share one copy of it,
/// though its stencil comes from guest memory.
#[test]
fn draws_sampling_an_unchanged_held_packed_depth_surface_copy_it_once() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let want = sample_held_packed_depth(None, 3);
    let made = gpu.held_copies_made;
    let got = sample_held_packed_depth(Some(&mut gpu), 3);
    assert_eq!(gpu.held_copies_made, made + 1);
    assert_eq!(got, want, "the colour surface differs");
}

/// A `ZF32_X24S8` image in guest memory samples as its depth, the stencil half of each texel left out.
#[test]
fn a_float_depth_image_with_stencil_samples_as_its_depth() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let size = testing::BINDLESS_TEXTURE_SIZE;
        let (tic, image) = (h.base + 0x1400 + 32, h.base + 0x1000);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for y in 0..size {
            for x in 0..size {
                let at = image + u64::from((y * size + x) * 8);
                let depth = ((y * size + x) * 4) as f32 / 255.0;
                ctx.write_u32(at, depth.to_bits()).unwrap();
                ctx.write_u32(at + 4, 0xA5A5_A5A5).unwrap();
            }
        }
        // Pitch-linear, rows of eight 8-byte texels.
        for (word, value) in [
            (0, 0x30 | (7 << 7) | identity),
            (1, image as u32),
            (2, (image >> 32) as u32 | (2 << 21)),
            (3, size * 8 / 32),
            (4, (size - 1) | (1 << 23)),
            (5, size - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    let reds: std::collections::BTreeSet<u32> = want
        .iter()
        .filter(|&&c| c != 0)
        .map(|&c| c & 0xff)
        .collect();
    assert!(
        reds.len() >= 8,
        "the reference drew too few depths: {reds:x?}"
    );
    assert!(
        want.iter().all(|&c| c == 0 || c & 0x00ff_ff00 == 0),
        "{want:x?}"
    );
    let fallbacks = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// An `S8D24` image in guest memory samples as the rasterizer reads it: unorm depth in green.
#[test]
fn a_packed_depth_image_samples_its_depth_in_green() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let size = testing::BINDLESS_TEXTURE_SIZE;
        let (tic, image) = (h.base + 0x1400 + 32, h.base + 0x1000);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for y in 0..size {
            for x in 0..size {
                let at = image + u64::from((y * size + x) * 4);
                let depth = (y * size + x) * 4 * 0x01_0101;
                ctx.write_u32(at, depth << 8 | 0xA5).unwrap();
            }
        }
        // Pitch-linear, rows of eight 4-byte texels, every channel unsigned.
        for (word, value) in [
            (
                0,
                0x29 | (4 << 7) | (4 << 10) | (4 << 13) | (4 << 16) | identity,
            ),
            (1, image as u32),
            (2, (image >> 32) as u32 | (2 << 21)),
            (3, size * 4 / 32),
            (4, (size - 1) | (1 << 23)),
            (5, size - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    let greens: std::collections::BTreeSet<u32> = want
        .iter()
        .filter(|&&c| c != 0)
        .map(|&c| c >> 8 & 0xff)
        .collect();
    assert!(
        greens.len() >= 8,
        "the reference drew too few depths: {greens:x?}"
    );
    let fallbacks = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A held `ZF32` or `Z16` surface sampled as a shadow map, whole and as a padded surface's corner.
#[test]
fn a_held_depth_surface_is_the_shadow_map_the_rasterizer_compares_against() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // The zeta format and the TIC components and R data type sampling it.
    let formats = [(0x0A, 0x2f | (7 << 7)), (0x13, 0x3a | (2 << 7))];
    for ((zeta, components), width) in formats
        .into_iter()
        .flat_map(|f| [(f, testing::TARGET_WIDTH), (f, testing::TARGET_WIDTH / 2)])
    {
        let build = |gpu: Option<&mut super::Gpu>, clear: f32| {
            let mut h = Harness::with_fragment_shader(testing::shadow_fragment_shader());
            h.bindless_texture();
            h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
            h.depth_target(0x0207);
            h.engine.regs.set(0x3FA, zeta);
            h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
            h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
            h.engine.regs.set(0x364, clear.to_bits());
            let tic = h.base + 0x1400 + 32;
            let tsc = h.base + 0x1480 + 32;
            let depth = h.base + 0x1000;
            let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
            let mut ctx = h.ctx();
            for (word, value) in [
                (0, components | identity),
                (1, depth as u32),
                (2, (depth >> 32) as u32 | (3 << 21)),
                (3, 0),
                (4, (width - 1) | (1 << 23)),
                (5, testing::TARGET_HEIGHT - 1),
            ] {
                ctx.write_u32(tic + word * 4, value).unwrap();
            }
            // The fixture's sampler, comparing with Less.
            ctx.write_u32(tsc, 2 | (2 << 3) | (2 << 6) | (1 << 9) | (1 << 10))
                .unwrap();
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
            match gpu {
                Some(gpu) => {
                    h.clear_depth_with(gpu).expect("the clear");
                    h.draw_with(gpu).expect("the draw");
                    h.flush_with(gpu);
                }
                None => {
                    h.clear_depth_with(&mut Software).expect("the clear");
                    h.draw_with(&mut Software).expect("the draw");
                }
            }
            h.target()
        };
        // A stale read would compare against zero, a different picture.
        let want = build(None, 0.75);
        assert_ne!(
            want,
            build(None, 0.0),
            "{zeta:#x}, {width} wide: 0.75 reads as 0"
        );
        let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
        let got = build(Some(&mut gpu), 0.75);
        assert_eq!(
            gpu.fallbacks, fallbacks,
            "{zeta:#x}, {width} wide: the draw fell back: {:?}",
            gpu.last_fallback
        );
        assert_eq!(
            gpu.drawn,
            drawn + 1,
            "{zeta:#x}, {width} wide: not on the device"
        );
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(
            gpu.device_error(),
            None,
            "{zeta:#x}, {width} wide: rejected"
        );
        assert_eq!(
            got, want,
            "{zeta:#x}, {width} wide: the colour surface differs"
        );
    }
}

/// A depth surface cropped twice, to narrower colour targets of two sizes, keeps what only the
/// whole surface held: sampled whole after, its last rows are the depths drawn on the device.
#[test]
fn a_depth_surface_cropped_to_two_sizes_keeps_what_only_the_whole_held() {
    const COLOUR_ADDRESS_LOW: u32 = 0x201;
    const COLOUR_PITCH: u32 = 0x202;
    const COLOUR_HEIGHT: u32 = 0x203;
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(testing::shadow_fragment_shader());
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.depth_target(0x0207);
        h.engine.regs.set(0x3FA, 0x13); // Z16
        let (tic, tsc, depth) = (h.base + 0x1400 + 32, h.base + 0x1480 + 32, h.base + 0x1000);
        // The image the draws sample: an unrelated one while the depth surface is drawn, as
        // post-processing draws do not sample the cascade, and the depth surface last.
        let elsewhere = h.base + 0x2000;
        let sample = |h: &mut Harness, image: u64| {
            let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
            let mut ctx = h.ctx();
            for (word, value) in [
                (0, 0x3a | (2 << 7) | identity),
                (1, image as u32),
                (2, (image >> 32) as u32 | (3 << 21)),
                (3, 0),
                (4, (width - 1) | (1 << 23)),
                (5, height - 1),
            ] {
                ctx.write_u32(tic + word * 4, value).unwrap();
            }
        };
        sample(&mut h, elsewhere);
        let mut ctx = h.ctx();
        // The fixture's sampler, comparing with Less.
        ctx.write_u32(tsc, 2 | (2 << 3) | (2 << 6) | (1 << 9) | (1 << 10))
            .unwrap();
        // Guest memory starts at the far plane, which the device's draws leave stale.
        for at in (0..width * height * 2).step_by(4) {
            ctx.write_u32(depth + u64::from(at), 0xffff_ffff).unwrap();
            ctx.write_u32(elsewhere + u64::from(at), 0xffff_ffff)
                .unwrap();
        }
        // One triangle over the whole viewport, its colour the texel it covers; `z` of -0.5 is
        // depth 0.25 and 0.5 is 0.75, either side of the reference's 0.5.
        let cover = |h: &mut Harness, z: f32| {
            h.write_vertex(0, [-1.0, 1.0, z, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [3.0, 1.0, z, 1.0], [2.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -3.0, z, 1.0], [0.0, 2.0, 0.0, 1.0]);
        };
        let (wide, rows, corner) = (
            h.base as u32,
            (h.base + 0x3000) as u32,
            (h.base + 0x3200) as u32,
        );
        let colour = |h: &mut Harness, at: u32, pixels: u32, rows: u32| {
            h.engine.regs.set(COLOUR_ADDRESS_LOW, at);
            h.engine.regs.set(COLOUR_PITCH, pixels * 4);
            h.engine.regs.set(COLOUR_HEIGHT, rows);
        };
        cover(&mut h, -0.5);
        h.draw_with(renderer).expect("the whole draw");
        // Two narrower targets: the depth surface is drawn as its top 6 rows, then a corner,
        // further away; its last two rows keep what only the whole draw wrote.
        cover(&mut h, 0.5);
        colour(&mut h, rows, width, height - 2);
        h.draw_with(renderer).expect("the first cropped draw");
        colour(&mut h, corner, width / 2, height / 2);
        h.draw_with(renderer).expect("the second cropped draw");
        // Sampled whole, and neither tested nor written, so it is not attached.
        sample(&mut h, depth);
        colour(&mut h, wide, width, height);
        h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
        h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
        h.draw_with(renderer).expect("the draw sampling it");
        h.flush_with(renderer);
        h.target()
    };
    let want = build(&mut Software);
    // The crops' rows pass the comparison; the last two, only the whole draw's, fail it.
    let row = |y: u32| &want[(y * width) as usize..((y + 1) * width) as usize];
    assert!(
        row(0).iter().all(|&c| c == 0xffff_ffff)
            && row(height - 1).iter().all(|&c| c == 0xff00_0000),
        "the reference did not compare against both depths: {want:x?}"
    );
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "a draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected a pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A `Z16` shadow map array with one layer held on the device and the other only in guest
/// memory compares each layer against what it holds.
#[test]
fn a_shadow_map_array_held_in_part_compares_each_layer_as_the_rasterizer_does() {
    use switch_shader::isa::{self, TexDim};
    use switch_shader::Op;
    let (low, high) = testing::SHADOW_ARRAY_TEX;
    let tex = isa::decode(u64::from(high) << 32 | u64::from(low)).op;
    assert!(
        matches!(
            tex,
            Op::Tex {
                dim: TexDim::T2dArray,
                layer: Some(0),
                coords: [1, 2, _],
                dref: Some(_),
                ..
            }
        ),
        "the array shadow sample decodes as {tex:?}"
    );
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    // One GOB per layer: 16 two-byte texels by 8 rows.
    let layer_stride = surface::GOB_SIZE;
    let build = |renderer: &mut dyn Renderer, layer: u32| {
        let mut h = Harness::with_fragment_shader(testing::shadow_array_fragment_shader(layer));
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.depth_target(0x0207);
        h.engine.regs.set(0x3FA, 0x13); // Z16
        h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
        h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        let (tic, tsc, depth) = (h.base + 0x1400 + 32, h.base + 0x1480 + 32, h.base + 0x1000);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (0, 0x3a | (2 << 7) | identity),
            (1, depth as u32),
            (2, (depth >> 32) as u32 | (3 << 21)),
            (3, 0),
            // A 2D array of two layers.
            (4, (width - 1) | (5 << 23)),
            (5, (height - 1) | (1 << 16)),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        // The fixture's sampler, comparing with Less.
        ctx.write_u32(tsc, 2 | (2 << 3) | (2 << 6) | (1 << 9) | (1 << 10))
            .unwrap();
        // Layer 1 only ever in guest memory: a quarter, against the clear's three quarters.
        let quarter = (0.25f32 * 65535.0).round() as u32;
        for y in 0..height {
            for x in (0..width).step_by(2) {
                let at = depth + u64::from(layer_stride + surface::gob_offset(x * 2, y));
                ctx.write_u32(at, quarter | quarter << 16).unwrap();
            }
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        // Layer 0 is the depth target, cleared and so held on the device.
        h.clear_depth_with(renderer).expect("the clear");
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        h.target()
    };
    let want: Vec<Vec<u32>> = (0..2).map(|layer| build(&mut Software, layer)).collect();
    assert_ne!(want[0], want[1], "the layers compared alike");
    for (layer, want) in want.iter().enumerate() {
        // A device of its own: the layer is in the shader, whose page it never saw written.
        let Some((_serial, mut gpu)) = device() else {
            return;
        };
        let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
        let got = build(&mut gpu, layer as u32);
        assert_eq!(
            gpu.fallbacks, fallbacks,
            "layer {layer}: the draw fell back: {:?}",
            gpu.last_fallback
        );
        assert_eq!(gpu.drawn, drawn + 1, "layer {layer}: not on the device");
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(gpu.device_error(), None, "layer {layer}: rejected");
        assert_eq!(&got, want, "layer {layer}: the colour surface differs");
    }
}

/// A held `R32Float` colour surface sampled as a `ZF32` shadow map compares against the depths it
/// holds.
#[test]
fn a_held_float_colour_surface_is_the_shadow_map_the_rasterizer_compares_against() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>, clear: f32| {
        let mut h = Harness::with_fragment_shader(testing::shadow_fragment_shader());
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        h.engine.regs.set(0x204, 0xE5); // R32Float
        h.engine.regs.set(0x360, clear.to_bits());
        let (tic, tsc, target) = (h.base + 0x1400 + 32, h.base + 0x1480 + 32, h.base);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (0, 0x2f | (7 << 7) | identity),
            (1, target as u32),
            (2, (target >> 32) as u32 | (2 << 21)),
            (3, testing::TARGET_WIDTH * 4 / 32),
            (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
            (5, testing::TARGET_HEIGHT - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        // The fixture's sampler, comparing with Less.
        ctx.write_u32(tsc, 2 | (2 << 3) | (2 << 6) | (1 << 9) | (1 << 10))
            .unwrap();
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        match gpu {
            Some(gpu) => {
                h.clear_with(gpu, [true; 4]).expect("the clear");
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => {
                h.clear_with(&mut Software, [true; 4]).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        h.target()
    };
    // The reference compares 0.5 against what was cleared; a stale read would compare against 0.
    let want = build(None, 0.75);
    assert!(
        want.contains(&1.0f32.to_bits()),
        "nothing passed the comparison"
    );
    assert_ne!(want, build(None, 0.25), "the comparison ignored the depths");
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu), 0.75);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A texture that is the corner of a held surface is copied from the device.
#[test]
fn a_held_surface_stands_in_for_a_smaller_texture_laid_out_the_same_way() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        // The fixture's image descriptor, pointed at the colour target.
        let tic = h.base + 0x1400 + 32;
        let target = h.base;
        let mut ctx = h.ctx();
        ctx.write_u32(tic + 4, target as u32).unwrap();
        ctx.write_u32(tic + 8, (target >> 32) as u32 | (2 << 21))
            .unwrap();
        ctx.write_u32(tic + 12, testing::TARGET_WIDTH * 4 / 32)
            .unwrap();
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        // No half anywhere: see the clear test.
        for (i, value) in [0.0f32, 0.2, 0.6, 1.0].into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, value.to_bits());
        }
        match gpu {
            Some(gpu) => {
                h.clear_with(gpu, [true; 4]).expect("the clear");
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => {
                h.clear_with(&mut Software, [true; 4]).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        h.target()
    };
    let want = build(None);
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A texture the device holds whole is sampled from there with its guest memory left unread,
/// and draws what the rasterizer draws.
#[test]
fn a_texture_held_whole_on_the_device_is_not_read_from_guest_memory() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        // The fixture's image descriptor, pointed at the whole colour target.
        let tic = h.base + 0x1400 + 32;
        let target = h.base;
        let mut ctx = h.ctx();
        for (word, value) in [
            (1, target as u32),
            (2, (target >> 32) as u32 | (2 << 21)),
            (3, testing::TARGET_WIDTH * 4 / 32),
            (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
            (5, testing::TARGET_HEIGHT - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        // No half anywhere: see the clear test.
        for (i, value) in [0.0f32, 0.2, 0.6, 1.0].into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, value.to_bits());
        }
        match gpu {
            Some(gpu) => {
                h.clear_with(gpu, [true; 4]).expect("the clear");
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => {
                h.clear_with(&mut Software, [true; 4]).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        h.target()
    };
    let want = build(None);
    let (fallbacks, drawn, misses) = (gpu.fallbacks, gpu.drawn, gpu.texture_misses);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    assert_eq!(
        gpu.texture_misses, misses,
        "the held texture was read from guest memory"
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A held colour surface sampled as an `S8D24` image of the same size gives its bytes as the
/// words, converted as guest memory's would be.
#[test]
fn a_held_colour_surface_samples_as_packed_depth_words_of_its_bytes() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let (tic, target) = (h.base + 0x1400 + 32, h.base);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (
                0,
                0x29 | (4 << 7) | (4 << 10) | (4 << 13) | (4 << 16) | identity,
            ),
            (1, target as u32),
            (2, (target >> 32) as u32 | (2 << 21)),
            (3, testing::TARGET_WIDTH * 4 / 32),
            (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
            (5, testing::TARGET_HEIGHT - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        // Each word is 0x99009966, a depth of 0x990099 / 0xffffff: 0x98 in green. No half anywhere.
        for (i, value) in [0.4f32, 0.6, 0.0, 0.6].into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, value.to_bits());
        }
        match gpu {
            Some(gpu) => {
                h.clear_with(gpu, [true; 4]).expect("the clear");
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => {
                h.clear_with(&mut Software, [true; 4]).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        h.target()
    };
    let want = build(None);
    assert!(
        want.iter().any(|&texel| texel & 0xff00 == 0x9800),
        "the reference did not draw the words' depth in green: {want:x?}"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// A texture the guest writes over a held render target is sampled as the guest wrote it, and
/// the target's readback leaves it so.
#[test]
fn a_texture_the_guest_writes_over_a_held_target_is_what_draws_and_memory_keep() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    const IMAGE_WORDS: u64 = 0x200 / 4;
    let word = |i: u64| (i as u32).wrapping_mul(0x0103_0507) | 0xff00_0000;
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        // A 64x16 target filling a page of its own, as a title's surfaces fill theirs.
        let (target, tic, elsewhere) = (h.base + 0x2000, h.base + 0x1400 + 32, h.base + 0x3000);
        h.engine.regs.set(0x200, (target >> 32) as u32);
        h.engine.regs.set(0x201, target as u32);
        h.engine.regs.set(0x202, 64 * 4);
        h.engine.regs.set(0x203, 16);
        // Twice, so the second draw starts watching the target the first one held.
        h.draw_with(renderer).expect("the first draw");
        h.draw_with(renderer).expect("the second draw");
        // An 8x8 block-linear image, one GOB, over the pitch-linear target's first rows.
        let mut ctx = h.ctx();
        for i in 0..IMAGE_WORDS {
            ctx.write_u32(target + i * 4, word(i)).unwrap();
        }
        ctx.write_u32(tic + 4, target as u32).unwrap();
        ctx.write_u32(tic + 8, (target >> 32) as u32 | (3 << 21))
            .unwrap();
        ctx.write_u32(tic + 12, 0).unwrap();
        h.engine.regs.set(0x200, (elsewhere >> 32) as u32);
        h.engine.regs.set(0x201, elsewhere as u32);
        h.engine.regs.set(0x202, testing::TARGET_WIDTH * 4);
        h.engine.regs.set(0x203, testing::TARGET_HEIGHT);
        h.draw_with(renderer).expect("the draw sampling the image");
        h.flush_with(renderer);
        let ctx = h.ctx();
        let read = |at: u64, words: u64| -> Vec<u32> {
            (0..words)
                .map(|i| ctx.read_u32(at + i * 4).unwrap())
                .collect()
        };
        let drawn = u64::from(testing::TARGET_WIDTH * testing::TARGET_HEIGHT);
        (read(elsewhere, drawn), read(target, IMAGE_WORDS))
    };
    let (want_drawn, want_image) = build(&mut Software);
    assert_eq!(
        want_image,
        (0..IMAGE_WORDS).map(word).collect::<Vec<_>>(),
        "the rasterizer kept the image"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let (got_drawn, got_image) = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "a draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 3, "a draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected a pass");
    assert_eq!(got_image, want_image, "the readback wrote over the image");
    assert_eq!(got_drawn, want_drawn, "the image drew differently");
}

/// A stage sampling more textures than the device has samplers binds each distinct sampler
/// once: 19 textures in one fragment shader, where a browser gives 16.
#[test]
fn textures_past_the_sampler_limit_share_their_samplers() {
    use switch_shader::testing::block;
    const SLOTS: std::ops::Range<u32> = 4..21;
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    assert!(
        SLOTS.len() > gpu.device_limits.max_samplers_per_shader_stage as usize,
        "the device would bind every sampler"
    );
    let sched = (0xffe1ffef, 0x001f8000);
    // tex nodep $rD $r0 0xS t2d 0xf: the last into r0, the colour.
    let tex = |slot: u32, dst: u32| (0xaff7_0000 | dst, 0xc03a_0007 | slot << 4);
    let mut words = vec![
        (0xcff7ff00, 0xe003ff87), // ipa pass $r0 a[0x7c] 0x0 0x0 0x1
        (0x00470003, 0x50800000), // mufu rcp $r3 $r0
        (0x0037ff00, 0xe043ff88), // ipa $r0 a[0x80] $r3 0x0 0x1
        (0x4037ff01, 0xe043ff88), // ipa $r1 a[0x84] $r3 0x0 0x1
    ];
    words.extend(SLOTS.map(|slot| tex(slot, if slot + 1 == SLOTS.end { 0 } else { 4 })));
    words.push((0x0007000f, 0xe3000000)); // exit
    while !words.len().is_multiple_of(3) {
        words.push((0x00070f00, 0x50b00000)); // nop
    }
    let shader: Vec<u8> = words
        .chunks(3)
        .flat_map(|w| block(sched, w[0], w[1], w[2]))
        .collect();
    assert!(shader.len() <= 0x100, "{} bytes", shader.len());
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(shader.clone());
        h.bindless_texture();
        h.engine.regs.set(0x982, testing::BINDLESS_HANDLE_BANK);
        let constants = h.base + 0x1500;
        let mut ctx = h.ctx();
        let handle = ctx
            .read_u32(constants + u64::from(testing::BINDLESS_HANDLE_OFFSET))
            .unwrap();
        for slot in SLOTS {
            ctx.write_u32(constants + u64::from(slot * 4), handle)
                .unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        h.target()
    };
    let want = build(&mut Software);
    assert!(want.iter().any(|&texel| texel != 0), "the reference drew");
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the colour surface differs");
}

/// Culling matches on both renderers whether or not the viewport mirrors y.
#[test]
fn culling_keeps_the_faces_the_rasterizer_keeps() {
    const VIEWPORT_TRANSFORM: u32 = 0x280;
    const CULL: u32 = 0x646;
    const FRONT_FACE: u32 = 0x647;
    const CULL_FACE: u32 = 0x648;
    const CW: u32 = 0x900;
    const CCW: u32 = 0x901;
    const BACK: u32 = 0x405;
    let set_up = |mirrored: bool, front: u32| {
        move |h: &mut Harness| {
            h.triangle([0.0, 1.0, 0.0, 1.0]);
            let (w, height) = (
                testing::TARGET_WIDTH as f32 / 2.0,
                testing::TARGET_HEIGHT as f32 / 2.0,
            );
            let scale_y = if mirrored { -height } else { height };
            for (i, value) in [w, scale_y, 0.5, w, height, 0.5].into_iter().enumerate() {
                h.engine
                    .regs
                    .set(VIEWPORT_TRANSFORM + i as u32, value.to_bits());
            }
            h.engine.regs.set(CULL, 1);
            h.engine.regs.set(FRONT_FACE, front);
            h.engine.regs.set(CULL_FACE, BACK);
        }
    };
    for mirrored in [true, false] {
        // One winding keeps the triangle and the other culls it.
        let drawn = [CW, CCW].map(|front| {
            let mut h = Harness::new();
            set_up(mirrored, front)(&mut h);
            h.draw_with(&mut Software).expect("the draw");
            h.target().iter().any(|&c| c != 0)
        });
        assert_ne!(drawn[0], drawn[1], "mirrored={mirrored}: {drawn:?}");
        for front in [CW, CCW] {
            agrees(set_up(mirrored, front));
        }
    }
}

/// A bindless `tex.b` resolves its handle from the constant word the shader loaded.
#[test]
fn a_bindless_texture_is_the_one_the_rasterizer_samples() {
    // Pixel centres fall a quarter or three quarters into a texel.
    let set_up = |h: &mut Harness| {
        h.bindless_texture();
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
    };
    let new = || Harness::with_fragment_shader(testing::bindless_fragment_shader());

    // The reference must be the image first.
    let mut h = new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    let size = testing::BINDLESS_TEXTURE_SIZE;
    let texels: Vec<u32> = (0..size * size)
        .map(|i| testing::bindless_texel(i % size, i / size))
        .collect();
    let drawn: std::collections::BTreeSet<u32> =
        h.target().into_iter().filter(|&c| c != 0).collect();
    assert!(drawn.len() >= 8, "only {drawn:x?} was drawn");
    assert!(
        drawn.iter().all(|c| texels.contains(c)),
        "{drawn:x?} is not all texels"
    );

    agrees_shading(new, |_| {}, set_up);
}

#[test]
fn a_depth_tested_draw_writes_the_same_depth_the_rasterizer_writes() {
    // The depth functions titles use. Colours are ones and zeros since `mufu rcp` and
    // WGSL division differ by a rounding step.
    for (func, passes) in [
        (0x0201, false),
        (0x0203, false),
        (0x0204, true),
        (0x0207, true),
    ] {
        let set_up = move |h: &mut Harness| {
            h.depth_target(func);
            h.triangle([1.0, 0.0, 1.0, 1.0]);
        };
        agrees(set_up);
        // The surface starts at 0 and the triangle sits at 0.5 (Z24 0x800000).
        let mut h = Harness::new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        let (colour, depth) = if passes {
            (0xffff_00ff, 0x8000_0000)
        } else {
            (0, 0)
        };
        assert_eq!(h.texel(1, 1), colour, "func {func:#x}: colour");
        assert_eq!(h.depth()[17], depth, "func {func:#x}: depth");
    }
}

/// A depth surface smaller than the colour target confines the draw on both renderers.
#[test]
fn a_depth_surface_smaller_than_the_colour_target_confines_the_draw() {
    // `Always` with writes on still reaches the depth surface.
    let set_up = |h: &mut Harness| {
        h.depth_target_sized(0x0207, 8, 4);
        h.triangle([1.0, 0.0, 1.0, 1.0]);
    };
    agrees(set_up);

    // (9, 1) is inside the triangle and outside the depth surface, (1, 1) inside both.
    let mut h = Harness::new();
    let (inside, outside) = (h.texel(1, 1), h.texel(9, 1));
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_ne!(h.texel(1, 1), inside, "drawn where both surfaces exist");
    assert_eq!(h.texel(9, 1), outside, "untouched past the depth surface");
}

/// Two draws into a colour target larger than their depth surface share one scratch texture
/// and one pass on the device, and the second keeps what the first drew.
#[test]
fn draws_into_a_colour_target_larger_than_their_depth_surface_keep_each_other() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::new();
        // What neither draw covers has to come through from the surface.
        let texels = u64::from(testing::TARGET_WIDTH * testing::TARGET_HEIGHT);
        for texel in 0..texels {
            h.vmm
                .write_u32(&h.mem, h.base + texel * 4, 0x4433_2211)
                .unwrap();
        }
        h.depth_target_sized(0x0207, 8, 4);
        // Two corners of the 8x4 depth surface, leaving texels between them undrawn.
        let corner = |h: &mut Harness, x: f32, color: [f32; 4]| {
            h.write_vertex(0, [x, 1.0, 0.0, 1.0], color);
            h.write_vertex(1, [x + 0.25, 1.0, 0.0, 1.0], color);
            h.write_vertex(2, [x, 0.5, 0.0, 1.0], color);
        };
        corner(&mut h, -1.0, [1.0, 0.0, 1.0, 1.0]);
        let second = |h: &mut Harness| corner(h, -0.25, [0.0, 1.0, 0.0, 1.0]);
        match gpu {
            Some(gpu) => {
                h.draw_with(&mut *gpu).expect("the first draw");
                second(&mut h);
                h.draw_with(&mut *gpu).expect("the second draw");
                h.flush_with(gpu);
            }
            None => {
                h.draw_with(&mut Software).expect("the first draw");
                second(&mut h);
                h.draw_with(&mut Software).expect("the second draw");
            }
        }
        h.target()
    };
    let want = build(None);
    let inside: Vec<u32> = (0..4)
        .flat_map(|y| (0..8).map(move |x| (y * testing::TARGET_WIDTH + x) as usize))
        .map(|at| want[at])
        .collect();
    let kept = inside.iter().filter(|&&t| t == 0x4433_2211).count();
    assert!(
        kept > 0 && kept + 2 <= inside.len(),
        "the draws should leave some texels of the depth surface's extent: {inside:x?}"
    );
    let got = build(Some(&mut gpu));
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    assert_eq!(
        gpu.colour_scratches.len(),
        1,
        "each draw made its own scratch"
    );
    assert_eq!(
        gpu.pass_splits.get("renders to a copy of its target"),
        Some(&1),
        "the second draw opened a pass of its own"
    );
    assert_eq!(got, want, "the colour surface differs");
}

/// A clear and a draw on a depth surface larger than the colour target share one cropped
/// hold on the device, and what lies outside the colour target's extent stays as it was.
#[test]
fn a_depth_clear_and_draw_beside_a_smaller_colour_target_agree() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::new();
        h.depth_target_sized(0x0201, width * 2, height * 2);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        // The clear covers the colour target's extent, not the whole depth surface.
        h.engine.regs.set(0x3FD, width << 16);
        h.engine.regs.set(0x3FE, height << 16);
        h.triangle([1.0, 0.0, 1.0, 1.0]);
        let layout = h.engine.depth_target().unwrap().expect("bound").layout;
        let addr = h.base + 0x1000;
        let mut ctx = h.ctx();
        for y in 0..height * 2 {
            for x in 0..width * 2 {
                let at = addr + u64::from(layout.offset(x * 4, y, width * 2 * 4));
                let seed = y
                    .wrapping_mul(0x101)
                    .wrapping_add(x.wrapping_mul(0x1357_9bdf));
                ctx.write_u32(at, seed | 0x11).unwrap();
            }
        }
        match gpu {
            Some(gpu) => {
                h.clear_depth_with(gpu).expect("the clear");
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => {
                h.clear_depth_with(&mut Software).expect("the clear");
                h.draw_with(&mut Software).expect("the draw");
            }
        }
        (h.target(), h.depth())
    };
    let want = build(None);
    let before = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, before,
        "a clear or the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected a pass");
    assert_eq!(got.0, want.0, "the colour surface differs");
    assert_eq!(got.1, want.1, "the depth surface differs");
}

#[test]
fn a_depth_only_pass_still_writes_depth() {
    // No colour target at all; the fragment shader still runs.
    let set_up = |h: &mut Harness| {
        h.depth_target(0x0207);
        // Unbind colour target 0: an address of zero is no surface.
        h.engine.regs.set(0x200, 0);
        h.engine.regs.set(0x201, 0);
        h.triangle([1.0, 1.0, 1.0, 1.0]);
    };
    agrees(set_up);
    let mut h = Harness::new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.depth()[17], 0x8000_0000, "depth 0.5 at (1, 1)");
}

#[test]
fn a_draw_with_only_an_unused_depth_surface_runs_on_the_device() {
    // Depth bound and tested, written by nothing.
    let set_up = |h: &mut Harness| {
        h.depth_target(0x0207);
        h.engine.regs.set(testing::DEPTH_TEST_ENABLE, 0);
        h.engine.regs.set(testing::DEPTH_WRITE_ENABLE, 0);
        h.engine.regs.set(0x200, 0);
        h.engine.regs.set(0x201, 0);
        h.triangle([1.0, 1.0, 1.0, 1.0]);
    };
    agrees(set_up);
    let mut h = Harness::new();
    set_up(&mut h);
    let before = h.depth();
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.depth(), before, "the draw changed the depth surface");
}

#[test]
fn a_triangle_fan_is_assembled_the_way_the_rasterizer_assembles_one() {
    // Fans go through `raster::assemble` on both renderers.
    for primitive in [6, 9] {
        // A quad as a four-vertex fan: a list or strip would leave (0, 7) bare.
        let set_up = move |h: &mut Harness| {
            h.engine.last_draw.primitive = primitive;
            h.engine.last_draw.count = 4;
            let limit = h.vertices() as u32 + 4 * 32 - 1;
            h.engine.regs.set(0x7C1, limit);
            h.depth_target(0x0207);
            let colour = [1.0, 0.0, 1.0, 1.0];
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], colour);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], colour);
            h.write_vertex(2, [1.0, -1.0, 0.0, 1.0], colour);
            h.write_vertex(3, [-1.0, -1.0, 0.0, 1.0], colour);
        };
        agrees(set_up);
        let mut h = Harness::new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        assert_eq!(h.texel(0, 7), 0xffff_00ff, "primitive {primitive}");
    }
}

#[test]
fn an_instanced_array_reads_this_instance_and_not_the_first() {
    // An instanced array's single uploaded element needs a zero stride.
    for instance in [0, 1, 2] {
        agrees(move |h| {
            h.depth_target(0x0207);
            h.triangle([0.0, 0.0, 0.0, 1.0]);
            h.instanced_colour(
                instance,
                &[
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                ],
            );
        });
    }
}

/// Draw `set_up` as instance `first`, then as the next instance after `between`, on both
/// renderers.
fn two_instances_from(
    first: u32,
    set_up: impl Fn(&mut Harness),
    between: impl Fn(&mut Harness),
) -> (super::Gpu, Vec<u32>, Vec<u32>) {
    let (_serial, mut gpu) = device().expect("a device");
    let draws = |h: &mut Harness, renderer: &mut dyn Renderer| {
        set_up(h);
        h.engine.set_instance_id(first);
        h.draw_with(renderer).expect("the first instance");
        between(h);
        h.engine.set_instance_id(first + 1);
        h.draw_with(renderer).expect("the next instance");
    };
    let mut h = Harness::new();
    draws(&mut h, &mut Software);
    let want = h.target();
    let mut h = Harness::new();
    draws(&mut h, &mut gpu);
    h.flush_with(&mut gpu);
    let got = h.target();
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    (gpu, want, got)
}

fn two_instances(
    set_up: impl Fn(&mut Harness),
    between: impl Fn(&mut Harness),
) -> (super::Gpu, Vec<u32>, Vec<u32>) {
    two_instances_from(0, set_up, between)
}

#[test]
fn the_next_instance_of_a_draw_widens_its_draw_call() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = two_instances(
        |h| {
            h.depth_target(0x0207);
            h.triangle([1.0, 0.0, 0.0, 1.0]);
        },
        |_| {},
    );
    assert_eq!(got, want, "the colour surface differs");
    assert_eq!(
        gpu.instances_merged, 1,
        "instance 1 widened instance 0's call"
    );
}

#[test]
fn instances_reading_an_instanced_array_share_a_draw_call_and_each_read_their_own_element() {
    if device().is_none() {
        return;
    }
    const RED: u32 = 0xff00_00ff;
    const GREEN: u32 = 0xff00_ff00;
    const BLUE: u32 = 0xffff_0000;
    const WHITE: u32 = 0xffff_ffff;
    let colours = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
    ];
    // Always lets the later instance win, and greater, over a depth surface of zeros, the
    // earlier one, so each instance's element is seen; starting at 2 puts unread elements
    // before the first.
    for (first, compare, wins, loses) in [
        (0, 0x0207, GREEN, RED),
        (0, 0x0204, RED, GREEN),
        (2, 0x0207, WHITE, BLUE),
        (2, 0x0204, BLUE, WHITE),
    ] {
        let (gpu, want, got) = two_instances_from(
            first,
            |h| {
                h.depth_target(compare);
                h.triangle([0.0, 0.0, 0.0, 1.0]);
                h.instanced_colour(first, &colours);
            },
            |_| {},
        );
        assert_eq!(
            got, want,
            "the colour surface differs from instance {first}"
        );
        assert_eq!(gpu.instances_merged, 1, "one call from instance {first}");
        assert!(got.contains(&wins), "{wins:#x} from instance {first}");
        assert!(!got.contains(&loses), "{loses:#x} from instance {first}");
    }
}

/// Write `method` through the engine, as a pushbuffer would.
fn engine_write(h: &mut Harness, method: u32, arg: u32) {
    let mut ctx = switch_core::gpu::exec::ExecCtx {
        mem: &h.mem,
        vmm: &h.vmm,
        as_id: h.as_id,
        host1x: &mut h.host1x,
        stats: &mut h.stats,
        trace: false,
    };
    h.engine
        .write(method, arg, true, &mut ctx)
        .expect("the method write");
}

const INSTANCE_COLOURS: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
];

#[test]
fn instances_after_the_first_are_drawn_without_being_prepared_again() {
    if device().is_none() {
        return;
    }
    let (_serial, mut gpu) = device().expect("a device");
    let draws = |h: &mut Harness, renderer: &mut dyn Renderer| {
        h.depth_target(0x0207);
        h.triangle([0.0, 0.0, 0.0, 1.0]);
        h.instanced_colour(0, &INSTANCE_COLOURS);
        for instance in 0..3 {
            h.engine.set_instance_id(instance);
            h.draw_with(renderer).expect("the instance");
        }
    };
    let mut h = Harness::new();
    draws(&mut h, &mut Software);
    let want = h.target();
    let mut h = Harness::new();
    draws(&mut h, &mut gpu);
    h.flush_with(&mut gpu);
    let got = h.target();
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    assert_eq!(got, want, "the colour surface differs");
    // Always lets the last instance win, so its own element is the one seen.
    assert!(got.contains(&0xffff_0000), "the third instance's blue");
    assert_eq!(gpu.instances_merged, 2);
    assert_eq!(gpu.instances_continued, 2);
}

#[test]
fn a_register_changed_between_instances_has_the_next_one_prepared_again() {
    if device().is_none() {
        return;
    }
    // Moving the instanced array a whole element on has the next instance read the element
    // after its own, which a continued instance would miss.
    let element = 16;
    let (gpu, want, got) = two_instances(
        |h| {
            h.depth_target(0x0207);
            h.triangle([0.0, 0.0, 0.0, 1.0]);
            h.instanced_colour(0, &INSTANCE_COLOURS);
        },
        |h| {
            let start = h.engine.vertex_array(1).start + element;
            engine_write(h, 0x706, start as u32);
        },
    );
    assert_eq!(got, want, "the colour surface differs");
    assert!(
        got.contains(&0xffff_0000),
        "instance 1 read the third element"
    );
    assert_eq!(gpu.instances_continued, 0);
}

#[test]
fn a_register_rewritten_with_its_value_between_instances_still_continues_the_draw() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = two_instances(
        |h| {
            h.depth_target(0x0207);
            h.triangle([0.0, 0.0, 0.0, 1.0]);
            h.instanced_colour(0, &INSTANCE_COLOURS);
        },
        |h| {
            let start = h.engine.vertex_array(1).start;
            engine_write(h, 0x706, start as u32);
        },
    );
    assert_eq!(got, want, "the colour surface differs");
    assert!(
        got.contains(&0xff00_ff00),
        "instance 1 read its own element"
    );
    assert_eq!(gpu.instances_continued, 1);
}

#[test]
fn guest_memory_written_between_instances_has_the_next_one_prepared_again() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = two_instances(
        |h| {
            h.depth_target(0x0207);
            h.triangle([0.0, 0.0, 0.0, 1.0]);
            h.instanced_colour(0, &INSTANCE_COLOURS);
        },
        // The vertices every instance shares, moved off the upper left.
        |h| {
            h.write_vertex(0, [1.0, -1.0, 0.0, 1.0], [0.0; 4]);
        },
    );
    assert_eq!(got, want, "the colour surface differs");
    assert_eq!(gpu.instances_continued, 0);
}

#[test]
fn an_instance_with_other_vertices_keeps_its_own_draw_call() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = two_instances(
        |h| {
            h.depth_target(0x0207);
            h.triangle([1.0, 0.0, 0.0, 1.0]);
        },
        |h| h.triangle([0.0, 0.0, 1.0, 1.0]),
    );
    assert_eq!(got, want, "the colour surface differs");
    assert_eq!(
        gpu.instances_merged, 0,
        "the vertices changed between the instances"
    );
}

#[test]
fn a_zero_stride_array_feeds_every_vertex_its_one_element() {
    let set_up = |h: &mut Harness| {
        h.depth_target(0x0207);
        h.triangle([1.0, 0.0, 0.0, 1.0]);
        h.shared_colour([0.0, 1.0, 0.0, 1.0]);
    };
    agrees(set_up);
    let mut h = Harness::new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xff00_ff00, "green from the shared element");
}

#[test]
fn a_bgra_attribute_is_swapped_the_way_the_rasterizer_swaps_one() {
    // Red and blue tell a BGRA swap apart.
    let set_up = |h: &mut Harness| {
        h.depth_target(0x0207);
        h.triangle([1.0, 0.0, 0.0, 1.0]);
        let raw = h.engine.regs.get(0x459);
        h.engine.regs.set(0x459, raw | 1 << 31);
    };
    agrees(set_up);
    let mut h = Harness::new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.texel(1, 1), 0xffff_0000, "red arrives as blue");
}

/// With late readbacks, the frame after a fallback and those following go to the rasterizer.
#[test]
fn a_frame_the_device_cannot_finish_is_a_frame_it_does_not_start() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // What a browser teaches it on its first present.
    gpu.deferred_readbacks = true;
    let colour = [1.0f32, 0.0, 1.0, 1.0];

    let mut h = Harness::new();
    h.triangle(colour);
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    assert!(!gpu.software_frame, "nothing has fallen back yet");
    // A line loop must fall back.
    h.engine.last_draw.primitive = 2;
    // The rasterizer refuses it too; the fallback is what is under test.
    let _ = h.draw_with(&mut gpu);
    assert!(
        gpu.fell_back_this_frame,
        "a line loop should not have been expressible"
    );

    // The next frame's clear is where that becomes a decision.
    h.engine.last_draw.primitive = 4;
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    assert!(
        gpu.software_frame,
        "the frame after a fallback is the rasterizer's"
    );
    let drawn = gpu.drawn;
    h.draw_with(&mut gpu).expect("the draw");
    assert_eq!(
        gpu.drawn, drawn,
        "a draw ran on the device in a rasterizer's frame"
    );

    // Read before anything clears it again.
    let got = h.target();
    let mut want = Harness::new();
    want.triangle(colour);
    want.clear_with(&mut Software, [true; 4])
        .expect("the clear");
    want.draw_with(&mut Software).expect("the draw");
    assert_eq!(got, want.target());

    // One clean frame releases the latch the first time.
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    assert!(
        !gpu.software_frame,
        "a clean frame did not release the latch"
    );
    assert_eq!(gpu.unlatched, 1);
}

/// Forcing the rasterizer holds it through clean frames, and the same frame matches the reference.
#[test]
fn forced_software_draws_the_rasterizers_frame_however_clean() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let colour = [0.0f32, 1.0, 0.0, 1.0];
    let mut h = Harness::new();
    h.triangle(colour);
    Renderer::force_software(&mut gpu, true);
    for _ in 0..3 {
        h.clear_with(&mut gpu, [true; 4]).expect("the clear");
        let drawn = gpu.drawn;
        h.draw_with(&mut gpu).expect("the draw");
        assert_eq!(gpu.drawn, drawn, "a draw ran on the device while forced");
        assert!(gpu.software_frame, "a clean frame released a forced latch");
    }
    let got = h.target();
    let mut want = Harness::new();
    want.triangle(colour);
    want.clear_with(&mut Software, [true; 4])
        .expect("the clear");
    want.draw_with(&mut Software).expect("the draw");
    assert_eq!(got, want.target());

    Renderer::force_software(&mut gpu, false);
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    h.draw_with(&mut gpu).expect("the draw");
    assert!(!gpu.software_frame);
    assert_eq!(gpu.drawn, 1, "the device has the frames back");
}

/// The latch holds through unrunnable frames, releases after a clean one, and doubles each relatch.
#[test]
fn the_latch_lets_go_after_clean_frames_and_waits_longer_each_time() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.deferred_readbacks = true;
    let mut h = Harness::new();
    h.triangle([1.0, 0.0, 1.0, 1.0]);
    // A line loop has no pipeline, so the device and the check refuse it.
    let line_loop = |h: &mut Harness, gpu: &mut super::Gpu| {
        h.engine.last_draw.primitive = 2;
        let _ = h.draw_with(gpu);
        h.engine.last_draw.primitive = 4;
    };
    let frame = |h: &mut Harness, gpu: &mut super::Gpu| {
        h.clear_with(gpu, [true; 4]).expect("the clear");
    };

    frame(&mut h, &mut gpu);
    line_loop(&mut h, &mut gpu);
    frame(&mut h, &mut gpu);
    assert!(gpu.software_frame, "a fallback did not latch");

    line_loop(&mut h, &mut gpu);
    frame(&mut h, &mut gpu);
    assert!(
        gpu.software_frame,
        "released after a frame the device could not have drawn"
    );

    // Nothing drawn is nothing learned.
    frame(&mut h, &mut gpu);
    assert!(gpu.software_frame, "released after a frame with no draws");

    h.draw_with(&mut gpu).expect("the draw");
    frame(&mut h, &mut gpu);
    assert!(!gpu.software_frame, "a clean frame did not release it");

    // Falling back again closes it, and the next release waits for two.
    line_loop(&mut h, &mut gpu);
    frame(&mut h, &mut gpu);
    assert!(gpu.software_frame, "a second fallback did not latch");
    assert_eq!(gpu.clean_frames_needed, 2);
    h.draw_with(&mut gpu).expect("the draw");
    frame(&mut h, &mut gpu);
    assert!(gpu.software_frame, "released after one of two clean frames");
    h.draw_with(&mut gpu).expect("the draw");
    frame(&mut h, &mut gpu);
    assert!(!gpu.software_frame, "two clean frames did not release it");
    assert_eq!(gpu.unlatched, 2);
}

/// A points draw that only stores, under a fragment program that writes no colour, runs on
/// the rasterizer without changing a render target, so it neither counts as a fallback nor
/// hands the frames over.
#[test]
fn a_store_only_points_draw_lands_without_latching_the_frame() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.deferred_readbacks = true;
    let mut h = Harness::with_fragment_shader(testing::with_output_map(
        0,
        testing::two_colour_fragment_body(),
    ));
    let dest = h.base + 0x1000;
    h.set_vertex_shader(&testing::vertex_id_store_shader(dest));
    h.engine.last_draw.primitive = 0;

    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    let fallbacks = gpu.fallbacks;
    h.draw_with(&mut gpu).expect("the draw");
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "counted as a fallback: {:?}",
        gpu.last_fallback
    );
    assert_eq!(
        h.vmm.read_u32(&h.mem, dest).unwrap(),
        2,
        "the last vertex's store"
    );
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    assert!(
        !gpu.software_frame,
        "the store-only draw latched the frames"
    );
}

/// A tall image sampled over eight rows starting at `first` (past the end where it
/// repeats), by both renderers: they must agree and the device must draw it.
fn folded_image_agrees(repeat: bool, first: impl Fn(u32) -> u32, wanted: impl Fn(u32) -> [u32; 2]) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let max = gpu.device.limits().max_texture_dimension_2d;
    let (width, height) = (8u32, max + 8);
    let first = first(max);
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let bytes = width * height * 4;
        h.mem
            .map_zero(0x7100_0000, u64::from(bytes))
            .expect("room for the image");
        let image = h
            .vmm
            .map(0x7100_0000, u64::from(bytes), 2, 0, 0x1000, 0, 0)
            .expect("a GPU mapping");
        let tic = h.base + 0x1400 + 32;
        let tsc = h.base + 0x1480 + 32;
        let mut ctx = h.ctx();
        for y in 0..height {
            for x in 0..width {
                // The row in the low half, so a pixel says which row it sampled.
                let texel = (y & 0xffff) | (x * 30) << 16 | 0xff << 24;
                ctx.write_u32(image + u64::from((y * width + x) * 4), texel)
                    .unwrap();
            }
        }
        // The fixture's descriptor, pointed at the tall image.
        ctx.write_u32(tic + 4, image as u32).unwrap();
        ctx.write_u32(tic + 8, (image >> 32) as u32 | (2 << 21))
            .unwrap();
        ctx.write_u32(tic + 12, width * 4 / 32).unwrap();
        ctx.write_u32(tic + 16, (width - 1) | (1 << 23)).unwrap();
        ctx.write_u32(tic + 20, height - 1).unwrap();
        // Clamped to the edge on u and p; v repeats or clamps.
        let wrap_v = if repeat { 0 } else { 2 };
        ctx.write_u32(tsc, 2 | (wrap_v << 3) | (2 << 6)).unwrap();
        // Pixel row p samples image row first + p.
        let (top, bottom) = (
            first as f32 / height as f32,
            (first + 8) as f32 / height as f32,
        );
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, top, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, top, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, bottom, 0.0, 1.0]);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        h.target()
    };
    let want = build(None);
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    let rows: std::collections::BTreeSet<u32> = want
        .iter()
        .filter(|&&c| c != 0)
        .map(|c| c & 0xffff)
        .collect();
    for row in wanted(max) {
        assert!(rows.contains(&row), "row {row} unsampled: {rows:?}");
    }
    assert_eq!(got, want, "the folded image sampled differently");
}

/// An image taller than the device allows is folded into layers and samples what the
/// rasterizer samples, across the seam between two tiles too (Nintendo Switch Sports'
/// 1024x32768 glyph atlas).
#[test]
fn an_image_taller_than_the_device_allows_samples_what_the_rasterizer_samples() {
    // The seam is row `max - 1`, the first tile's last and the second's first.
    folded_image_agrees(false, |max| max - 4, |max| [max - 2, max]);
}

/// A repeating tall image wraps from its last row to its first, as the glyph atlas does.
#[test]
fn a_repeating_tall_image_wraps_from_its_last_row_to_its_first() {
    // The image is `max + 8` rows tall; eight rows from four before its end.
    folded_image_agrees(true, |max| max + 4, |max| [max + 7, 0]);
}

/// A clear of a target the device cannot hold, overlapping nothing it holds, runs on
/// the rasterizer without counting as a fallback or handing the frames over.
#[test]
fn a_clear_the_device_cannot_hold_does_not_latch_the_frames() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.deferred_readbacks = true;
    // WebGPU cannot render into `R8_SNORM`.
    let r8_snorm = |h: &mut Harness| {
        h.engine.regs.set(0x204, 0xF4);
        for (i, value) in [0.6f32, 0.0, 0.0, 0.0].into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, value.to_bits());
        }
    };
    let mut h = Harness::new();
    r8_snorm(&mut h);
    let fallbacks = gpu.fallbacks;
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "counted as a fallback: {:?}",
        gpu.last_fallback
    );

    let mut want = Harness::new();
    r8_snorm(&mut want);
    want.clear_with(&mut Software, [true; 4])
        .expect("the clear");
    assert_eq!(h.target(), want.target());

    h.clear_with(&mut gpu, [true; 4])
        .expect("the next frame's clear");
    assert!(!gpu.software_frame, "the clear latched the frames");
}

#[test]
fn a_clear_writes_what_the_rasterizer_would_have_written() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    for channels in [[true; 4], [true, false, true, false], [false; 4]] {
        let build = |gpu: Option<&mut super::Gpu>| {
            let mut h = Harness::new();
            // A channel in each of the four so a masked clear has one to leave alone.
            // No 0.5: the two renderers round 127.5 differently.
            h.engine.regs.set(0x360, 0.0f32.to_bits());
            h.engine.regs.set(0x361, 0.2f32.to_bits());
            h.engine.regs.set(0x362, 0.6f32.to_bits());
            h.engine.regs.set(0x363, 1.0f32.to_bits());
            match gpu {
                Some(gpu) => {
                    h.clear_with(gpu, channels).expect("the clear");
                    h.flush_with(gpu);
                }
                None => h.clear_with(&mut Software, channels).expect("the clear"),
            }
            h.target()
        };
        let want = build(None);
        let before = gpu.fallbacks;
        let got = build(Some(&mut gpu));
        assert_eq!(
            gpu.fallbacks, before,
            "the clear fell back: {:?}",
            gpu.last_fallback
        );
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(gpu.device_error(), None, "the device rejected the clear");
        assert_eq!(got, want, "a clear of channels {channels:?}");
    }
}

/// Draw a triangle indexed through three 16-bit indices, either directly or, with `held`,
/// indirect from arguments held on the device over stale guest words that would draw nothing.
fn indexed_triangle(gpu: Option<&mut super::Gpu>, held: Option<[u32; 5]>) -> (Vec<u32>, bool) {
    indexed_triangle_to(gpu, held, None)
}

/// [`indexed_triangle`] with the index buffer's last byte at `last`, or just after the three.
fn indexed_triangle_to(
    gpu: Option<&mut super::Gpu>,
    held: Option<[u32; 5]>,
    last: Option<u64>,
) -> (Vec<u32>, bool) {
    use switch_core::gpu::engine::threed::DrawCall;
    let mut h = Harness::new();
    h.depth_target(0x0207);
    h.triangle([1.0, 0.0, 0.0, 1.0]);
    let indices = h.base + 0x3000;
    let (args, constants) = (h.base + 0x3400, h.base + 0x3800);
    {
        let mut ctx = h.ctx();
        for (i, index) in [0u16, 1, 2].into_iter().enumerate() {
            ctx.write_run(indices + i as u64 * 2, &index.to_le_bytes())
                .unwrap();
        }
        ctx.write_run(args, &[0; 20]).unwrap();
    }
    let end = last.unwrap_or(indices + 5);
    for (reg, value) in [
        (0x5F2, (indices >> 32) as u32),
        (0x5F3, indices as u32),
        (0x5F4, (end >> 32) as u32),
        (0x5F5, end as u32),
        (0x5F6, 1),
    ] {
        h.engine.regs.set(reg, value);
    }
    // An indirect draw's count spans what the engine says may hold indices.
    let count = match last {
        Some(_) => {
            let span = switch_core::gpu::upload::indirect_span(indices, end, &h.ctx())
                .expect("the index buffer is mapped");
            (span / 2) as u32
        }
        None => 3,
    };
    h.engine.last_draw = DrawCall {
        primitive: 4,
        first: 0,
        count,
        indexed: true,
        index_format: 1,
        base_vertex: 0,
        indirect: held.is_some(),
    };
    let drew = match (gpu, held) {
        (Some(gpu), Some(words)) => {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            gpu.enter_space(h.as_id);
            gpu.hold_global(args, &bytes);
            let mut ctx = switch_core::gpu::exec::ExecCtx {
                mem: &h.mem,
                vmm: &h.vmm,
                as_id: h.as_id,
                host1x: &mut h.host1x,
                stats: &mut h.stats,
                trace: false,
            };
            let drew = gpu
                .draw_indexed_indirect(&h.engine, args, constants, &mut ctx)
                .unwrap();
            h.flush_with(gpu);
            drew
        }
        (Some(gpu), None) => {
            h.draw_with(gpu).unwrap();
            h.flush_with(gpu);
            true
        }
        (None, _) => {
            h.draw_with(&mut Software).unwrap();
            true
        }
    };
    (h.target(), drew)
}

#[test]
fn an_indirect_draw_from_held_arguments_draws_what_the_direct_draw_does() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (want, _) = indexed_triangle(None, None);
    let (got, drew) = indexed_triangle(Some(&mut gpu), Some([3, 1, 0, 0, 0]));
    assert!(drew, "declined: {:?}", gpu.reasons);
    assert_eq!(gpu.indirect_draws, 1);
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the draw");
    assert!(want.contains(&0xff00_00ff), "the reference draws red");
    assert_eq!(got, want, "the colour surface differs");
}

#[test]
fn an_indirect_draw_whose_index_pool_reaches_its_held_arguments_still_draws() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (want, _) = indexed_triangle(None, None);
    // Nintendo's drivers leave the last index byte at the top of the address space, so the
    // pool runs on into the buffer holding the arguments.
    let (got, drew) =
        indexed_triangle_to(Some(&mut gpu), Some([3, 1, 0, 0, 0]), Some(0xFF_FFFF_FFFF));
    assert!(drew, "declined: {:?}", gpu.reasons);
    assert_eq!(got, want, "the colour surface differs");
}

#[test]
fn an_indirect_draw_counts_its_indices_from_the_held_arguments() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // No indices drawn: what the held words say, not the whole buffer the upload covers.
    let (got, drew) = indexed_triangle(Some(&mut gpu), Some([0, 1, 0, 0, 0]));
    assert!(drew, "declined: {:?}", gpu.reasons);
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the draw");
    assert!(
        !got.contains(&0xff00_00ff),
        "it drew indices the arguments did not count"
    );
}

/// After a frame that leaves both targets held, clear the colour target whole, and the depth
/// target when `depth` is set, then draw a triangle into them, on both renderers.
fn clear_then_draw(depth: bool) -> (super::Gpu, Vec<u32>, Vec<u32>) {
    let (_serial, mut gpu) = device().expect("a device");
    let set_up = |h: &mut Harness| {
        // Greater: only what is nearer than the cleared depth shows. Without one, nothing the
        // flush wrote back has to go up again before the draw.
        if depth {
            h.depth_target(0x0204);
        }
        h.engine.regs.set(0x364, 0.25f32.to_bits());
        for (i, value) in [0.0f32, 0.2, 0.6, 1.0].into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, value.to_bits());
        }
        h.triangle([1.0, 0.0, 0.0, 1.0]);
    };
    let frame = |h: &mut Harness, renderer: &mut dyn Renderer| {
        h.clear_with(renderer, [true; 4]).expect("the colour clear");
        if depth {
            h.clear_depth_with(renderer).expect("the depth clear");
        }
        h.draw_with(renderer).expect("the draw");
    };
    let mut h = Harness::new();
    set_up(&mut h);
    h.draw_with(&mut Software).expect("the frame before");
    frame(&mut h, &mut Software);
    let want = h.target();
    let mut h = Harness::new();
    set_up(&mut h);
    // Flushed, so the frame after begins with both targets held and no pass open.
    h.draw_with(&mut gpu).expect("the frame before");
    h.flush_with(&mut gpu);
    frame(&mut h, &mut gpu);
    h.flush_with(&mut gpu);
    let got = h.target();
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the frame");
    (gpu, want, got)
}

#[test]
fn a_whole_clear_is_made_by_the_pass_of_the_draw_after_it() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = clear_then_draw(false);
    assert_eq!(got, want, "the colour surface differs");
    assert_eq!(gpu.clears_folded, 1, "the draw's pass made the clear");
}

#[test]
fn whole_colour_and_depth_clears_are_both_made_by_the_next_pass() {
    if device().is_none() {
        return;
    }
    let (gpu, want, got) = clear_then_draw(true);
    assert_eq!(got, want, "the colour surface differs");
    assert_eq!(gpu.clears_folded, 2, "the draw's pass made both clears");
}

#[test]
fn an_attribute_the_draw_binds_nothing_to_reads_what_the_rasterizer_reads() {
    // Fixed attributes get a constant buffer rather than falling back.
    agrees(|h| {
        h.depth_target(0x0207);
        h.triangle([1.0, 1.0, 1.0, 1.0]);
        // VertexAttribState[1], the colour: fixed, so no buffer feeds it.
        let raw = h.engine.regs.get(0x459);
        h.engine.regs.set(0x459, raw | 1 << 6);
    });
}

/// Every multisample mode; `4x4` takes the expanded route and `2x2` the device's.
#[test]
fn a_multisampled_draw_reaches_the_same_texels_the_rasterizer_reaches() {
    for (mode, x, y) in [(1, 2, 1), (2, 2, 2), (3, 4, 2), (6, 4, 4)] {
        compare(mode, x, y, |_| {});
    }
}

/// The device multisampling route: fully covered pixels match, edges may differ.
#[test]
fn the_device_route_agrees_wherever_an_edge_is_not() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.set_device_msaa(true);
    let colour = [1.0f32, 1.0, 1.0, 1.0];
    let mut ran = 0;
    for (mode, x, y) in [(1, 2, 1), (2, 2, 2), (3, 4, 2), (6, 4, 4)] {
        let build = |gpu: Option<&mut super::Gpu>| {
            let mut h = Harness::new();
            h.multisample(mode, x, y);
            h.triangle(colour);
            match gpu {
                Some(gpu) => {
                    h.draw_with(gpu).expect("the draw");
                    h.flush_with(gpu);
                }
                None => h.draw_with(&mut Software).expect("the draw"),
            }
            h.target()
        };
        let want = build(None);
        let before = gpu.multisampled;
        let got = build(Some(&mut gpu));
        if gpu.multisampled == before {
            // Not offered, so it went the expanded way, already covered.
            continue;
        }
        ran += 1;
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(gpu.device_error(), None, "the device rejected the pass");
        let width = switch_core::gpu::testing::TARGET_WIDTH;
        for py in 0..switch_core::gpu::testing::TARGET_HEIGHT / y {
            for px in 0..width / x {
                let tile: Vec<u32> = (0..y)
                    .flat_map(|dy| (0..x).map(move |dx| (dx, dy)))
                    .map(|(dx, dy)| want[((py * y + dy) * width + px * x + dx) as usize])
                    .collect();
                if tile.iter().any(|&t| t != tile[0]) {
                    continue;
                }
                for (dx, dy) in (0..y).flat_map(|dy| (0..x).map(move |dx| (dx, dy))) {
                    let at = ((py * y + dy) * width + px * x + dx) as usize;
                    assert_eq!(
                        got[at], tile[0],
                        "mode {mode}: pixel ({px}, {py}) is not on an edge and differs"
                    );
                }
            }
        }
    }
    assert!(
        ran > 0,
        "this device offered none of the sample counts under test"
    );
}

#[test]
fn a_sample_mask_keeps_the_same_samples_on_the_device() {
    for (mode, x, y) in [(2, 2, 2), (6, 4, 4)] {
        for mask in [0b0001, 0b1010, 0b0110] {
            compare(mode, x, y, move |h| {
                h.engine.regs.set(testing::MULTISAMPLE_SAMPLE_MASK, mask);
            });
        }
    }
}

#[test]
fn alpha_to_coverage_keeps_the_same_samples_on_the_device() {
    // Alpha-to-coverage on the expanded route at 4x4, against the reference.
    for alpha in [0.0f32, 0.25, 0.5, 1.0] {
        compare(6, 4, 4, move |h| {
            h.engine.regs.set(testing::MULTISAMPLE_CONTROL, 1);
            let colour = [1.0, 1.0, 1.0, alpha];
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], colour);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], colour);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], colour);
        });
    }
}

/// `AntiAliasEnable` off over a multisampled surface: whole-pixel coverage.
#[test]
fn coverage_per_pixel_covers_whole_pixels_on_the_device_too() {
    for (mode, x, y) in [(1, 2, 1), (2, 2, 2), (6, 4, 4)] {
        compare(mode, x, y, |h| {
            h.engine.regs.set(testing::MULTISAMPLE_ENABLE, 0);
        });
    }
}

/// Every sample programmed to the pixel centre covers alike, which is whole-pixel coverage.
#[test]
fn samples_programmed_to_the_pixel_centre_run_on_the_device() {
    for (mode, x, y) in [(1, 2, 1), (2, 2, 2)] {
        compare(mode, x, y, |h| {
            for word in 0..4 {
                h.engine
                    .regs
                    .set(testing::MULTISAMPLE_SAMPLE_LOCATIONS + word, 0x8888_8888);
            }
        });
    }
}

/// Samples away from their texel centres: one draw per sample, the geometry moved onto it.
#[test]
fn programmed_sample_locations_reach_the_same_texels_the_rasterizer_reaches() {
    // `x | (y << 4)` in sixteenths of a pixel, four samples to a register.
    let rotated: &[u32] = &[0xEAA2_6E26];
    // A programmed 4x2 pattern.
    let jittered: &[u32] = &[0xB735_9D59, 0x1FFB_71D3];
    for (mode, x, y, words) in [(2, 2, 2, rotated), (3, 4, 2, jittered)] {
        compare(mode, x, y, |h| {
            for (i, &word) in words.iter().enumerate() {
                h.engine
                    .regs
                    .set(testing::MULTISAMPLE_SAMPLE_LOCATIONS + i as u32, word);
            }
        });
    }
}

#[test]
fn two_address_spaces_with_a_surface_at_one_address_keep_their_own() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut below = Harness::new();
    below.as_id = 1;
    below.triangle([1.0, 0.0, 0.0, 1.0]);
    let mut above = Harness::new();
    above.as_id = 2;
    above.triangle([0.0, 0.0, 1.0, 1.0]);
    let want = |h: &mut Harness| {
        h.draw_with(&mut Software).expect("the draw");
        h.target()
    };
    let (red, blue) = {
        let mut r = Harness::new();
        r.triangle([1.0, 0.0, 0.0, 1.0]);
        let mut b = Harness::new();
        b.triangle([0.0, 0.0, 1.0, 1.0]);
        (want(&mut r), want(&mut b))
    };

    below.draw_with(&mut gpu).expect("the first draw");
    above.draw_with(&mut gpu).expect("the second draw");
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    assert_eq!(gpu.drawn, 2, "a draw did not stay on the device");
    below.flush_with(&mut gpu);
    above.flush_with(&mut gpu);
    assert_eq!(
        below.target(),
        red,
        "the first address space lost its surface"
    );
    assert_eq!(
        above.target(),
        blue,
        "the second address space got the first's"
    );
}

/// Two presented frames drawn into one surface land in order, the second's pixels last.
#[test]
fn presented_frames_land_in_the_order_they_were_submitted() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.deferred_readbacks = true;
    gpu.defer_readbacks = true;
    let mut h = Harness::new();
    let submit = |h: &mut Harness, gpu: &mut super::Gpu, colour: [f32; 4]| {
        h.triangle(colour);
        h.clear_with(gpu, [true; 4]).expect("the clear");
        h.draw_with(gpu).expect("the draw");
        gpu.submit_frame(&mut h.ctx(), None).expect("the submit")
    };
    let first = submit(&mut h, &mut gpu, [1.0, 0.0, 0.0, 1.0]);
    let second = submit(&mut h, &mut gpu, [0.0, 0.0, 1.0, 1.0]);
    // `Done` landed within the call, as a fast device's readback can.
    let generation = |s| match s {
        Submit::Queued(g) => Some(g),
        Submit::Done => None,
        Submit::Full => panic!("two frames filled the readback queue"),
    };
    let (first, second) = (generation(first), generation(second));
    if let (Some(first), Some(second)) = (first, second) {
        assert!(
            second > first,
            "the second frame was queued before the first"
        );
    }
    let wanted = first.max(second).unwrap_or(0);

    let mut landed = 0;
    for _ in 0..10_000 {
        let now = gpu.frames_landed(&mut h.ctx()).expect("the landing");
        assert!(now >= landed, "a landed generation went back");
        landed = now;
        if landed >= wanted {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(landed >= wanted, "the readbacks never landed");
    let mut want = Harness::new();
    want.triangle([0.0, 0.0, 1.0, 1.0]);
    want.clear_with(&mut Software, [true; 4])
        .expect("the clear");
    want.draw_with(&mut Software).expect("the draw");
    assert_eq!(h.target(), want.target());
}

/// A surface sent back before any frame asked for one leaves no frame landed while it waits.
#[test]
fn a_readback_before_the_first_frame_lands_no_frame() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.deferred_readbacks = true;
    gpu.defer_readbacks = true;
    let mut h = Harness::new();
    h.triangle([1.0, 0.0, 0.0, 1.0]);
    h.clear_with(&mut gpu, [true; 4]).expect("the clear");
    h.draw_with(&mut gpu).expect("the draw");
    let held = gpu
        .space
        .held
        .remove(&h.base)
        .expect("the drawn surface is held");
    // What a rebind does to a surface the guest wrote over.
    gpu.ask_for(held);
    assert!(
        !gpu.space.pending.is_empty(),
        "the surface was not sent back"
    );
    // Before any poll, so the readback is still on its way however fast the device is.
    assert_eq!(gpu.landed(), 0, "a frame landed before one was asked for");
}

const RGBA8: u32 = 0xD5;

/// Where the blits below write: past everything else in the harness's mapping.
const BLIT_TARGET: u64 = 0x1000;

/// A shaded target of `Harness`'s, drawn by `renderer`.
fn shaded(renderer: &mut dyn Renderer) -> Harness {
    let mut h = Harness::new();
    h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.25, 1.0]);
    h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.5, 1.0]);
    h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
    h.clear_with(renderer, [true; 4]).expect("the clear");
    h.draw_with(renderer).expect("the draw");
    h
}

fn colour_surface(addr: u64, width: u32, height: u32) -> Surface {
    Surface {
        addr,
        width,
        height,
        format: ColorFormat::from_raw(RGBA8).expect("a format"),
        layout: Layout::Pitch { pitch: width * 4 },
    }
}

fn downscale(h: &Harness, filtered: bool) -> Blit {
    Blit {
        src: colour_surface(h.base, testing::TARGET_WIDTH, testing::TARGET_HEIGHT),
        dst: colour_surface(
            h.base + BLIT_TARGET,
            testing::TARGET_WIDTH / 2,
            testing::TARGET_HEIGHT / 2,
        ),
        dst_rect: (0, 0, testing::TARGET_WIDTH / 2, testing::TARGET_HEIGHT / 2),
        src_origin: (1.0, 1.0),
        step: (2.0, 2.0),
        filtered,
    }
}

/// What `Engine2D` computes for a blit of `source`, the source surface's words.
fn expected_blit(blit: &Blit, source: &[u32]) -> Vec<u32> {
    let (width, height) = (blit.src.width, blit.src.height);
    let texel = |x: u32, y: u32| {
        let raw = source[(y.min(height - 1) * width + x.min(width - 1)) as usize];
        blit.src
            .format
            .decode(u128::from(raw))
            .expect("a decodable source")
    };
    let mut out = Vec::new();
    for y in 0..blit.dst_rect.3 {
        for x in 0..blit.dst_rect.2 {
            let u = blit.src_origin.0 + blit.step.0 * f64::from(x);
            let v = blit.src_origin.1 + blit.step.1 * f64::from(y);
            let colour = if blit.filtered {
                let (x0, fx) = taps(u);
                let (y0, fy) = taps(v);
                blend(
                    texel(x0, y0),
                    texel(x0 + 1, y0),
                    texel(x0, y0 + 1),
                    texel(x0 + 1, y0 + 1),
                    fx,
                    fy,
                )
            } else {
                texel(u as u32, v as u32)
            };
            out.push(blit.dst.format.encode(colour).expect("an encodable target") as u32);
        }
    }
    out
}

fn blit_on_device_agrees_with_the_engine(filtered: bool) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = shaded(&mut gpu);
    let blit = downscale(&h, filtered);
    let route = gpu.blit(&blit, &mut h.ctx()).expect("the blit");
    assert_eq!(route, BlitRoute::Done, "both surfaces can be on the device");
    gpu.flush(&mut h.ctx()).expect("the flush");

    let base = h.base;
    let (width, height) = (blit.dst_rect.2, blit.dst_rect.3);
    let ctx = h.ctx();
    let got: Vec<u32> = (0..u64::from(width * height))
        .map(|i| ctx.read_u32(base + BLIT_TARGET + i * 4).expect("a texel"))
        .collect();

    let mut reference = shaded(&mut Software);
    assert_eq!(got, expected_blit(&blit, &reference.target()));
}

#[test]
fn a_filtered_blit_on_the_device_agrees_with_the_engine() {
    blit_on_device_agrees_with_the_engine(true);
}

#[test]
fn a_point_sampled_blit_on_the_device_agrees_with_the_engine() {
    blit_on_device_agrees_with_the_engine(false);
}

#[test]
fn a_blit_away_from_held_surfaces_stays_in_guest_memory() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = shaded(&mut gpu);
    let blit = Blit {
        src: colour_surface(h.base + BLIT_TARGET, 4, 4),
        dst: colour_surface(h.base + BLIT_TARGET + 0x100, 4, 4),
        dst_rect: (0, 0, 4, 4),
        src_origin: (0.0, 0.0),
        step: (1.0, 1.0),
        filtered: false,
    };
    let route = gpu.blit(&blit, &mut h.ctx()).expect("the blit");
    assert_eq!(route, BlitRoute::GuestMemory);
}

#[test]
fn a_blit_out_of_a_surface_on_another_format_flushes() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = shaded(&mut gpu);
    let mut blit = downscale(&h, false);
    blit.src.format = ColorFormat::from_raw(0xCA).expect("a format");
    let route = gpu.blit(&blit, &mut h.ctx()).expect("the blit");
    assert_eq!(route, BlitRoute::Flush);
}

#[test]
fn a_copy_away_from_held_surfaces_needs_no_flush() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = shaded(&mut gpu);
    let base = h.base;
    let away = base + BLIT_TARGET;
    let upload = away..away + 48;
    let run = std::slice::from_ref(&upload);
    assert!(gpu.guest_memory_is_current(run, &mut h.ctx()));
    assert!(
        !gpu.guest_memory_is_current(&[away..away + 48, base + 4..base + 8], &mut h.ctx()),
        "the harness's target is held"
    );
}

#[test]
fn a_blit_out_of_guest_memory_uploads_its_source_and_agrees_with_the_engine() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = Harness::new();
    let base = h.base;
    let source = base + BLIT_TARGET;
    let texels: Vec<u32> = (0..16 * 8u32)
        .map(|i| 0xFF00_0000 | ((i * 0x0003_0507) & 0x00FF_FFFF))
        .collect();
    {
        let mut ctx = h.ctx();
        for (i, texel) in texels.iter().enumerate() {
            ctx.write_u32(source + i as u64 * 4, *texel)
                .expect("a texel");
        }
    }
    let blit = Blit {
        src: colour_surface(source, 16, 8),
        dst: colour_surface(source + 0x400, 8, 4),
        dst_rect: (0, 0, 8, 4),
        src_origin: (1.0, 1.0),
        step: (2.0, 2.0),
        filtered: true,
    };
    let route = gpu.blit_on_device(&blit, &mut h.ctx());
    assert_eq!(route, BlitRoute::Done);
    gpu.flush(&mut h.ctx()).expect("the flush");
    let ctx = h.ctx();
    let got: Vec<u32> = (0..8 * 4u64)
        .map(|i| ctx.read_u32(source + 0x400 + i * 4).expect("a texel"))
        .collect();
    assert_eq!(got, expected_blit(&blit, &texels));
}

/// A filtered 24x16 blit of `texels` from `source` into `target`, on the device and in the engine.
fn converting_blit_agrees_with_the_engine(texels: &[u32], source: u32, target: u32) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = Harness::new();
    let at = h.base + BLIT_TARGET;
    {
        let mut ctx = h.ctx();
        for (i, texel) in texels.iter().enumerate() {
            ctx.write_u32(at + i as u64 * 4, *texel).expect("a texel");
        }
    }
    let mut blit = Blit {
        src: colour_surface(at, 24, 16),
        dst: colour_surface(at + 0x600, 24, 16),
        dst_rect: (0, 0, 24, 16),
        src_origin: (0.3, 0.7),
        step: (0.77, 0.61),
        filtered: true,
    };
    blit.src.format = ColorFormat::from_raw(source).expect("a source format");
    blit.dst.format = ColorFormat::from_raw(target).expect("a target format");
    let route = gpu.blit_on_device(&blit, &mut h.ctx());
    assert_eq!(route, BlitRoute::Done);
    gpu.flush(&mut h.ctx()).expect("the flush");
    let ctx = h.ctx();
    let got: Vec<u32> = (0..24 * 16u64)
        .map(|i| ctx.read_u32(at + 0x600 + i * 4).expect("a texel"))
        .collect();
    assert_eq!(got, expected_blit(&blit, texels));
}

const SRGB8: u32 = 0xD6;

/// An upscale of a `B10G11R11_FLOAT` frame into an `sRGB` one.
#[test]
fn a_blit_from_small_floats_into_srgb_converts_on_the_device_as_the_engine_does() {
    // Channels below one, where the sRGB curve decides the byte.
    let below_one =
        |k: u32, mantissa: u32| ((k >> mantissa) % 15) << mantissa | k & ((1 << mantissa) - 1);
    let texels: Vec<u32> = (0..24 * 16u32)
        .map(|i| {
            below_one(i.wrapping_mul(0x9E37_79B9), 6)
                | below_one(i.wrapping_mul(0x85EB_CA6B), 6) << 11
                | below_one(i.wrapping_mul(0xC2B2_AE35), 5) << 22
        })
        .collect();
    converting_blit_agrees_with_the_engine(&texels, 0xE0, SRGB8);
}

#[test]
fn a_blit_out_of_srgb_stays_with_the_engine() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = Harness::new();
    let at = h.base + BLIT_TARGET;
    let mut blit = Blit {
        src: colour_surface(at, 24, 16),
        dst: colour_surface(at + 0x600, 24, 16),
        dst_rect: (0, 0, 24, 16),
        src_origin: (0.0, 0.0),
        step: (1.0, 1.0),
        filtered: true,
    };
    blit.src.format = ColorFormat::from_raw(SRGB8).expect("A8B8G8R8_sRGB");
    blit.dst.format = blit.src.format;
    assert_eq!(gpu.blit_on_device(&blit, &mut h.ctx()), BlitRoute::Flush);
}

/// A copy of a `Z24S8` depth surface, word for word, into a `B8G8R8A8` one.
#[test]
fn a_depth_surface_moved_into_colour_on_the_device_carries_the_words_the_engine_moves() {
    const DEPTH: u64 = 0x1000;
    const COPY: u64 = 0x2000;
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let surface = |h: &Harness, at: u64| Surface {
        addr: h.base + at,
        width: testing::TARGET_WIDTH,
        height: testing::TARGET_HEIGHT,
        format: ColorFormat::from_raw(0xCF).expect("B8G8R8A8"),
        layout: Layout::BlockLinear {
            block_height_gobs: 1,
            block_depth_gobs: 1,
        },
    };
    let words = |h: &mut Harness, at: u64| -> Vec<u32> {
        let (layout, base) = (surface(h, at).layout, h.base);
        let ctx = h.ctx();
        (0..testing::TARGET_HEIGHT)
            .flat_map(|y| (0..testing::TARGET_WIDTH).map(move |x| (x, y)))
            .map(|(x, y)| {
                let offset = layout.offset(x * 4, y, testing::TARGET_WIDTH * 4);
                ctx.read_u32(base + at + u64::from(offset)).expect("a word")
            })
            .collect()
    };
    let draw = |gpu: &mut super::Gpu| {
        let mut h = Harness::new();
        h.depth_target(0x0207);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        {
            // Stencil the device does not hold, which the copy takes from guest memory.
            let base = h.base;
            let mut ctx = h.ctx();
            for i in 0..testing::TARGET_WIDTH * testing::TARGET_HEIGHT {
                ctx.write_u32(base + DEPTH + u64::from(i) * 4, (i * 37) & 0xff)
                    .expect("a word");
            }
        }
        h.write_vertex(0, [-1.0, 1.0, 0.1, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.9, 1.0], [0.0, 1.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.4, 1.0], [0.0, 0.0, 1.0, 1.0]);
        h.clear_depth_with(gpu).expect("the depth clear");
        h.draw_with(gpu).expect("the draw");
        h
    };
    let blit = |h: &Harness| Blit {
        src: surface(h, DEPTH),
        dst: surface(h, COPY),
        dst_rect: (0, 0, testing::TARGET_WIDTH, testing::TARGET_HEIGHT),
        src_origin: (0.5, 0.5),
        step: (1.0, 1.0),
        filtered: false,
    };

    let mut h = draw(&mut gpu);
    let blit = blit(&h);
    assert_eq!(gpu.blit_on_device(&blit, &mut h.ctx()), BlitRoute::Done);
    h.flush_with(&mut gpu);
    // What the engine would move once the depth is back in guest memory.
    let expected = words(&mut h, DEPTH);
    assert!(
        expected.iter().any(|word| word >> 8 != expected[0] >> 8),
        "the draw leaves more than one depth"
    );
    assert!(
        expected.iter().any(|word| word & 0xff != 0),
        "the words carry stencil"
    );
    assert_eq!(words(&mut h, COPY), expected);
}

/// A move of a `Z24S8` depth surface, every other word, into a half-size surface,
/// a depth surface also held on the device or a colour one: the words land as the engine moves
/// them once both surfaces are back in guest memory.
fn depth_words_moved_at_half_size_agree_with_the_engine(into_depth: bool) {
    const DEPTH: u64 = 0x1000;
    const COPY: u64 = 0x2000;
    const DEPTH_ADDRESS_HIGH: u32 = 0x3F8;
    const DEPTH_ADDRESS_LOW: u32 = 0x3F9;
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    // Stencil neither renderer draws, different in every word.
    let write_stencil = |h: &mut Harness, at: u64, words: u32, salt: u32| {
        let base = h.base;
        let mut ctx = h.ctx();
        for i in 0..words {
            ctx.write_u32(base + at + u64::from(i) * 4, (i * 37 + salt) & 0xff)
                .expect("a word");
        }
    };
    let draw = |renderer: &mut dyn Renderer| {
        let mut h = Harness::new();
        h.depth_target(0x0207);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        write_stencil(&mut h, DEPTH, width * height, 5);
        h.write_vertex(0, [-1.0, 1.0, 0.1, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.9, 1.0], [0.0, 1.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.4, 1.0], [0.0, 0.0, 1.0, 1.0]);
        h.clear_depth_with(renderer).expect("the depth clear");
        h.draw_with(renderer).expect("the draw");
        write_stencil(&mut h, COPY, width * height / 4, 101);
        if !into_depth {
            return h;
        }
        // The half-size depth the move lands in.
        let copy = h.base + COPY;
        h.depth_target_sized(0x0207, width / 2, height / 2);
        h.engine.regs.set(DEPTH_ADDRESS_HIGH, (copy >> 32) as u32);
        h.engine.regs.set(DEPTH_ADDRESS_LOW, copy as u32);
        h.engine.regs.set(0x364, 0.25f32.to_bits());
        h.clear_depth_with(renderer)
            .expect("the second depth clear");
        h.draw_with(renderer).expect("the second draw");
        h
    };
    // The move's registers as the guest writes them, `B8G8R8A8` views of both surfaces, one
    // GOB per block, the launch left out.
    let engine = |h: &Harness| {
        let mut engine = Engine2D::new();
        let (src, dst) = (h.base + DEPTH, h.base + COPY);
        for (method, value) in [
            (0x080, 0xCF),
            (0x081, 0),
            (0x082, 0),
            (0x086, width / 2),
            (0x087, height / 2),
            (0x088, (dst >> 32) as u32),
            (0x089, dst as u32),
            (0x08C, 0xCF),
            (0x08D, 0),
            (0x08E, 0),
            (0x092, width),
            (0x093, height),
            (0x094, (src >> 32) as u32),
            (0x095, src as u32),
            (0x0AB, 3),
            (0x223, 0),
            (0x22C, 0),
            (0x22D, 0),
            (0x22E, width / 2),
            (0x22F, height / 2),
            (0x230, 0),
            (0x231, 2),
            (0x232, 0),
            (0x233, 2),
            (0x234, 0),
            (0x235, 1),
            (0x236, 0),
            (Engine2D::LAUNCHES_BLIT, 1),
        ] {
            engine.regs.set(method, value);
        }
        engine
    };
    let copy_words = |h: &mut Harness| -> Vec<u32> {
        let base = h.base;
        let ctx = h.ctx();
        (0..u64::from(width * height / 4))
            .map(|i| ctx.read_u32(base + COPY + i * 4).expect("a word"))
            .collect()
    };

    // The engine's route: everything back in guest memory first. The device draws depth a step
    // apart from the rasterizer in places, so both runs draw on the device.
    let mut want = draw(&mut gpu);
    want.flush_with(&mut gpu);
    let before = copy_words(&mut want);
    {
        let mut engine = engine(&want);
        engine
            .write(Engine2D::LAUNCHES_BLIT, 1, &mut want.ctx())
            .expect("the engine's move");
    }
    let expected = copy_words(&mut want);
    assert_ne!(expected, before, "the move changes the copy");
    assert!(
        expected.iter().any(|word| word >> 8 != expected[0] >> 8),
        "the copy holds more than one depth"
    );
    assert!(
        expected
            .iter()
            .any(|word| word & 0xff != expected[0] & 0xff),
        "the copy holds more than one stencil"
    );

    let mut h = draw(&mut gpu);
    let blit = engine(&h).request().expect("the move");
    let in_flight = gpu.space.pending.len();
    assert_eq!(gpu.blit_on_device(&blit, &mut h.ctx()), BlitRoute::Done);
    assert_eq!(
        gpu.space.pending.len(),
        in_flight,
        "the move asked for nothing back"
    );
    if into_depth {
        // The same move again finds its stencil in place and writes nothing over it, so
        // nothing watching the copy's pages hears of a write.
        let at = h.base + COPY;
        let copy = h.ctx().span(at, 1).expect("the copy is mapped");
        h.mem.mark_code_page(copy);
        assert_eq!(gpu.blit_on_device(&blit, &mut h.ctx()), BlitRoute::Done);
        assert!(
            !h.mem.has_dirty_code(0),
            "the repeated move wrote guest memory"
        );
    }
    h.flush_with(&mut gpu);
    assert_eq!(copy_words(&mut h), expected);
}

#[test]
fn a_depth_surface_moved_into_a_held_depth_surface_agrees_with_the_engine() {
    depth_words_moved_at_half_size_agree_with_the_engine(true);
}

#[test]
fn a_depth_surface_moved_into_colour_at_half_size_agrees_with_the_engine() {
    depth_words_moved_at_half_size_agree_with_the_engine(false);
}

/// Colour and depth surfaces each larger one way: the draw lands in their overlap.
#[test]
fn a_depth_surface_alternating_with_its_crop_stays_on_the_device_and_agrees() {
    const COLOUR_ADDRESS_LOW: u32 = 0x201;
    const COLOUR_PITCH: u32 = 0x202;
    const NARROW_TARGET: u64 = 0x3000;
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::new();
        h.depth_target(0x0203);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        let wide = h.base as u32;
        let narrow = h.base + NARROW_TARGET;
        for _ in 0..2 {
            h.engine.regs.set(COLOUR_ADDRESS_LOW, wide);
            h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 4);
            h.triangle([1.0, 0.0, 1.0, 1.0]);
            h.clear_with(renderer, [true; 4]).expect("the clear");
            h.clear_depth_with(renderer).expect("the depth clear");
            h.draw_with(renderer).expect("the full draw");
            // A narrower target beside the same depth, which keeps what was drawn above.
            h.engine.regs.set(COLOUR_ADDRESS_LOW, narrow as u32);
            h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 2);
            h.triangle([0.0, 1.0, 0.0, 1.0]);
            h.draw_with(renderer).expect("the cropped draw");
        }
        h.flush_with(renderer);
        let narrow_row: Vec<u32> = {
            let ctx = h.ctx();
            (0..testing::TARGET_WIDTH / 2)
                .map(|x| ctx.read_u32(narrow + u64::from(x) * 4).unwrap())
                .collect()
        };
        h.engine.regs.set(COLOUR_ADDRESS_LOW, wide);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 4);
        (h.target(), narrow_row, h.depth())
    };
    let want = build(&mut Software);
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert!(
        gpu.crop_switches >= 3,
        "switched {} times",
        gpu.crop_switches
    );
    assert_eq!(got.0, want.0, "wide colour");
    assert_eq!(got.1, want.1, "narrow colour");
    assert_eq!(got.2, want.2, "depth");
}

/// A depth surface held at two sizes is retired as one, without a readback, and held again as
/// its crop with what both sizes drew.
#[test]
fn a_depth_surface_held_at_two_sizes_is_retired_whole_and_held_again_as_its_crop() {
    const COLOUR_ADDRESS_LOW: u32 = 0x201;
    const COLOUR_PITCH: u32 = 0x202;
    const NARROW_TARGET: u64 = 0x3000;
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let new = || {
        let mut h = Harness::new();
        h.depth_target(0x0203);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        h
    };
    let wide_then_narrow = |h: &mut Harness, renderer: &mut dyn Renderer| {
        h.engine.regs.set(COLOUR_ADDRESS_LOW, h.base as u32);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 4);
        h.triangle([1.0, 0.0, 1.0, 1.0]);
        h.clear_with(renderer, [true; 4]).expect("the clear");
        h.clear_depth_with(renderer).expect("the depth clear");
        h.draw_with(renderer).expect("the full draw");
        h.engine
            .regs
            .set(COLOUR_ADDRESS_LOW, (h.base + NARROW_TARGET) as u32);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 2);
        h.triangle([0.0, 1.0, 0.0, 1.0]);
        h.draw_with(renderer).expect("the cropped draw");
    };
    let narrow_again = |h: &mut Harness, renderer: &mut dyn Renderer| {
        h.triangle([0.0, 0.0, 1.0, 1.0]);
        h.draw_with(renderer).expect("the cropped draw again");
        h.flush_with(renderer);
        let narrow = h.base + NARROW_TARGET;
        let narrow_row: Vec<u32> = {
            let ctx = h.ctx();
            (0..testing::TARGET_WIDTH / 2)
                .map(|x| ctx.read_u32(narrow + u64::from(x) * 4).unwrap())
                .collect()
        };
        h.engine.regs.set(COLOUR_ADDRESS_LOW, h.base as u32);
        h.engine.regs.set(COLOUR_PITCH, testing::TARGET_WIDTH * 4);
        (h.target(), narrow_row, h.depth())
    };
    let mut reference = new();
    wide_then_narrow(&mut reference, &mut Software);
    let want = narrow_again(&mut reference, &mut Software);

    let before = gpu.fallbacks;
    let mut h = new();
    wide_then_narrow(&mut h, &mut gpu);
    let (addr, narrow, wide) = gpu
        .space
        .held
        .iter()
        .find_map(|(addr, held)| held.other.as_ref().map(|o| (*addr, held.target, o.target)))
        .expect("the depth surface held at two sizes");
    assert!(
        wide.width > narrow.width,
        "{wide:?} is not wider than {narrow:?}"
    );
    let held = gpu.space.held.remove(&addr).expect("held");
    let in_flight = gpu.space.pending.len();
    gpu.retire(held);
    assert_eq!(
        gpu.space.pending.len(),
        in_flight,
        "retiring it read it back"
    );
    assert!(
        gpu.space
            .retired
            .iter()
            .any(|retired| retired.held.target == wide && retired.held.other.is_none()),
        "not kept whole"
    );
    assert!(gpu.resurrect(&narrow, true).expect("held again"));
    assert_eq!(gpu.space.held[&addr].target, narrow);
    assert!(gpu.space.retired.is_empty());
    let got = narrow_again(&mut h, &mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(got.0, want.0, "wide colour");
    assert_eq!(got.1, want.1, "narrow colour");
    assert_eq!(got.2, want.2, "depth");
}

#[test]
fn a_draw_beside_a_depth_surface_larger_only_one_way_agrees() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (width, height) = (testing::TARGET_WIDTH * 2, testing::TARGET_HEIGHT / 2);
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::new();
        h.depth_target_sized(0x0201, width, height);
        h.engine.regs.set(0x364, 0.75f32.to_bits());
        h.triangle([1.0, 0.0, 1.0, 1.0]);
        h.clear_with(renderer, [true; 4]).expect("the clear");
        h.clear_depth_with(renderer).expect("the depth clear");
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        (h.target(), h.depth())
    };
    let want = build(&mut Software);
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(got.0, want.0, "colour");
    assert_eq!(got.1, want.1, "depth");
}

/// An `RGBA32_UINT` target takes the fragment shader's register words as they are, and
/// `RGBA16_UINT` and `R8_UINT` ones saturate them, on both renderers.
#[test]
fn an_integer_target_takes_the_shader_words_on_both_renderers() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let colour = [1.0f32, 2.0, 0.0, 4.0];
    // The format, its texel's bytes and the top-left texel.
    let words = colour.map(f32::to_bits);
    let rgba32: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let formats: [(u32, u32, &[u8]); 4] = [
        (0xC2, 16, &rgba32),
        (0xC9, 8, &[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0xFF, 0xFF]),
        (0xE4, 4, &rgba32[..4]),
        (0xF6, 1, &[0xFF]),
    ];
    for (format, bytes, top_left) in formats {
        let build = |gpu: Option<&mut super::Gpu>| {
            let mut h = Harness::new();
            // 4x8 texels, which fit before the shaders.
            h.engine.regs.set(0x202, 4 * bytes);
            h.engine.regs.set(0x204, format);
            h.engine.regs.set(0x300, 4 << 16);
            h.engine.regs.set(0x301, 8 << 16);
            h.triangle(colour);
            match gpu {
                Some(gpu) => {
                    h.draw_with(gpu).expect("the draw");
                    h.flush_with(gpu);
                }
                None => h.draw_with(&mut Software).expect("the draw"),
            }
            let base = h.base;
            let ctx = h.ctx();
            (0..4 * 8 * bytes / 4)
                .map(|word| ctx.read_u32(base + u64::from(word) * 4).unwrap())
                .collect::<Vec<u32>>()
        };
        let want = build(None);
        let before = gpu.fallbacks;
        let got = build(Some(&mut gpu));
        assert_eq!(
            gpu.fallbacks, before,
            "{format:#x}: the draw did not run on the device: {:?}",
            gpu.last_fallback
        );
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(
            gpu.device_error(),
            None,
            "{format:#x}: the device rejected the pass"
        );
        assert_eq!(got, want, "{format:#x}");
        let bytes: Vec<u8> = got.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(bytes[..top_left.len()], *top_left, "{format:#x}");
    }
}

/// Without 16-bit norm formats an `R16_UNORM` target is held as `r32float`. What the guest left
/// in it, a partial clear and a draw past one land as the rasterizer's 16-bit channel stores
/// them, and a draw sampling it into an `R32_FLOAT` target reads those 16-bit values, so the
/// device clamped and rounded. A blend into it, which would not clamp, falls back.
#[test]
fn an_r16_unorm_target_held_as_float_stores_what_the_rasterizer_does() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    gpu.set_web_limits(true);
    const SURFACE: u64 = 0x2800;
    const SOLID_SHADER: u32 = 0x2000;
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    let build = |renderer: &mut dyn Renderer, blend: bool| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let (base, surface) = (h.base, h.base + SURFACE);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        {
            let mut ctx = h.ctx();
            for (i, chunk) in switch_shader::testing::solid_fragment_shader()
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                ctx.write_u32(
                    base + u64::from(SOLID_SHADER) + i as u64 * 4,
                    u32::from_le_bytes(*chunk),
                )
                .unwrap();
            }
            for word in 0..width * height / 2 {
                ctx.write_u32(
                    surface + u64::from(word) * 4,
                    word.wrapping_mul(0x9E37_79B9),
                )
                .unwrap();
            }
            // The image the second draw samples: the surface as `R16` UNORM.
            let tic = base + 0x1400 + 32;
            for (word, value) in [
                (0, 0x1B | (2 << 7) | identity),
                (1, surface as u32),
                (2, (surface >> 32) as u32 | (2 << 21)),
                (3, width * 2 / 32),
                (4, (width - 1) | (1 << 23)),
                (5, height - 1),
            ] {
                ctx.write_u32(tic + word * 4, value).unwrap();
            }
        }
        let fragment_offset = 0x800 + 5 * 0x10 + 1;
        h.engine.regs.set(fragment_offset, SOLID_SHADER);
        h.engine.regs.set(0x200, (surface >> 32) as u32);
        h.engine.regs.set(0x201, surface as u32);
        h.engine.regs.set(0x202, width * 2);
        h.engine.regs.set(0x204, 0xEE);
        // The left half, to a value between two 16-bit steps.
        h.engine.regs.set(0x3FD, (width / 2) << 16);
        h.engine.regs.set(0x3FE, height << 16);
        h.engine.regs.set(0x360, 0.300_001f32.to_bits());
        h.clear_with(renderer, [true; 4]).expect("the clear");
        h.engine.regs.set(0x3FD, 0);
        h.engine.regs.set(0x3FE, 0);
        if blend {
            for (reg, value) in [
                (0x4D0, 1),
                (0x4D1, 2),
                (0x4D2, 2),
                (0x4D3, 1),
                (0x4D4, 2),
                (0x4D6, 2),
                (0x4D8, 1),
            ] {
                h.engine.regs.set(reg, value);
            }
        }
        // Red from past one to between steps.
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [1.7, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [0.123_457, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.400_003, 0.0, 0.0, 1.0]);
        h.draw_with(renderer).expect("the draw into the surface");
        h.engine.regs.set(0x4D8, 0);

        h.engine.regs.set(fragment_offset, 0x300);
        h.engine.regs.set(0x200, (base >> 32) as u32);
        h.engine.regs.set(0x201, base as u32);
        h.engine.regs.set(0x202, width * 4);
        h.engine.regs.set(0x204, 0xE5);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 2.0, 0.0, 1.0]);
        h.draw_with(renderer).expect("the draw sampling it");
        h.flush_with(renderer);
        let ctx = h.ctx();
        let words = |at: u64, count: u32| -> Vec<u32> {
            (0..count)
                .map(|word| ctx.read_u32(at + u64::from(word) * 4).unwrap())
                .collect()
        };
        (
            words(surface, width * height / 2),
            words(base, width * height),
        )
    };
    let want = build(&mut Software, false);
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(&mut gpu, false);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "a clear or draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 2, "a draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected a pass");
    assert_eq!(got.0, want.0, "the surface");
    assert_eq!(got.1, want.1, "what sampling it read");

    let fallbacks = gpu.fallbacks;
    assert_eq!(build(&mut gpu, true), build(&mut Software, true), "blended");
    assert_eq!(gpu.fallbacks, fallbacks + 1, "the blend did not fall back");
    assert!(
        gpu.last_fallback
            .as_ref()
            .is_some_and(|why| why.contains("blending")),
        "{:?}",
        gpu.last_fallback
    );
}

mod condition_codes {
    use super::*;
    use testing::{alu_fragment_shader, encode};

    const RZ: u64 = 255;
    const ALWAYS: u64 = 7;
    const LT: u64 = 1;
    const EQ: u64 = 2;
    const LE: u64 = 3;
    const GT: u64 = 4;
    const NE: u64 = 5;
    const GE: u64 = 6;
    /// `csetp` tests that read one flag: EQU is Z, SFT is S, HS is C and OFT is O.
    const FLAG_TESTS: [u64; 4] = [10, 21, 22, 23];

    /// `iadd3 dst, a, b, c` with the flags written when `cc`, the carry read when `x`, and `c` negated when `neg_c`.
    fn iadd3(dst: u64, [a, b, c]: [u64; 3], cc: bool, x: bool, neg_c: bool) -> u64 {
        encode(
            0x5cc0,
            &[
                (0, 8, dst),
                (8, 8, a),
                (20, 8, b),
                (39, 8, c),
                (47, 1, u64::from(cc)),
                (48, 1, u64::from(x)),
                (49, 1, u64::from(neg_c)),
            ],
        )
    }

    /// `iset.bf dst, a, b` under `cmp`, 1.0 or 0.0 by the compare and the predicate `src`.
    fn iset(dst: u64, a: u64, b: u64, cmp: u64, signed: bool, x: bool, src: u64) -> u64 {
        encode(
            0x5b50,
            &[
                (0, 8, dst),
                (8, 8, a),
                (20, 8, b),
                (39, 3, src),
                (43, 1, u64::from(x)),
                (44, 1, 1),
                (48, 1, u64::from(signed)),
                (49, 3, cmp),
            ],
        )
    }

    fn csetp(p: u64, test: u64) -> u64 {
        encode(0x50a0, &[(0, 3, 7), (3, 3, p), (8, 5, test), (39, 3, 7)])
    }

    /// r0 to r3 take Z, S, C and O, as `csetp` reads them into p0 to p3.
    fn read_flags() -> Vec<u64> {
        let mut ops: Vec<u64> = (0..4).map(|p| csetp(p, FLAG_TESTS[p as usize])).collect();
        ops.extend((0..4).map(|p| iset(p, RZ, RZ, ALWAYS, false, false, p)));
        ops
    }

    /// Pixel (1, 1)'s channels from the rasterizer, after checking the device draws the same.
    fn channels(set: &[(u8, u32)], ops: &[u64]) -> [u8; 4] {
        let shader = alu_fragment_shader(set, ops);
        let new = || Harness::with_fragment_shader(shader.clone());
        let set_up = |h: &mut Harness| h.triangle([0.0; 4]);
        agrees_shading(new, |_| {}, set_up);
        let mut h = new();
        set_up(&mut h);
        h.draw_with(&mut Software).expect("the draw");
        h.texel(1, 1).to_le_bytes()
    }

    fn lit(held: bool) -> u8 {
        if held {
            255
        } else {
            0
        }
    }

    /// A 64-bit compare done as `iadd3.cc` on the low words and `iset.x` on the high ones.
    #[test]
    fn an_extended_compare_matches_the_64_bit_compare_on_both_renderers() {
        let compares = [LT, EQ, LE, GT, NE, GE]
            .into_iter()
            .flat_map(|cmp| [(cmp, false), (cmp, true)])
            .collect::<Vec<_>>();
        // The high words differ by less than half the range: Eden reads the sign of their 32-bit
        // difference. Low words never zero: `iadd3` negates `b` as `!b + 1`, which carries wrongly for zero.
        let words = [
            (5, 5, 7, 7),
            (1, 2, 7, 7),
            (2, 1, 7, 7),
            (5, 5, 1, 2),
            (5, 5, 0xffff_fffe, 1),
            (1, 2, 1, 0xffff_fffe),
            (1, 2, 0xffff_ffff, 0),
            (u32::MAX, 1, 3, 3),
            (1, u32::MAX, 3, 3),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (lo_a, lo_b, hi_a, hi_b) in words {
            let set = [(4, lo_a), (5, lo_b), (6, hi_a), (7, hi_b)];
            let a = u64::from(hi_a) << 32 | u64::from(lo_a);
            let b = u64::from(hi_b) << 32 | u64::from(lo_b);
            for group in compares.chunks(4) {
                let mut ops = vec![iadd3(10, [RZ, 4, 5], true, false, true)];
                ops.extend(
                    group
                        .iter()
                        .enumerate()
                        .map(|(i, &(cmp, signed))| iset(i as u64, 6, 7, cmp, signed, true, 7)),
                );
                let got = channels(&set, &ops);
                for (i, &(cmp, signed)) in group.iter().enumerate() {
                    let order = if signed {
                        (a as i64).cmp(&(b as i64))
                    } else {
                        a.cmp(&b)
                    };
                    let held = match cmp {
                        LT => order.is_lt(),
                        EQ => order.is_eq(),
                        LE => order.is_le(),
                        GT => order.is_gt(),
                        NE => order.is_ne(),
                        _ => order.is_ge(),
                    };
                    assert_eq!(
                        got[i],
                        lit(held),
                        "{a:#x} vs {b:#x}, cmp {cmp}, signed {signed}"
                    );
                    seen.insert((cmp, held));
                }
            }
        }
        assert!(seen.iter().any(|&(_, held)| held) && seen.iter().any(|&(_, held)| !held));
    }

    /// `iadd3.cc` then `csetp` on each flag; Z, S and C have an independent answer, O the interpreter's.
    #[test]
    fn iadd3_cc_flags_read_the_same_on_both_renderers() {
        let triples = [
            [1, 2, 3],
            [u32::MAX, 1, 0],
            [0, 0, 0],
            [0x7fff_ffff, 1, 0],
            [0x8000_0000, 0x8000_0000, 0],
            [u32::MAX, 0, 1],
            [3, u32::MAX, 5],
        ];
        for [a, b, c] in triples {
            let set = [(4, a), (5, b), (6, c)];
            let mut ops = vec![iadd3(10, [4, 5, 6], true, false, false)];
            ops.extend(read_flags());
            let got = channels(&set, &ops);
            let lhs = a.wrapping_add(b);
            let (sum, carry) = lhs.overflowing_add(c);
            let want = [lit(sum == 0), lit((sum as i32) < 0), lit(carry)];
            assert_eq!(got[..3], want, "{a:#x} + {b:#x} + {c:#x}");
        }
    }

    /// `iadd.cc` and `iscadd.cc` write Z, S and C of their sum, and O as the interpreter does.
    #[test]
    fn iadd_cc_and_iscadd_cc_flags_read_the_same_on_both_renderers() {
        let cases = [
            (1, 2),
            (u32::MAX, 1),
            (0x7fff_ffff, 1),
            (0x8000_0000, 0x8000_0000),
            (0, 0),
        ];
        for (a, b) in cases {
            let set = [(4, a), (5, b)];
            let iadd = encode(0x5c10, &[(0, 8, 10), (8, 8, 4), (20, 8, 5), (47, 1, 1)]);
            let iscadd = encode(
                0x5c18,
                &[(0, 8, 10), (8, 8, 4), (20, 8, 5), (39, 5, 3), (47, 1, 1)],
            );
            for (op, scaled) in [(iadd, a), (iscadd, a << 3)] {
                let mut ops = vec![op];
                ops.extend(read_flags());
                let got = channels(&set, &ops);
                let (sum, carry) = scaled.overflowing_add(b);
                let want = [lit(sum == 0), lit((sum as i32) < 0), lit(carry)];
                assert_eq!(got[..3], want, "{scaled:#x} + {b:#x}");
            }
        }
    }

    /// `iadd3.x` adds the carry an earlier `iadd3.cc` left.
    #[test]
    fn iadd3_x_adds_the_carry_the_flags_hold() {
        for (a, b, carry) in [
            (u32::MAX, 1, true),
            (1, 2, false),
            (0x8000_0000, 0x8000_0000, true),
        ] {
            let (hi_a, hi_b) = (40, 2);
            let want = hi_a + hi_b + u32::from(carry);
            let set = [(4, a), (5, b), (6, hi_a), (7, hi_b), (8, want)];
            let ops = [
                iadd3(10, [RZ, 4, 5], true, false, false),
                iadd3(11, [6, 7, RZ], false, true, false),
                iset(0, 11, 8, EQ, false, false, 7),
            ];
            let got = channels(&set, &ops);
            assert_eq!(got[0], 255, "{a:#x} + {b:#x} carries {carry}");
        }
    }

    /// `r2p.cc` writes the flags from the low nibble, as `csetp` reads them back.
    #[test]
    fn r2p_cc_loads_the_flags_the_same_on_both_renderers() {
        for bits in [0b0101u32, 0b1010, 0b1111, 0b0001, 0b1000, 0b0110] {
            let r2p = encode(0x38f0, &[(8, 8, 4), (20, 19, 0xf), (40, 1, 1), (41, 2, 0)]);
            let mut ops = vec![r2p];
            ops.extend(read_flags());
            let got = channels(&[(4, bits)], &ops);
            let want: Vec<u8> = (0..4).map(|i| lit(bits >> i & 1 != 0)).collect();
            assert_eq!(got.to_vec(), want, "{bits:#06b}");
        }
    }
}

/// A padded held surface sampled out of its corner, clamped to the edge, is sampled in place
/// and filters exactly as its copy does, nearest or linear, inside and past the edges.
#[test]
fn a_padded_held_surface_is_sampled_in_place_as_its_copy_would_be() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    for linear in [false, true] {
        let build = |mut gpu: Option<&mut super::Gpu>| {
            let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
            h.bindless_texture();
            let (first, second) = (h.base, h.base + 0x2000);
            let mut renderer = |h: &mut Harness, flush: bool| match gpu.as_deref_mut() {
                Some(gpu) => {
                    h.draw_with(gpu).expect("the draw");
                    if flush {
                        h.flush_with(gpu);
                    }
                }
                None => h.draw_with(&mut Software).expect("the draw"),
            };
            // The first surface, drawn from the fixture's image.
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [3.0, 1.0, 0.0, 1.0], [2.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -3.0, 0.0, 1.0], [0.0, 2.0, 0.0, 1.0]);
            renderer(&mut h, false);
            // The second samples the first's 12x6 corner, with the same rows.
            h.engine.regs.set(0x200, (second >> 32) as u32);
            h.engine.regs.set(0x201, second as u32);
            let (tic, tsc) = (h.base + 0x1400 + 32, h.base + 0x1480 + 32);
            let mut ctx = h.ctx();
            ctx.write_u32(tic + 4, first as u32).unwrap();
            ctx.write_u32(tic + 8, (first >> 32) as u32 | (2 << 21))
                .unwrap();
            ctx.write_u32(tic + 12, testing::TARGET_WIDTH * 4 / 32)
                .unwrap();
            let shape = ctx.read_u32(tic + 16).unwrap() & !0xffff;
            ctx.write_u32(tic + 16, shape | (12 - 1)).unwrap();
            let rows = ctx.read_u32(tic + 20).unwrap() & !0xffff;
            ctx.write_u32(tic + 20, rows | (6 - 1)).unwrap();
            let filter = if linear { 2 | (2 << 4) } else { 0 };
            ctx.write_u32(tsc + 4, filter).unwrap();
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [-0.25, -0.25, 0.0, 1.0]);
            h.write_vertex(1, [3.0, 1.0, 0.0, 1.0], [2.25, -0.25, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -3.0, 0.0, 1.0], [-0.25, 2.25, 0.0, 1.0]);
            renderer(&mut h, true);
            h.target()
        };
        let want = build(None);
        let (fallbacks, drawn, cropped) = (gpu.fallbacks, gpu.drawn, gpu.cropped_binds);
        let got = build(Some(&mut gpu));
        assert_eq!(
            gpu.fallbacks, fallbacks,
            "linear {linear}: fell back: {:?}",
            gpu.last_fallback
        );
        assert_eq!(gpu.drawn, drawn + 2, "linear {linear}: not on the device");
        assert_eq!(
            gpu.cropped_binds,
            cropped + 1,
            "linear {linear}: not sampled in place"
        );
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(gpu.device_error(), None, "linear {linear}: rejected");
        assert_eq!(got, want, "linear {linear}: the sampled corner differs");
    }
}

/// A fragment stage storing to an image writes the same texels on the device as in the
/// rasterizer: every texel the triangle covers holds its own coordinates, the rest untouched.
#[test]
fn a_fragment_image_store_lands_as_the_rasterizer_stores_it() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let size = testing::BINDLESS_TEXTURE_SIZE;
    // RGBA32_UINT texels at the harness's bindless image.
    let texel_bytes = 16;
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(testing::image_store_fragment_shader());
        h.bindless_uint_texture();
        // The varying is the pixel position, so a fragment's coordinates are its pixel's.
        let (w, h_) = (testing::TARGET_WIDTH as f32, testing::TARGET_HEIGHT as f32);
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [w, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, h_, 0.0, 1.0]);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        let image = h.base + 0x1800;
        let ctx = h.ctx();
        (0..size * size * texel_bytes / 4)
            .map(|word| ctx.read_u32(image + u64::from(word) * 4).unwrap())
            .collect::<Vec<u32>>()
    };
    let want = build(&mut Software);
    let stored = want
        .chunks(4)
        .enumerate()
        .filter(|(i, texel)| {
            let (x, y) = (*i as u32 % size, *i as u32 / size);
            texel[..2] == [x, y] && texel[2..] == [0, 0]
        })
        .count();
    assert!(
        stored > 8 && stored < (size * size) as usize,
        "the reference stored {stored} texels: {want:x?}"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the stored image differs");
}

/// A fragment reads its pixel's centre from `a[0x70]` and `a[0x74]` on both renderers.
#[test]
fn a_fragment_reads_its_window_position_on_both_renderers() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let (width, height) = (testing::TARGET_WIDTH, testing::TARGET_HEIGHT);
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(testing::frag_coord_fragment_shader());
        // RGBA32_FLOAT, so the coordinates land unrounded, clear of the shaders.
        let target = h.base + 0x2000;
        h.engine.regs.set(0x201, target as u32);
        h.engine.regs.set(0x202, width * 16);
        h.engine.regs.set(0x204, 0xC0);
        h.triangle([1.0; 4]);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        let ctx = h.ctx();
        (0..width * height * 4)
            .map(|word| f32::from_bits(ctx.read_u32(target + u64::from(word) * 4).unwrap()))
            .collect::<Vec<f32>>()
    };
    let want = build(&mut Software);
    let drawn: Vec<(u32, u32)> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .filter(|&(x, y)| want[((y * width + x) * 4 + 3) as usize] != 0.0)
        .collect();
    assert!(drawn.len() > 8, "the reference drew {} pixels", drawn.len());
    for &(x, y) in &drawn {
        let at = ((y * width + x) * 4) as usize;
        assert_eq!(
            want[at..at + 2],
            [x as f32 + 0.5, y as f32 + 0.5],
            "the reference at ({x}, {y})"
        );
    }
    let fallbacks = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "the target differs");
}

/// A draw with every colour channel masked off, writing depth and storing to an image over its
/// colour target runs on the device: the target
/// takes nothing, so it is left unattached, and the image and depth land as the rasterizer's.
#[test]
fn a_masked_colour_target_stored_to_as_an_image_draws_on_the_device() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let size = testing::BINDLESS_TEXTURE_SIZE;
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::with_fragment_shader(testing::image_store_fragment_shader());
        h.bindless_uint_texture();
        let image = h.base + 0x1800;
        // The colour target is the image's memory, with every channel masked off.
        h.engine.regs.set(0x201, image as u32);
        h.engine.regs.set(0x680, 0);
        h.depth_target(0x0207);
        let (w, h_) = (testing::TARGET_WIDTH as f32, testing::TARGET_HEIGHT as f32);
        h.write_vertex(0, [-1.0, 1.0, 0.5, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.5, 1.0], [w, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.5, 1.0], [0.0, h_, 0.0, 1.0]);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        let words: Vec<u32> = {
            let ctx = h.ctx();
            (0..size * size * 4)
                .map(|word| ctx.read_u32(image + u64::from(word) * 4).unwrap())
                .collect()
        };
        (words, h.depth())
    };
    let want = build(&mut Software);
    assert!(
        want.0.iter().any(|&w| w != 0),
        "the reference stored nothing"
    );
    assert!(
        want.1.iter().any(|&d| d != 0),
        "the reference wrote no depth"
    );
    let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
    let got = build(&mut gpu);
    assert_eq!(
        gpu.fallbacks, fallbacks,
        "the draw fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want);
}

/// A two-colour fragment program behind `omap`, drawing `outputs` outputs into the harness
/// target and a second one: both renderers leave the same texels in each, the device without
/// falling back.
fn colour_outputs_agree(omap: u32, outputs: u32) {
    colour_outputs_agree_with(omap, outputs, |_| {});
}

/// [`colour_outputs_agree`] with `set_up` applied to each harness before the draw.
fn colour_outputs_agree_with(omap: u32, outputs: u32, set_up: impl Fn(&mut Harness)) {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |gpu: Option<&mut super::Gpu>| {
        let mut h = Harness::with_fragment_shader(testing::with_output_map(
            omap,
            testing::two_colour_fragment_body(),
        ));
        h.second_target(0x1234_5678, outputs);
        set_up(&mut h);
        h.triangle([0.0; 4]);
        match gpu {
            Some(gpu) => {
                h.draw_with(gpu).expect("the draw");
                h.flush_with(gpu);
            }
            None => h.draw_with(&mut Software).expect("the draw"),
        }
        (h.target(), h.second_target_texels())
    };
    let want = build(None);
    let before = gpu.fallbacks;
    let got = build(Some(&mut gpu));
    assert_eq!(
        gpu.fallbacks, before,
        "the draw did not run on the device: {:?}",
        gpu.last_fallback
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want, "output map {omap:#x} over {outputs} outputs");
}

#[test]
fn two_colour_outputs_land_in_their_targets_on_both_renderers() {
    colour_outputs_agree(0xFF, 2);
}

#[test]
fn an_output_the_map_leaves_out_keeps_its_target_on_both_renderers() {
    colour_outputs_agree(0x0F, 2);
}

#[test]
fn an_output_after_an_unwritten_one_reads_the_same_registers_on_both_renderers() {
    colour_outputs_agree(0xF0, 2);
}

/// Output 0 masked off beside a depth surface is left unattached, and output 1 still draws at
/// its own location.
#[test]
fn a_later_output_draws_beside_a_masked_output_0_on_both_renderers() {
    colour_outputs_agree_with(0xFF, 2, |h| {
        h.depth_target(8);
        h.engine.regs.set(0x680, 0);
    });
}

/// Draw the harness's first `count` vertices as points.
fn points(h: &mut Harness, count: u32) {
    h.engine.last_draw.primitive = 0;
    h.engine.last_draw.count = count;
}

/// The clip position the harness's viewport puts at window position `(x, y)`.
fn at_window(x: f32, y: f32) -> [f32; 4] {
    [
        x / (testing::TARGET_WIDTH as f32 / 2.0) - 1.0,
        1.0 - y / (testing::TARGET_HEIGHT as f32 / 2.0),
        0.0,
        1.0,
    ]
}

/// One-pixel points land on the same pixels on both renderers. A point exactly on a pixel
/// corner is left out: the renderers break that tie differently, for triangles as well.
#[test]
fn a_point_lands_on_the_same_pixel_on_both_renderers() {
    agrees(|h| {
        h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, at_window(1.75, 6.25), [0.0, 1.0, 0.0, 1.0]);
        h.write_vertex(2, at_window(12.25, 6.75), [0.0, 0.0, 1.0, 1.0]);
        points(h, 3);
    });
}

/// A fragment program whose header maps no output writes no colour on either renderer.
#[test]
fn a_fragment_program_mapping_no_output_writes_no_colour_on_either_renderer() {
    agrees_shading(
        || {
            Harness::with_fragment_shader(testing::with_output_map(
                0,
                testing::two_colour_fragment_body(),
            ))
        },
        |_| {},
        |h| {
            h.depth_target(0x0207);
            h.triangle([0.0; 4]);
        },
    );
}

/// Nintendo Switch Sports resets records with a points draw whose vertex shader only stores,
/// under a fragment program that writes no colour. The rasterizer runs it without it counting
/// as a fallback, its stores land, and no pixel changes.
#[test]
fn a_store_only_points_draw_lands_its_stores_and_leaves_the_target() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let mut h = Harness::with_fragment_shader(testing::with_output_map(
        0,
        testing::two_colour_fragment_body(),
    ));
    let dest = h.base + 0x1000;
    h.set_vertex_shader(&testing::vertex_id_store_shader(dest));
    h.engine.last_draw.first = 5;
    points(&mut h, 3);
    let before = gpu.fallbacks;
    h.draw_with(&mut gpu).expect("the draw");
    h.flush_with(&mut gpu);
    assert_eq!(
        gpu.fallbacks, before,
        "it fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(h.vmm.read_u32(&h.mem, dest).unwrap(), 7);
    assert!(h.target().iter().all(|&t| t == 0));
}

/// A draw that reaches no pixel lands what its vertex shader stores on the device's route
/// too, without counting as a fallback.
#[test]
fn a_draw_reaching_no_pixel_lands_its_vertex_stores() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let no_fragment_program = |h: &mut Harness| h.engine.regs.set(0x800 + 5 * 0x10, 0);
    let both_faces_culled = |h: &mut Harness| {
        h.engine.regs.set(0x646, 1);
        h.engine.regs.set(0x648, 0x408);
    };
    for set_up in [
        &no_fragment_program as &dyn Fn(&mut Harness),
        &both_faces_culled,
    ] {
        let mut h = Harness::new();
        let dest = h.base + 0x1000;
        h.set_vertex_shader(&testing::vertex_id_store_shader(dest));
        h.engine.last_draw.first = 5;
        set_up(&mut h);
        let before = gpu.fallbacks;
        h.draw_with(&mut gpu).expect("the draw");
        h.flush_with(&mut gpu);
        assert_eq!(
            gpu.fallbacks, before,
            "it fell back: {:?}",
            gpu.last_fallback
        );
        assert_eq!(h.vmm.read_u32(&h.mem, dest).unwrap(), 7);
    }
}

/// Draw `ends` from the harness's first vertex as `primitive`, a colour per end.
fn lines(h: &mut Harness, primitive: u32, ends: &[((f32, f32), [f32; 4])]) {
    for (i, &((x, y), colour)) in ends.iter().enumerate() {
        h.write_vertex(i as u32, at_window(x, y), colour);
    }
    h.engine
        .regs
        .set(0x7C1, h.vertices() as u32 + ends.len() as u32 * 32);
    h.engine.last_draw.primitive = primitive;
    h.engine.last_draw.count = ends.len() as u32;
}

/// One-pixel lines and strips light the same pixels in the same colours on both renderers.
/// Ends exactly on pixel centres are left out: the renderers break that tie differently.
#[test]
fn a_line_lights_the_same_pixels_on_both_renderers() {
    const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
    for ends in [
        [((1.0, 1.5), RED), ((9.0, 1.5), RED)],
        [((2.5, 0.0), RED), ((2.5, 7.0), RED)],
        [((0.2, 0.7), RED), ((13.3, 5.9), RED)],
        [((13.3, 5.9), RED), ((0.2, 0.7), RED)],
        [((0.0, 3.25), RED), ((16.0, 3.25), BLUE)],
    ] {
        agrees(|h| lines(h, 1, &ends));
    }
    agrees(|h| {
        lines(
            h,
            3,
            &[((1.0, 1.25), RED), ((6.25, 1.25), BLUE), ((6.25, 5.0), RED)],
        )
    });
}

/// WebGPU has no line loop, so that is the rasterizer's.
#[test]
fn a_line_loop_falls_back_to_the_rasterizer() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |renderer: &mut dyn Renderer| {
        let mut h = Harness::new();
        lines(
            &mut h,
            2,
            &[
                ((1.0, 1.25), [1.0; 4]),
                ((6.25, 1.25), [1.0; 4]),
                ((6.25, 5.0), [1.0; 4]),
            ],
        );
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        h.target()
    };
    let want = build(&mut Software);
    let before = gpu.fallbacks;
    let got = build(&mut gpu);
    assert_eq!(gpu.fallbacks, before + 1, "the device drew it");
    assert_eq!(got, want);
}

/// WebGPU draws lines a pixel wide, so the device draws a wider one at that width rather than
/// falling back: the pixels the rasterizer lights for the same line one pixel wide.
#[test]
fn a_wide_line_draws_one_pixel_wide_on_the_device() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let build = |renderer: &mut dyn Renderer, width: f32| {
        let mut h = Harness::new();
        h.engine.regs.set(0x4ED, width.to_bits());
        lines(&mut h, 1, &[((1.0, 3.5), [1.0; 4]), ((9.0, 3.5), [1.0; 4])]);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        h.target()
    };
    let want = build(&mut Software, 1.0);
    let before = gpu.fallbacks;
    let got = build(&mut gpu, 3.0);
    assert_eq!(
        gpu.fallbacks, before,
        "it fell back: {:?}",
        gpu.last_fallback
    );
    assert_eq!(got, want);
}

/// A one-pixel point and a triangle read the same `gl_PointCoord` on both renderers.
#[test]
fn the_point_coordinate_is_the_same_on_both_renderers() {
    let point_coord = || Harness::with_fragment_shader(testing::point_coord_fragment_shader());
    agrees_shading(
        point_coord,
        |_| {},
        |h| {
            h.write_vertex(0, at_window(5.5, 2.5), [0.0; 4]);
            points(h, 1);
        },
    );
    agrees_shading(point_coord, |_| {}, |h| h.triangle([0.0; 4]));
}

const STENCIL_ENABLE: u32 = 0x4E0;
const STENCIL_FRONT_OP: u32 = 0x4E1;
const STENCIL_FRONT_REF: u32 = 0x4E5;
const CLEAR_STENCIL: u32 = 0x368;

/// Test stencil with `func` against `reference`, running `ops` (fail, zfail, zpass), every mask
/// all ones.
fn stencil(h: &mut Harness, func: u32, reference: u32, ops: [u32; 3]) {
    h.engine.regs.set(STENCIL_ENABLE, 1);
    for (i, op) in ops.into_iter().enumerate() {
        h.engine.regs.set(STENCIL_FRONT_OP + i as u32, op);
    }
    h.engine.regs.set(STENCIL_FRONT_OP + 3, func);
    h.engine.regs.set(STENCIL_FRONT_REF, reference);
    h.engine.regs.set(STENCIL_FRONT_REF + 1, 0xFF);
    h.engine.regs.set(STENCIL_FRONT_REF + 2, 0xFF);
}

/// Give the depth surface stencil 7 on even texels and 0 on odd ones, under depth 0.5.
fn checkered_stencil(h: &mut Harness) {
    let target = h.engine.depth_target().unwrap().expect("bound");
    let addr = target.addr;
    let mut ctx = h.ctx();
    for y in 0..target.height {
        for x in 0..target.width {
            let offset = target.layout.offset(x * 4, y, target.width * 4);
            let stencil = if (x + y) % 2 == 0 { 7 } else { 0 };
            ctx.write_u32(addr + u64::from(offset), 0x80_0000 << 8 | stencil)
                .unwrap();
        }
    }
}

#[test]
fn a_stencil_test_on_stencil_from_guest_memory_agrees() {
    // GL codes: Equal, Less; Incr wrap, Invert, Replace.
    for depth_func in [0x0207, 0x0201] {
        agrees(|h| {
            h.depth_target(depth_func);
            checkered_stencil(h);
            stencil(h, 0x0202, 7, [0x8507, 0x150A, 0x1E01]);
            h.triangle([0.0, 1.0, 0.0, 1.0]);
        });
    }
}

#[test]
fn stencil_cleared_and_written_on_the_device_is_tested_by_the_next_draw() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    let frame = |h: &mut Harness, renderer: &mut dyn Renderer| {
        h.depth_target(0x0207);
        h.engine.regs.set(CLEAR_STENCIL, 3);
        h.clear_stencil_with(renderer).expect("the stencil clear");
        // Replace with 5 where the triangle lands, then draw only where it did not.
        stencil(h, 0x0207, 5, [0x1E00, 0x1E00, 0x1E01]);
        h.triangle([1.0, 0.0, 0.0, 1.0]);
        h.draw_with(renderer).expect("the first draw");
        stencil(h, 0x0205, 5, [0x1E00, 0x1E00, 0x1E02]);
        h.write_vertex(0, [1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
        h.draw_with(renderer).expect("the second draw");
    };
    let mut h = Harness::new();
    frame(&mut h, &mut Software);
    let want = (h.target(), h.depth());
    let mut h = Harness::new();
    frame(&mut h, &mut gpu);
    h.flush_with(&mut gpu);
    let got = (h.target(), h.depth());
    assert_eq!(gpu.fallbacks, 0, "{:?}", gpu.last_fallback);
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the frame");
    assert!(
        want.1.iter().any(|w| w & 0xFF == 4),
        "the second draw incremented"
    );
    assert_eq!(got.0, want.0, "the colour surface differs");
    assert_eq!(got.1, want.1, "the depth surface differs");
}

/// A texture starting at a held target, wider than it and so with other rows, takes the
/// target's texels where their addresses fall and guest memory's elsewhere, as the rasterizer
/// reads it. Each case is the target's layout register and the texture's TIC words 2 and 3
/// beyond its address: a block-linear target under a pitch-linear texture and the reverse.
#[test]
fn a_wider_texture_over_a_held_target_reads_the_targets_texels_where_they_lie() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    const WIDTH: u32 = testing::TARGET_WIDTH * 2;
    const HEIGHT: u32 = testing::TARGET_HEIGHT / 2;
    let cases = [(0, 2 << 21, WIDTH * 4 / 32), (1 << 12, 3 << 21, 0)];
    for (target_layout, header, pitch) in cases {
        let build = |gpu: Option<&mut dyn Renderer>| {
            let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
            h.bindless_texture();
            h.engine.regs.set(0x205, target_layout);
            // A block-linear target's width is in texels, a pitch-linear one's in bytes.
            if target_layout == 0 {
                h.engine.regs.set(0x202, testing::TARGET_WIDTH);
            }
            let (tic, target) = (h.base + 0x1400 + 32, h.base);
            let mut ctx = h.ctx();
            for (word, value) in [
                (1, target as u32),
                (2, (target >> 32) as u32 | header),
                (3, pitch),
                (4, (WIDTH - 1) | (1 << 23)),
                (5, HEIGHT - 1),
            ] {
                ctx.write_u32(tic + word * 4, value).unwrap();
            }
            h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
            h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
            h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
            let mut software = Software;
            let renderer: &mut dyn Renderer = match gpu {
                Some(gpu) => gpu,
                None => &mut software,
            };
            // The whole target, then a rectangle of it in another colour. No half anywhere.
            for (colour, scissor) in [
                ([0.0f32, 0.2, 0.6, 1.0], [0, 0]),
                ([1.0, 0.4, 0.0, 1.0], [3 | 9 << 16, 1 | 5 << 16]),
            ] {
                for (i, value) in colour.into_iter().enumerate() {
                    h.engine.regs.set(0x360 + i as u32, value.to_bits());
                }
                h.engine.regs.set(0x3FD, scissor[0]);
                h.engine.regs.set(0x3FE, scissor[1]);
                h.clear_with(renderer, [true; 4]).expect("the clear");
            }
            h.engine.regs.set(0x3FD, 0);
            h.engine.regs.set(0x3FE, 0);
            // Drawn into a pitch-linear target elsewhere, so the draw writes none of what it reads.
            let drawn = h.base + 0x3800;
            h.engine.regs.set(0x200, (drawn >> 32) as u32);
            h.engine.regs.set(0x201, drawn as u32);
            h.engine.regs.set(0x202, testing::TARGET_WIDTH * 4);
            h.engine.regs.set(0x205, 1 << 12);
            h.draw_with(renderer).expect("the draw");
            h.flush_with(renderer);
            let ctx = h.ctx();
            (0..testing::TARGET_WIDTH * testing::TARGET_HEIGHT)
                .map(|i| ctx.read_u32(drawn + u64::from(i) * 4).unwrap())
                .collect::<Vec<u32>>()
        };
        let want = build(None);
        assert!(
            want.contains(&0xff00_66ff),
            "the rectangle's colour was not sampled: {want:x?}"
        );
        let (fallbacks, drawn) = (gpu.fallbacks, gpu.drawn);
        let got = build(Some(&mut gpu));
        assert_eq!(gpu.fallbacks, fallbacks, "{:?}", gpu.last_fallback);
        assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        assert_eq!(gpu.device_error(), None, "the device rejected the pass");
        assert_eq!(got, want, "target layout {target_layout:#x}");
    }
}

/// A `BC3` texture over a held `RGBA32_UINT` target of one texel a block, as a title packs
/// blocks it compressed on the device, samples the target's words as its blocks.
#[test]
fn a_compressed_texture_over_a_held_integer_target_reads_its_words_as_blocks() {
    let Some((_serial, mut gpu)) = device() else {
        return;
    };
    const BLOCKS_WIDE: u32 = testing::TARGET_WIDTH / 4;
    const BLOCKS_HIGH: u32 = testing::TARGET_HEIGHT / 4;
    // Opaque red, every float a normal one; the alpha indices pick a0 or a1, both 0xff.
    let block = [0x1240_ffff_u32, 0, 0xf800_f800, 0];
    let build = |gpu: Option<&mut dyn Renderer>| {
        let mut h = Harness::with_fragment_shader(testing::bindless_fragment_shader());
        h.bindless_texture();
        let (tic, target) = (h.base + 0x1400 + 32, h.base);
        h.engine.regs.set(0x202, BLOCKS_WIDE * 16);
        h.engine.regs.set(0x203, BLOCKS_HIGH);
        h.engine.regs.set(0x204, 0xC2);
        h.engine.regs.set(0x300, BLOCKS_WIDE << 16);
        h.engine.regs.set(0x301, BLOCKS_HIGH << 16);
        let identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
        let mut ctx = h.ctx();
        for (word, value) in [
            (
                0,
                0x26 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16) | identity,
            ),
            (1, target as u32),
            (2, (target >> 32) as u32 | (2 << 21)),
            (3, BLOCKS_WIDE * 16 / 32),
            (4, (testing::TARGET_WIDTH - 1) | (1 << 23)),
            (5, testing::TARGET_HEIGHT - 1),
        ] {
            ctx.write_u32(tic + word * 4, value).unwrap();
        }
        h.write_vertex(0, [-1.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        h.write_vertex(1, [1.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
        h.write_vertex(2, [-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]);
        let mut software = Software;
        let renderer: &mut dyn Renderer = match gpu {
            Some(gpu) => gpu,
            None => &mut software,
        };
        for (i, word) in block.into_iter().enumerate() {
            h.engine.regs.set(0x360 + i as u32, word);
        }
        h.clear_with(renderer, [true; 4]).expect("the clear");
        let drawn = h.base + 0x3800;
        h.engine.regs.set(0x200, (drawn >> 32) as u32);
        h.engine.regs.set(0x201, drawn as u32);
        h.engine.regs.set(0x202, testing::TARGET_WIDTH * 4);
        h.engine.regs.set(0x203, testing::TARGET_HEIGHT);
        h.engine.regs.set(0x204, 0xD5);
        h.engine.regs.set(0x300, testing::TARGET_WIDTH << 16);
        h.engine.regs.set(0x301, testing::TARGET_HEIGHT << 16);
        h.draw_with(renderer).expect("the draw");
        h.flush_with(renderer);
        let ctx = h.ctx();
        (0..testing::TARGET_WIDTH * testing::TARGET_HEIGHT)
            .map(|i| ctx.read_u32(drawn + u64::from(i) * 4).unwrap())
            .collect::<Vec<u32>>()
    };
    let want = build(None);
    assert!(
        want.contains(&0xff00_00ff),
        "the blocks' red was not sampled: {want:x?}"
    );
    let (fallbacks, drawn, misses) = (gpu.fallbacks, gpu.drawn, gpu.texture_misses);
    let got = build(Some(&mut gpu));
    assert_eq!(gpu.fallbacks, fallbacks, "{:?}", gpu.last_fallback);
    assert_eq!(gpu.drawn, drawn + 1, "the draw did not run on the device");
    assert_eq!(
        gpu.texture_misses, misses,
        "the held texture was read from guest memory"
    );
    let _ = gpu.device.poll(wgpu::PollType::Poll);
    assert_eq!(gpu.device_error(), None, "the device rejected the pass");
    assert_eq!(got, want);
}

/// Three points of three colours, one hanging off the target's corner. No square edge of the
/// widths drawn lies on a pixel centre, where the renderers break ties apart.
fn three_points(h: &mut Harness, count: u32) {
    h.write_vertex(0, at_window(5.25, 2.75), [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, at_window(0.25, 7.25), [0.0, 1.0, 0.0, 1.0]);
    h.write_vertex(2, at_window(12.25, 4.25), [0.0, 0.0, 1.0, 1.0]);
    h.engine.last_draw.primitive = 0;
    h.engine.last_draw.count = count;
}

/// Points as wide as `PointSize` says, odd widths centred on a pixel and even ones on a
/// corner, are the squares the rasterizer draws, on the device.
#[test]
fn wide_points_draw_the_rasterizers_squares() {
    for size in [3.0f32, 2.0, 0.25] {
        agrees(|h| {
            three_points(h, 3);
            h.engine.regs.set(0x546, size.to_bits());
        });
    }
}

/// A point the vertex program sizes is as wide as it says once `PointSizeAttribute` is set.
#[test]
fn a_point_the_program_sizes_is_as_wide_on_the_device() {
    agrees(|h| {
        h.set_vertex_shader(&testing::point_size_vertex_shader(3.0));
        three_points(h, 3);
        h.engine.regs.set(0x644, 1);
    });
}

/// An indexed draw of wide points draws each index's vertex, in index order.
#[test]
fn an_indexed_draw_of_wide_points_draws_each_indexed_vertex() {
    agrees(|h| {
        three_points(h, 2);
        h.engine.regs.set(0x546, 3.0f32.to_bits());
        let indices = h.base + 0x3000;
        let mut ctx = h.ctx();
        for (i, index) in [2u16, 0].into_iter().enumerate() {
            ctx.write_run(indices + i as u64 * 2, &index.to_le_bytes())
                .unwrap();
        }
        let end = indices + 3;
        for (reg, value) in [
            (0x5F2, (indices >> 32) as u32),
            (0x5F3, indices as u32),
            (0x5F4, (end >> 32) as u32),
            (0x5F5, end as u32),
        ] {
            h.engine.regs.set(reg, value);
        }
        h.engine.last_draw.indexed = true;
        h.engine.last_draw.index_format = 1;
    });
}

/// A wide point's fragments read `gl_PointCoord` across its square as the rasterizer's do.
#[test]
fn a_wide_point_feeds_its_fragments_the_rasterizers_point_coordinates() {
    agrees_shading(
        || Harness::with_fragment_shader(testing::point_coord_fragment_shader()),
        |_| {},
        |h| {
            h.write_vertex(0, at_window(8.0, 4.0), [0.0; 4]);
            h.engine.last_draw.primitive = 0;
            h.engine.last_draw.count = 1;
            h.engine.regs.set(0x546, 4.0f32.to_bits());
        },
    );
}
