//! Full-pipeline draw tests.

use super::super::draw::{clip_near, culls, ClipVertex};
use super::super::setup::alpha_coverage;
use super::super::vertex::NUM_VARYINGS;
use super::*;
use crate::gpu::engine::threed::{CullState, Engine3D};
use crate::gpu::exec::ExecCtx;
use crate::gpu::renderer::Software;
use crate::gpu::testing::{two_colour_fragment_body, with_output_map, TARGET_HEIGHT, TARGET_WIDTH};

// Full-pipeline integration tests.

/// [`Harness`] split into the pieces these tests borrow separately.
pub(super) fn pipeline_harness() -> (Memory, AddressSpace, Engine3D) {
    pipeline_harness_with(solid_fragment_shader())
}

fn pipeline_harness_with(fragment_shader: Vec<u8>) -> (Memory, AddressSpace, Engine3D) {
    let h = Harness::with_fragment_shader(fragment_shader);
    (h.mem, h.vmm, h.engine)
}

#[test]
fn a_solid_colour_triangle_matches_a_clear_color_equivalent_fill() {
    let (mut mem, vmm, engine) = pipeline_harness();
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [0.2f32, 0.4, 0.6, 1.0];
    // Screen (0,0)-(16,0)-(0,8), w = 1: the upper triangle half.
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: true,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let expected = rt.format.encode(color).unwrap();
    // (12,6) is in the untouched half.
    assert_eq!(ctx.read_u32(rt.addr).unwrap() as u128, expected);
    assert_eq!(
        ctx.read_u32(rt.addr + rt.layout.offset(2 * 4, 2, 16 * 4) as u64)
            .unwrap() as u128,
        expected
    );
    assert_eq!(
        ctx.read_u32(rt.addr + rt.layout.offset(12 * 4, 6, 16 * 4) as u64)
            .unwrap(),
        0
    );
}

/// `SET_RT_LAYER` sends a draw to that layer of a layered target and leaves layer 0 alone.
/// Minecraft renders each face of its title panorama's cube map this way.
#[test]
fn a_draw_renders_into_the_layer_set_rt_layer_picks() {
    let (mut mem, vmm, mut engine) = pipeline_harness();
    // Two layers 0x2000 bytes apart; the array pitch counts words.
    engine.regs.set(0x206, 2);
    engine.regs.set(0x207, 0x800);
    engine.regs.set(0x573, 1);
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [0.2f32, 0.4, 0.6, 1.0];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let expected = rt.format.encode(color).unwrap();
    assert_eq!(ctx.read_u32(rt.addr + 0x2000).unwrap() as u128, expected);
    assert_eq!(ctx.read_u32(rt.addr).unwrap(), 0);
}

/// A warp shuffle reads the neighbouring lane's register.
#[test]
fn a_shuffling_fragment_shader_reads_the_pixel_beside_it() {
    let (mut mem, vmm, engine) = pipeline_harness_with(derivative_fragment_shader());
    let vbuf_addr = engine.vertex_array(0).start;
    // Red is `(x + 0.5) / 16`, so neighbours differ by 1/16.
    write_vertex(
        &mem,
        &vmm,
        vbuf_addr,
        0,
        [-1.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    );
    write_vertex(
        &mem,
        &vmm,
        vbuf_addr,
        1,
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
    );
    write_vertex(
        &mem,
        &vmm,
        vbuf_addr,
        2,
        [-1.0, -1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    );

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let pixel = |ctx: &mut ExecCtx, x: u32, y: u32| {
        let raw = ctx
            .read_pixel(rt.addr + rt.texel_offset(x, y) as u64, 4)
            .unwrap();
        rt.format.decode(raw).unwrap()
    };
    let close = |got: f32, want: f32| (got - want).abs() < 1.0 / 255.0;

    // Lane 0 reads lane 1, half a pixel further along in each direction.
    let left = pixel(&mut ctx, 0, 0);
    assert!(close(left[0], 1.0 / 16.0), "dFdx at (0,0): {left:?}");
    assert!(
        close(left[1], 1.5 / 16.0),
        "the neighbour's own value: {left:?}"
    );
    // Lane 1 differences the other way; negative clamps to zero.
    let right = pixel(&mut ctx, 1, 0);
    assert!(close(right[0], 0.0), "dFdx at (1,0): {right:?}");
    assert!(
        close(right[1], 0.5 / 16.0),
        "the neighbour's own value: {right:?}"
    );
}

/// The colour write mask keeps the channels it turns off, and a mask with
/// nothing set writes no colour at all.
#[test]
fn a_masked_channel_keeps_what_the_target_already_held() {
    let full = [0.2f32, 0.4, 0.6, 0.25];
    // Whatever the target held before the draw, in the same format.
    let before = [1.0f32, 1.0, 1.0, 1.0];

    // `0x1111` is every channel, `0x0111` drops alpha, `0` drops all four.
    for (mask, expected) in [
        (0x1111u32, Some([full[0], full[1], full[2], full[3]])),
        (0x0111, Some([full[0], full[1], full[2], before[3]])),
        (0x1000, Some([before[0], before[1], before[2], full[3]])),
        (0, None),
    ] {
        let (mut mem, vmm, mut engine) = pipeline_harness();
        engine.regs.set(0x680, mask);
        let vbuf_addr = engine.vertex_array(0).start;
        for (i, pos) in [
            [-1.0f32, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [-1.0, -1.0, 0.0, 1.0],
        ]
        .into_iter()
        .enumerate()
        {
            write_vertex(&mem, &vmm, vbuf_addr, i as u32, pos, full);
        }

        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let mut ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        let rt = engine.render_target(0).unwrap().unwrap();
        let held = rt.format.encode(before).unwrap();
        ctx.write_pixel(rt.addr, rt.format.bytes_per_pixel, held)
            .unwrap();

        draw(&engine, &mut ctx).unwrap();

        let want = match expected {
            Some(colour) => rt.format.encode(colour).unwrap(),
            // Nothing written: the target still holds what it did.
            None => held,
        };
        assert_eq!(
            ctx.read_u32(rt.addr).unwrap() as u128,
            want,
            "mask {mask:#06x}"
        );
    }
}

/// Zero mask registers (never written) must still draw.
#[test]
fn an_unwritten_write_mask_lets_every_channel_through() {
    assert_eq!(Engine3D::new().color_mask(0), [true; 4]);
    assert_eq!(Engine3D::new().color_mask(7), [true; 4]);
}

#[test]
fn a_multisampled_edge_covers_some_samples_of_a_pixel_and_not_others() {
    // 8x4 pixels of 2x2 samples; the hypotenuse crosses pixel (7, 0).
    let (mut mem, vmm, mut engine) = pipeline_harness();
    engine.regs.set(0x300, 8 << 16); // viewport width, in pixels
    engine.regs.set(0x301, 4 << 16); // viewport height, in pixels
    engine.regs.set(0x54D, 1); // MultisampleEnable
    engine.regs.set(0x574, 2); // MultisampleMode = 2x2
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [1.0f32, 1.0, 1.0, 1.0];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let texel = |ctx: &ExecCtx, x: u32, y: u32| {
        ctx.read_u32(rt.addr + rt.texel_offset(x, y) as u64)
            .unwrap()
    };
    // Pixel (0, 0) is wholly inside: all four of its texels are written.
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        assert_ne!(texel(&ctx, x, y), 0, "texel ({x}, {y}) of a covered pixel");
    }
    // Pixel (7, 0) straddles the edge; only texel (14, 0) is inside.
    assert_ne!(texel(&ctx, 14, 0), 0, "the covered sample of pixel (7, 0)");
    for (x, y) in [(15, 0), (14, 1), (15, 1)] {
        assert_eq!(texel(&ctx, x, y), 0, "texel ({x}, {y}) is outside the edge");
    }
    // Pixel (7, 3) is wholly outside.
    for (x, y) in [(14, 6), (15, 6), (14, 7), (15, 7)] {
        assert_eq!(
            texel(&ctx, x, y),
            0,
            "texel ({x}, {y}) of an uncovered pixel"
        );
    }
}

/// 8x4 pixels of 2x2 samples, pixel (0, 0) wholly covered.
fn multisampled_harness() -> (Memory, AddressSpace, Engine3D) {
    let (mem, vmm, mut engine) = pipeline_harness();
    engine.regs.set(0x300, 8 << 16); // viewport width, in pixels
    engine.regs.set(0x301, 4 << 16); // viewport height, in pixels
    engine.regs.set(0x54D, 1); // MultisampleEnable
    engine.regs.set(0x574, 2); // MultisampleMode = 2x2
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [1.0f32, 1.0, 1.0, 1.0];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);
    (mem, vmm, engine)
}

#[test]
fn a_sample_mask_keeps_only_the_samples_it_names() {
    let (mut mem, vmm, mut engine) = multisampled_harness();
    engine.regs.set(0x3EF, 0b0001); // MultisampleSampleMask: sample 0 only

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let texel = |ctx: &ExecCtx, x: u32, y: u32| {
        ctx.read_u32(rt.addr + rt.texel_offset(x, y) as u64)
            .unwrap()
    };
    assert_ne!(texel(&ctx, 0, 0), 0, "sample 0 is in the mask");
    for (x, y) in [(1, 0), (0, 1), (1, 1)] {
        assert_eq!(texel(&ctx, x, y), 0, "texel ({x}, {y}) is masked off");
    }
}

#[test]
fn alpha_to_coverage_turns_half_alpha_into_half_the_samples() {
    let (mut mem, vmm, mut engine) = multisampled_harness();
    engine.regs.set(0x54F, 1); // MultisampleControl: AlphaToCoverage
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [1.0f32, 1.0, 1.0, 0.5];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    // Half alpha keeps two of four samples.
    let rt = engine.render_target(0).unwrap().unwrap();
    let texel = |ctx: &ExecCtx, x: u32, y: u32| {
        ctx.read_u32(rt.addr + rt.texel_offset(x, y) as u64)
            .unwrap()
    };
    assert_ne!(texel(&ctx, 0, 0), 0);
    assert_ne!(texel(&ctx, 1, 0), 0);
    assert_eq!(texel(&ctx, 0, 1), 0);
    assert_eq!(texel(&ctx, 1, 1), 0);
}

#[test]
fn alpha_to_coverage_spans_none_to_all_of_the_samples() {
    assert_eq!(alpha_coverage(0.0, 4), 0);
    assert_eq!(alpha_coverage(0.25, 4), 0b0001);
    assert_eq!(alpha_coverage(0.5, 4), 0b0011);
    assert_eq!(alpha_coverage(1.0, 4), u32::MAX);
    // Out-of-range alpha clamps rather than shifting past the sample count.
    assert_eq!(alpha_coverage(2.0, 4), u32::MAX);
    assert_eq!(alpha_coverage(-1.0, 4), 0);
    assert_eq!(alpha_coverage(1.0, 16), u32::MAX);
}

/// A draw honours RenderTargetControl's mapping, as a clear does.
#[test]
fn a_draw_follows_the_render_target_control_mapping() {
    let (mut mem, vmm, mut engine) = pipeline_harness();
    let slot0 = engine.render_target(0).unwrap().unwrap().addr;
    let slot1 = slot0 + 0x800;
    // Bind a second target in physical slot 1, same 16x8 pitch-linear form.
    engine.regs.set(0x210, (slot1 >> 32) as u32);
    engine.regs.set(0x211, slot1 as u32);
    engine.regs.set(0x212, 16 * 4);
    engine.regs.set(0x213, 8);
    engine.regs.set(0x214, 0xD5);
    engine.regs.set(0x215, 1 << 12);
    engine.regs.set(0x216, 1);
    // One target in use, and logical 0 maps onto physical slot 1.
    engine.regs.set(0x487, 1 | (1 << 4));
    assert_eq!(engine.render_target_slot(0), 1);

    let vbuf_addr = engine.vertex_array(0).start;
    let color = [1.0f32, 1.0, 1.0, 1.0];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let expected = engine
        .render_target(0)
        .unwrap()
        .unwrap()
        .format
        .encode(color);
    assert_eq!(
        ctx.read_u32(slot1).unwrap() as u128,
        expected.unwrap(),
        "the draw belongs in slot 1"
    );
    assert_eq!(
        ctx.read_u32(slot0).unwrap(),
        0,
        "slot 0 is not the mapped target"
    );
}

#[test]
fn an_indexed_draw_reads_its_vertices_through_the_index_buffer() {
    // The same half, vertices reversed and put back by an index buffer.
    let (mut mem, vmm, mut engine) = pipeline_harness();
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [0.2f32, 0.4, 0.6, 1.0];
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, -1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, 1.0, 0.0, 1.0], color);

    // A u16 index buffer of [2, 1, 0], right after the vertex data.
    let ibuf_addr = vbuf_addr + 3 * 32;
    {
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let mut ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        ctx.write_u32(ibuf_addr, 2 | (1 << 16)).unwrap();
        ctx.write_u32(ibuf_addr + 4, 0).unwrap();
    }
    engine.regs.set(0x5F2, (ibuf_addr >> 32) as u32);
    engine.regs.set(0x5F3, ibuf_addr as u32);
    engine.last_draw = DrawCall {
        primitive: 4,
        first: 0,
        count: 3,
        indexed: true,
        index_format: 1,
        base_vertex: 0,
        indirect: false,
    };

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: true,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let expected = rt.format.encode(color).unwrap();
    assert_eq!(ctx.read_u32(rt.addr).unwrap() as u128, expected);
    assert_eq!(
        ctx.read_u32(rt.addr + rt.layout.offset(2 * 4, 2, 16 * 4) as u64)
            .unwrap() as u128,
        expected
    );
    assert_eq!(
        ctx.read_u32(rt.addr + rt.layout.offset(12 * 4, 6, 16 * 4) as u64)
            .unwrap(),
        0
    );
}

#[test]
fn a_base_vertex_moves_every_index_along_the_vertex_buffer() {
    // Indices [0, 1, 2] with a base of 3 name the half at vertices 3..6, not the point at 0..3.
    let (mut mem, vmm, mut engine) = pipeline_harness();
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [0.2f32, 0.4, 0.6, 1.0];
    for i in 0..3 {
        write_vertex(&mem, &vmm, vbuf_addr, i, [-1.0, -1.0, 0.0, 1.0], color);
    }
    write_vertex(&mem, &vmm, vbuf_addr, 3, [-1.0, -1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 4, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 5, [-1.0, 1.0, 0.0, 1.0], color);
    // The harness's limit covers three vertices; this buffer holds six.
    engine.regs.set(0x7C1, vbuf_addr as u32 + 6 * 32);

    let ibuf_addr = vbuf_addr + 6 * 32;
    {
        let mut host1x = Host1x::new();
        let mut stats = Default::default();
        let mut ctx = ExecCtx {
            mem: &mut mem,
            vmm: &vmm,
            as_id: 0,
            host1x: &mut host1x,
            stats: &mut stats,
            trace: false,
        };
        ctx.write_u32(ibuf_addr, 1 << 16).unwrap();
        ctx.write_u32(ibuf_addr + 4, 2).unwrap();
    }
    engine.regs.set(0x5F2, (ibuf_addr >> 32) as u32);
    engine.regs.set(0x5F3, ibuf_addr as u32);
    engine.last_draw = DrawCall {
        primitive: 4,
        first: 0,
        count: 3,
        indexed: true,
        index_format: 1,
        base_vertex: 3,
        indirect: false,
    };

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: false,
    };
    draw(&engine, &mut ctx).unwrap();

    let rt = engine.render_target(0).unwrap().unwrap();
    let expected = rt.format.encode(color).unwrap();
    assert_eq!(
        ctx.read_u32(rt.addr + rt.layout.offset(2 * 4, 2, 16 * 4) as u64)
            .unwrap() as u128,
        expected,
        "the half at vertices 3..6 was not drawn"
    );
}

#[test]
fn a_negative_base_vertex_counts_back_from_the_index() {
    let call = DrawCall {
        base_vertex: -2,
        ..DrawCall::default()
    };
    assert_eq!(call.vertex_of(5), 3);
}

#[test]
fn back_face_culling_drops_the_wrongly_wound_triangle() {
    let (mut mem, vmm, mut engine) = pipeline_harness();
    let vbuf_addr = engine.vertex_array(0).start;
    let color = [0.2f32, 0.4, 0.6, 1.0];
    // Clockwise in window space through the mirroring viewport: the back face.
    write_vertex(&mem, &vmm, vbuf_addr, 0, [-1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 1, [1.0, 1.0, 0.0, 1.0], color);
    write_vertex(&mem, &vmm, vbuf_addr, 2, [-1.0, -1.0, 0.0, 1.0], color);

    // OGL_SET_CULL enable, front = CCW, cull = BACK.
    engine.regs.set(0x646, 1);
    engine.regs.set(0x647, 0x901);
    engine.regs.set(0x648, 0x405);

    let mut host1x = Host1x::new();
    let mut stats = Default::default();
    let mut ctx = ExecCtx {
        mem: &mut mem,
        vmm: &vmm,
        as_id: 0,
        host1x: &mut host1x,
        stats: &mut stats,
        trace: true,
    };
    draw(&engine, &mut ctx).unwrap();
    let rt = engine.render_target(0).unwrap().unwrap();
    assert_eq!(
        ctx.read_u32(rt.addr).unwrap(),
        0,
        "a back face must not be drawn"
    );

    // Culling the front face instead draws it.
    engine.regs.set(0x648, 0x404);
    draw(&engine, &mut ctx).unwrap();
    assert_eq!(
        ctx.read_u32(rt.addr).unwrap() as u128,
        rt.format.encode(color).unwrap()
    );
}

/// A face is judged by its winding in window space, whatever the viewport did.
#[test]
fn a_face_is_judged_by_its_winding_in_window_space() {
    let cull = |front_ccw| CullState {
        enabled: true,
        front_ccw,
        cull_front: false,
        cull_back: true,
    };
    // Counter-clockwise as the target holds it: down the left edge, then
    // across the top.
    let ccw = [
        ScreenVertex { x: 0.0, y: 0.0 },
        ScreenVertex { x: 0.0, y: 720.0 },
        ScreenVertex { x: 1280.0, y: 0.0 },
    ];
    // Clockwise: across the top, then down to the bottom-left corner.
    let cw = [ccw[0], ccw[2], ccw[1]];
    // Tomodachi Life: front=CCW, and its quad lands counter-clockwise.
    assert!(!culls(cull(true), ccw), "a front face survives");
    assert!(culls(cull(true), cw));
    // Echoes of Wisdom: front=CCW reversed by FlipY, so clockwise is
    // front, and its quad lands clockwise.
    assert!(!culls(cull(false), cw), "a front face survives");
    assert!(culls(cull(false), ccw));
}

#[test]
fn a_triangle_crossing_the_near_plane_is_clipped_not_projected() {
    // One vertex behind the eye.
    let far = ClipVertex {
        clip: [-1.0, 1.0, 0.0, 1.0],
        varyings: [[0.0; 4]; NUM_VARYINGS],
    };
    let also_far = ClipVertex {
        clip: [1.0, 1.0, 0.0, 1.0],
        varyings: [[0.0; 4]; NUM_VARYINGS],
    };
    let behind = ClipVertex {
        clip: [0.0, -1.0, 0.0, -1.0],
        varyings: [[0.0; 4]; NUM_VARYINGS],
    };

    let pieces = clip_near([far, also_far, behind]);
    assert_eq!(pieces.len(), 2, "a triangle cut by one plane fans into two");
    for piece in &pieces {
        for v in piece {
            assert!(
                v.clip[3] > 0.0,
                "no vertex may survive at or behind the eye"
            );
        }
    }

    // Wholly in front: untouched. Wholly behind: gone.
    assert_eq!(clip_near([far, also_far, far]).len(), 1);
    assert!(clip_near([behind, behind, behind]).is_empty());
}

#[test]
fn the_other_triangle_topologies_assemble() {
    assert_eq!(
        assemble(Primitive::TriangleFan, 5),
        vec![[0, 1, 2], [0, 2, 3], [0, 3, 4]]
    );
    assert_eq!(assemble(Primitive::Quads, 4), vec![[0, 1, 2], [0, 2, 3]]);
    assert_eq!(
        assemble(Primitive::QuadStrip, 4),
        vec![[0, 1, 2], [2, 1, 3]]
    );
    assert!(assemble(Primitive::Lines, 6).is_empty());
    assert_eq!(assemble_lines(Primitive::Lines, 5), vec![[0, 1], [2, 3]]);
    assert_eq!(
        assemble_lines(Primitive::LineStrip, 3),
        vec![[0, 1], [1, 2]]
    );
    assert_eq!(
        assemble_lines(Primitive::LineLoop, 3),
        vec![[0, 1], [1, 2], [2, 0]]
    );
    assert!(assemble_lines(Primitive::Triangles, 6).is_empty());
    assert!(assemble(Primitive::Points, 6).is_empty());
}

fn only_shades_vertices(h: &mut Harness) -> bool {
    let ctx = ExecCtx {
        mem: &h.mem,
        vmm: &h.vmm,
        as_id: h.as_id,
        host1x: &mut h.host1x,
        stats: &mut h.stats,
        trace: false,
    };
    super::super::only_shades_vertices(&h.engine, &ctx).unwrap()
}

/// Set the harness drawing `count` vertices from the first as `primitive`.
fn draw_as(h: &mut Harness, primitive: u32, first: u32, count: u32) {
    h.engine.last_draw = DrawCall {
        primitive,
        first,
        count,
        indexed: false,
        index_format: 0,
        base_vertex: 0,
        indirect: false,
    };
}

/// Fill the target with [`UNTOUCHED`].
fn fill_target(h: &mut Harness) {
    let base = h.base;
    let mut ctx = h.ctx();
    for i in 0..u64::from(TARGET_WIDTH * TARGET_HEIGHT) {
        ctx.write_u32(base + i * 4, UNTOUCHED).unwrap();
    }
}

/// The clip position the harness's viewport puts at window position `(x, y)`.
fn at_window(x: f32, y: f32) -> [f32; 4] {
    [
        x / (TARGET_WIDTH as f32 / 2.0) - 1.0,
        1.0 - y / (TARGET_HEIGHT as f32 / 2.0),
        0.0,
        1.0,
    ]
}

/// The pixels of the target holding `texel`, as `(x, y)`.
fn pixels_holding(h: &mut Harness, texel: u32) -> Vec<(u32, u32)> {
    h.target()
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t == texel)
        .map(|(i, _)| (i as u32 % TARGET_WIDTH, i as u32 / TARGET_WIDTH))
        .collect()
}

/// Every pixel from `(x0, y0)` to `(x1, y1)`, inclusive, row by row.
fn square(x0: u32, y0: u32, x1: u32, y1: u32) -> Vec<(u32, u32)> {
    (y0..=y1)
        .flat_map(|y| (x0..=x1).map(move |x| (x, y)))
        .collect()
}

/// Nintendo Switch Sports resets records in memory with a points draw whose vertex shader
/// only stores, under a fragment program whose output map is empty: its stores land and no
/// pixel changes, so it only shades vertices.
#[test]
fn a_store_only_points_draw_lands_its_stores_and_writes_no_pixel() {
    let mut h = Harness::with_fragment_shader(with_output_map(0, two_colour_fragment_body()));
    let dest = h.base + 0x1000;
    h.set_vertex_shader(&crate::gpu::testing::vertex_id_store_shader(dest));
    fill_target(&mut h);
    draw_as(&mut h, 0, 5, 3);
    assert!(only_shades_vertices(&mut h), "a store-only points draw");

    h.draw_with(&mut Software).unwrap();
    assert_eq!(
        h.vmm.read_u32(&h.mem, dest).unwrap(),
        7,
        "the last vertex's store"
    );
    assert!(
        h.target().iter().all(|&t| t == UNTOUCHED),
        "an empty output map writes no colour"
    );

    // A triangle draw is the rasterizer's whole job.
    h.engine.last_draw.primitive = 4;
    assert!(!only_shades_vertices(&mut h));
}

/// A points draw whose fragment program writes colour draws pixels, so it is more than its
/// vertices.
#[test]
fn a_store_only_points_draw_writing_colour_draws_pixels() {
    let mut h = Harness::new();
    h.set_vertex_shader(&crate::gpu::testing::vertex_id_store_shader(
        h.base + 0x1000,
    ));
    draw_as(&mut h, 0, 0, 1);
    assert!(!only_shades_vertices(&mut h));
}

/// A draw that reaches no pixel still runs its vertex shader first, as hardware does, so
/// what it stores lands: with no fragment program and depth untouched, or with both faces
/// culled.
#[test]
fn a_draw_reaching_no_pixel_lands_what_its_vertex_shader_stores() {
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
        h.set_vertex_shader(&crate::gpu::testing::vertex_id_store_shader(dest));
        draw_as(&mut h, 4, 5, 3);
        set_up(&mut h);
        assert!(only_shades_vertices(&mut h));
        h.draw_with(&mut Software).unwrap();
        assert_eq!(h.vmm.read_u32(&h.mem, dest).unwrap(), 7);
    }
}

/// A store-only line draw under a fragment program that writes no colour only shades its
/// vertices, as a points draw does.
#[test]
fn a_store_only_lines_draw_lands_its_stores_and_writes_no_pixel() {
    let mut h = Harness::with_fragment_shader(with_output_map(0, two_colour_fragment_body()));
    let dest = h.base + 0x1000;
    h.set_vertex_shader(&crate::gpu::testing::vertex_id_store_shader(dest));
    fill_target(&mut h);
    draw_as(&mut h, 1, 5, 4);
    assert!(only_shades_vertices(&mut h), "a store-only lines draw");
    h.draw_with(&mut Software).unwrap();
    assert_eq!(h.vmm.read_u32(&h.mem, dest).unwrap(), 8);
    assert!(h.target().iter().all(|&t| t == UNTOUCHED));
}

/// Draw `ends` as a lines draw in opaque red to blue, and give the pixels it lit.
fn line(h: &mut Harness, ends: &[(f32, f32)], primitive: u32) -> Vec<(u32, u32)> {
    for (i, &(x, y)) in ends.iter().enumerate() {
        h.write_vertex(i as u32, at_window(x, y), [1.0, 0.0, 0.0, 1.0]);
    }
    h.engine
        .regs
        .set(0x7C1, h.vertices() as u32 + ends.len() as u32 * 32);
    draw_as(h, primitive, 0, ends.len() as u32);
    h.draw_with(&mut Software).unwrap();
    pixels_holding(h, RED)
}

/// A one-pixel line lights the pixel centres within half a pixel of it, between its ends.
#[test]
fn a_line_lights_the_pixels_along_it() {
    let row = |y: u32, xs: std::ops::Range<u32>| xs.map(|x| (x, y)).collect::<Vec<_>>();
    assert_eq!(
        line(&mut Harness::new(), &[(1.5, 1.5), (9.5, 1.5)], 1),
        row(1, 1..9)
    );
    let column: Vec<_> = (0..7).map(|y| (2, y)).collect();
    assert_eq!(
        line(&mut Harness::new(), &[(2.5, 0.0), (2.5, 7.0)], 1),
        column
    );
    // Shallower than 45 degrees, a column holds one pixel or, where the line runs between
    // two centres, both.
    let mut lit = line(&mut Harness::new(), &[(0.2, 0.7), (13.3, 5.9)], 1);
    lit.sort();
    assert_eq!(
        lit,
        vec![
            (0, 0),
            (1, 1),
            (2, 1),
            (3, 1),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 3),
            (7, 3),
            (8, 3),
            (8, 4),
            (9, 4),
            (10, 4),
            (11, 5),
            (12, 5)
        ]
    );
}

#[test]
fn a_line_strip_joins_its_vertices_and_a_loop_closes() {
    let ends = [(1.0, 1.25), (6.25, 1.25), (6.25, 5.0)];
    let strip = line(&mut Harness::new(), &ends, 3);
    let mut want: Vec<_> = (1..6)
        .map(|x| (x, 1))
        .chain((1..5).map(|y| (6, y)))
        .collect();
    want.sort_by_key(|&(x, y)| (y, x));
    assert_eq!(strip, want);

    // The loop adds the diagonal back from the last vertex to the first.
    let closed = line(&mut Harness::new(), &ends, 2);
    assert!(strip.iter().all(|pixel| closed.contains(pixel)));
    assert!(closed.contains(&(4, 3)), "{closed:?}");
    assert!(closed.contains(&(2, 2)), "{closed:?}");
}

/// `LineWidthAliased` (0x4ED) widens a line across itself; `LineWidthSmooth` (0x4EC) takes
/// over while `LineAntiAliasEnable` (0x55C) is set.
#[test]
fn a_line_width_widens_it_across_itself() {
    let mut h = Harness::new();
    h.engine.regs.set(0x4ED, 3.0f32.to_bits());
    let lit = line(&mut h, &[(1.5, 3.5), (9.5, 3.5)], 1);
    let want: Vec<_> = (2..5).flat_map(|y| (1..9).map(move |x| (x, y))).collect();
    assert_eq!(lit, want);

    let mut h = Harness::new();
    h.engine.regs.set(0x4ED, 3.0f32.to_bits());
    h.engine.regs.set(0x55C, 1);
    assert_eq!(line(&mut h, &[(1.5, 3.5), (9.5, 3.5)], 1).len(), 8);
}

/// A line's colour runs from one vertex's to the other's.
#[test]
fn a_line_interpolates_its_varyings_along_it() {
    let mut h = Harness::new();
    h.write_vertex(0, at_window(0.0, 0.5), [0.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, at_window(16.0, 0.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 1, 0, 2);
    h.draw_with(&mut Software).unwrap();
    let reds: Vec<u32> = h.target()[..TARGET_WIDTH as usize]
        .iter()
        .map(|t| t & 0xff)
        .collect();
    assert!(reds.windows(2).all(|w| w[0] < w[1]), "{reds:?}");
    // Pixel 8's centre is 8.5 of 16 along: about 136 of 255.
    assert!((reds[8] as i32 - 136).abs() <= 1, "{reds:?}");
}

/// The part of a line behind the eye is clipped away, and a line wholly behind it or of no
/// length draws nothing.
#[test]
fn a_line_is_clipped_at_the_eye() {
    let mut h = Harness::new();
    h.write_vertex(0, at_window(1.0, 1.5), [1.0, 0.0, 0.0, 1.0]);
    // Behind the eye, on the same row; the line runs off the right edge before reaching it.
    h.write_vertex(1, [3.0, -0.625, 0.0, -1.0], [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 1, 0, 2);
    h.draw_with(&mut Software).unwrap();
    let row: Vec<_> = (1..TARGET_WIDTH).map(|x| (x, 1)).collect();
    assert_eq!(pixels_holding(&mut h, RED), row);

    let mut h = Harness::new();
    h.write_vertex(0, [0.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, [0.5, 0.0, 0.0, -2.0], [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(2, at_window(3.5, 3.5), [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(3, at_window(3.5, 3.5), [1.0, 0.0, 0.0, 1.0]);
    h.engine.regs.set(0x7C1, h.vertices() as u32 + 4 * 32);
    draw_as(&mut h, 1, 0, 4);
    h.draw_with(&mut Software).unwrap();
    assert!(pixels_holding(&mut h, RED).is_empty());
}

#[test]
fn a_point_covers_the_pixel_its_centre_lands_in() {
    let mut h = Harness::new();
    h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, at_window(12.25, 6.75), [0.0, 0.0, 1.0, 1.0]);
    draw_as(&mut h, 0, 0, 2);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), vec![(5, 2)]);
    assert_eq!(pixels_holding(&mut h, BLUE), vec![(12, 6)]);
    assert_eq!(
        pixels_holding(&mut h, 0).len() as u32,
        TARGET_WIDTH * TARGET_HEIGHT - 2
    );
}

/// A point on the corner of four pixels takes exactly one of them: the one two triangles
/// over its square cover, by the fill rule triangles follow.
#[test]
fn a_point_on_a_pixel_corner_takes_the_pixel_its_square_covers() {
    let mut h = Harness::new();
    h.write_vertex(0, at_window(8.0, 4.0), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    let point = pixels_holding(&mut h, RED);
    assert_eq!(point.len(), 1, "{point:?}");

    let mut h = Harness::new();
    for (i, (x, y)) in [(7.5, 3.5), (8.5, 3.5), (8.5, 4.5), (7.5, 4.5)]
        .into_iter()
        .enumerate()
    {
        h.write_vertex(i as u32, at_window(x, y), [1.0, 0.0, 0.0, 1.0]);
    }
    h.engine.regs.set(0x7C1, h.vertices() as u32 + 4 * 32);
    draw_as(&mut h, 7, 0, 4);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(point, pixels_holding(&mut h, RED));
}

#[test]
fn a_point_behind_the_eye_draws_nothing() {
    let mut h = Harness::new();
    h.write_vertex(0, [0.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 1.0]);
    h.write_vertex(1, [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 2);
    h.draw_with(&mut Software).unwrap();
    assert!(pixels_holding(&mut h, RED).is_empty());
}

/// `PointSize` (0x546) widens every point into a square centred on it.
#[test]
fn a_point_size_draws_a_square_of_pixels() {
    let mut h = Harness::new();
    h.engine.regs.set(0x546, 3.0f32.to_bits());
    h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), square(4, 1, 6, 3));

    // Even widths centre on a pixel corner.
    h.engine.regs.set(0x546, 2.0f32.to_bits());
    h.write_vertex(0, at_window(10.0, 4.0), [0.0, 0.0, 1.0, 1.0]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, BLUE), square(9, 3, 10, 4));
}

/// A square that hangs off the target draws the part on it.
#[test]
fn a_wide_point_off_the_edge_draws_what_lands_on_the_target() {
    let mut h = Harness::new();
    h.engine.regs.set(0x546, 3.0f32.to_bits());
    h.write_vertex(0, at_window(0.5, 7.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), square(0, 6, 1, 7));
}

/// The vertex program's `a[0x6c]` sizes points only once `PointSizeAttribute` (0x644) says so.
#[test]
fn a_point_takes_the_programs_size_only_when_told_to() {
    let mut h = Harness::new();
    h.set_vertex_shader(&crate::gpu::testing::point_size_vertex_shader(3.0));
    h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), vec![(5, 2)]);

    h.engine.regs.set(0x644, 1);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), square(4, 1, 6, 3));
}

/// A size below one pixel, and an unwritten `PointSize`, still draw one pixel.
#[test]
fn a_point_is_never_narrower_than_a_pixel() {
    let mut h = Harness::new();
    h.engine.regs.set(0x546, 0.25f32.to_bits());
    h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), vec![(5, 2)]);
}

/// A point's fragments read `gl_PointCoord` running from 0 at its square's upper left to 1
/// at its lower right, through each pixel's centre.
#[test]
fn a_point_feeds_its_fragments_their_place_across_it() {
    let mut h = Harness::with_fragment_shader(crate::gpu::testing::point_coord_fragment_shader());
    h.engine.regs.set(0x546, 4.0f32.to_bits());
    h.write_vertex(0, at_window(8.0, 4.0), [0.0; 4]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    let target = h.target();
    let texel = |x: u32, y: u32| target[(y * TARGET_WIDTH + x) as usize];
    let s = |x: u32, y: u32| texel(x, y) & 0xff;
    let t = |x: u32, y: u32| texel(x, y) >> 8 & 0xff;
    // The square runs from 6 to 10 across and 2 to 6 down; centres sit an eighth in, and
    // the shader scales by 0.75.
    for (i, (x, y)) in (6..10).zip(2..6).enumerate() {
        let want = ((2 * i + 1) as f32 / 8.0 * 0.75 * 255.0).round() as i32;
        assert!(
            (s(x, 2) as i32 - want).abs() <= 1,
            "s at column {x}: {}",
            s(x, 2)
        );
        assert!(
            (t(6, y) as i32 - want).abs() <= 1,
            "t at row {y}: {}",
            t(6, y)
        );
        assert_eq!(s(x, 5), s(x, 2), "s is constant down a column");
        assert_eq!(t(9, y), t(6, y), "t is constant along a row");
    }
}

/// A triangle's fragments read `gl_PointCoord` as the centre of a point: 0.5, which the
/// shader scales to 0.375.
#[test]
fn a_triangle_reads_the_point_coordinate_at_the_centre() {
    let mut h = Harness::with_fragment_shader(crate::gpu::testing::point_coord_fragment_shader());
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    let texel = h.texel(1, 1);
    assert!((texel & 0xff).abs_diff(96) <= 1, "{texel:#x}");
    assert!((texel >> 8 & 0xff).abs_diff(96) <= 1, "{texel:#x}");
}

/// A point takes its vertex's depth, and is tested by it.
#[test]
fn a_point_is_depth_tested_at_its_vertex_depth() {
    let mut h = Harness::new();
    // GL_LESS against a zeroed depth surface: nothing nearer than 0 passes.
    h.depth_target(0x0201);
    h.write_vertex(0, at_window(5.5, 2.5), [1.0, 0.0, 0.0, 1.0]);
    draw_as(&mut h, 0, 0, 1);
    h.draw_with(&mut Software).unwrap();
    assert!(pixels_holding(&mut h, RED).is_empty());

    // GL_GEQUAL at depth 0.5 passes and writes it.
    h.engine
        .regs
        .set(crate::gpu::testing::DEPTH_TEST_FUNC, 0x0206);
    let mut position = at_window(5.5, 2.5);
    position[2] = 0.5;
    h.write_vertex(0, position, [1.0, 0.0, 0.0, 1.0]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(pixels_holding(&mut h, RED), vec![(5, 2)]);
    let written = h.depth();
    let width = TARGET_WIDTH as usize;
    assert_ne!(written[2 * width + 5], 0, "the point wrote its depth");
    assert_eq!(
        written.iter().filter(|&&d| d != 0).count(),
        1,
        "and only its own pixel's"
    );
}

/// A fragment program whose header maps no output writes no colour, whatever its registers
/// hold: hardware writes only the components the map names.
#[test]
fn a_fragment_program_mapping_no_output_writes_no_colour() {
    let mut h = Harness::with_fragment_shader(with_output_map(0, two_colour_fragment_body()));
    fill_target(&mut h);
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    assert!(h.target().iter().all(|&t| t == UNTOUCHED));
}

/// The first texel of the target `RenderTargetControl` maps output 0 to, and of slot 1's.
fn first_texels(h: &mut Harness) -> (u32, u32) {
    (h.target()[0], h.second_target_texels()[0])
}

const RED: u32 = 0xff00_00ff;
const BLUE: u32 = 0xffff_0000;
const UNTOUCHED: u32 = 0x1234_5678;

/// Breath of the Wild writes its G-buffer through six outputs at once; each lands in the
/// target its slot holds.
#[test]
fn a_draw_writes_each_colour_output_into_its_own_target() {
    let mut h = Harness::with_fragment_shader(with_output_map(0xFF, two_colour_fragment_body()));
    h.second_target(UNTOUCHED, 2);
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(first_texels(&mut h), (RED, BLUE));
    // Outside the triangle neither target is touched.
    assert_eq!(
        h.second_target_texels()[(TARGET_WIDTH * TARGET_HEIGHT - 1) as usize],
        UNTOUCHED
    );
}

/// A target bound past output 0 that the output map leaves out keeps what it holds: Breath
/// of the Wild binds one surface to two slots and writes only one of them.
#[test]
fn an_output_the_map_leaves_out_keeps_its_target() {
    let mut h = Harness::with_fragment_shader(with_output_map(0x0F, two_colour_fragment_body()));
    h.second_target(UNTOUCHED, 2);
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(first_texels(&mut h), (RED, UNTOUCHED));
}

/// Registers are numbered past written targets only, so output 1 reads `r0` onward when the
/// map leaves output 0 out, and output 0 still lands as opaque black.
#[test]
fn an_output_after_an_unwritten_one_reads_the_first_registers() {
    let mut h = Harness::with_fragment_shader(with_output_map(0xF0, two_colour_fragment_body()));
    h.second_target(UNTOUCHED, 2);
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(first_texels(&mut h), (0xff00_0000, RED));
}

/// Without `RenderTargetControl` counting it, slot 1 is not written.
#[test]
fn a_draw_of_one_output_leaves_slot_one_alone() {
    let mut h = Harness::with_fragment_shader(with_output_map(0xFF, two_colour_fragment_body()));
    h.second_target(UNTOUCHED, 1);
    h.triangle([0.0; 4]);
    h.draw_with(&mut Software).unwrap();
    assert_eq!(first_texels(&mut h), (RED, UNTOUCHED));
}
