//! Software compute dispatch: reads the [`Qmd`], decodes the program and runs one
//! [`Invocation`] per thread. Threads run serially, suspending at barriers and warp
//! instructions until their CTA or warp catches up.

use crate::gpu::engine::compute::EngineCompute;
use crate::gpu::exec::ExecCtx;
use crate::gpu::qmd::{ConstantBuffer, Qmd, Release, CONSTANT_BUFFERS, QMD_WORDS};
use crate::gpu::shader::decode_program_from_memory;
use crate::gpu::shader::sources::{ConstCache, MemoryTextures};
use crate::gpu::texture::{self, BlockCache, DescriptorCache, Texture};
use crate::{Error, Result};
use std::cell::RefCell;
use switch_shader::compiled::Compiled;
use switch_shader::interp::{
    resolve_warp, ConstantSource, Env, GlobalMemory, Halt, Invocation, Lod, SampleAt, ShaderResult,
    SharedMemory, TextureSource, WARP_LANES,
};
use switch_shader::isa::{AtomOp, AtomType, SurfaceData};
use switch_shader::Op;

/// The most threads one dispatch may run, a liveness guard for the browser worker.
pub const MAX_DISPATCH_THREADS: u64 = 1 << 20;

/// A launch as its QMD describes it, for a backend that runs it elsewhere.
#[derive(Debug, Clone)]
pub struct Launch {
    pub qmd: Qmd,
    /// The program's GPU address.
    pub program_addr: u64,
}

/// Read the QMD [`EngineCompute::last_dispatch`] names.
pub fn read_launch(engine: &EngineCompute, ctx: &ExecCtx) -> Result<Launch> {
    let launch = engine
        .last_dispatch
        .ok_or_else(|| Error::Gpu("compute: a dispatch with no QMD address".into()))?;
    let mut words = [0u32; QMD_WORDS];
    for (i, word) in words.iter_mut().enumerate() {
        *word = ctx.read_u32(launch.qmd_addr + i as u64 * 4)?;
    }
    let qmd = Qmd::parse(&words)?;
    Ok(Launch {
        program_addr: engine.program_region() + u64::from(qmd.program_offset),
        qmd,
    })
}

pub fn dispatch(engine: &EngineCompute, ctx: &mut ExecCtx) -> Result<()> {
    let Launch { qmd, program_addr } = read_launch(engine, ctx)?;
    if ctx.trace {
        crate::traceln!(
            "[gpu] compute grid {:?} block {:?} shared={:#x} program={:#x}",
            qmd.cta_raster,
            qmd.cta_threads,
            qmd.shared_memory_size,
            qmd.program_offset
        );
    }

    if qmd.is_empty() {
        return release(&qmd, ctx);
    }
    let threads = qmd.cta_count() * u64::from(qmd.threads_per_cta());
    if threads > MAX_DISPATCH_THREADS {
        return Err(Error::Gpu(format!(
            "compute: a grid of {:?} CTAs of {:?} is {threads} threads, past the \
             {MAX_DISPATCH_THREADS} this runs in software",
            qmd.cta_raster, qmd.cta_threads
        )));
    }

    let memory = DispatchMemory {
        ctx: RefCell::new(ctx),
        banks: qmd.constant_buffers,
        consts: RefCell::new(ConstCache::default()),
        tex_header_pool: engine.tex_header_pool(),
        tex_sampler_pool: engine.tex_sampler_pool(),
        descriptors: RefCell::new(crate::IdMap::default()),
        blocks: RefCell::new(BlockCache::default()),
        surfaces: RefCell::new(crate::IdMap::default()),
    };

    let program = {
        let ctx = memory.ctx.borrow();
        decode_program_from_memory(&ctx, program_addr, &|bank: u8| memory.bank(bank))?
    };
    let program = Compiled::with_constants(&program, &memory);

    let shared: SharedMemory = RefCell::new(vec![0u8; qmd.shared_memory_size as usize]);
    let mut env = Env::with_tex_cb_index(&memory, &memory, engine.tex_cb_index());
    env.memory = Some(&memory);
    env.shared = Some(&shared);
    env.special.shared_size = qmd.shared_memory_size;
    env.special.local_size = qmd.local_memory_size;

    // Only barriers and warp instructions need the cooperative scheduler.
    let cooperative = program
        .ops()
        .iter()
        .any(|op| matches!(op, Op::Bar { .. } | Op::Shfl { .. } | Op::Vote { .. }));
    let mut threads = Threads::new(&qmd, cooperative);

    for z in 0..qmd.cta_raster[2] {
        for y in 0..qmd.cta_raster[1] {
            for x in 0..qmd.cta_raster[0] {
                shared.borrow_mut().fill(0);
                env.special.ctaid = [x, y, z];
                threads
                    .run_cta(&program, &mut env, &qmd)
                    .map_err(|e| match e {
                        Error::Gpu(why) => {
                            Error::Gpu(format!("{why} in the kernel at {program_addr:#x}"))
                        }
                        other => other,
                    })?;
            }
        }
    }

    let mut ctx = memory.ctx.borrow_mut();
    release(&qmd, &mut ctx)
}

/// `error` with the instruction a thread stopped at, so a refused launch names where.
fn at_instruction(error: switch_shader::Error, program: &Compiled, pc: usize) -> Error {
    match Error::from(error) {
        Error::Gpu(why) => Error::Gpu(format!(
            "{why}, at instruction {pc} ({:#x})",
            program.offset(pc)
        )),
        other => other,
    }
}

enum Threads {
    Serial(Box<Invocation>),
    /// One live invocation per thread, since a barrier suspends mid-program.
    Cooperative(Vec<Invocation>),
}

impl Threads {
    fn new(qmd: &Qmd, cooperative: bool) -> Threads {
        let local = qmd.local_memory_size as usize;
        let fresh = || {
            let mut invocation = Invocation::new();
            invocation.set_local_bytes(local);
            invocation
        };
        if cooperative {
            Threads::Cooperative((0..qmd.threads_per_cta()).map(|_| fresh()).collect())
        } else {
            Threads::Serial(Box::new(fresh()))
        }
    }

    fn run_cta(&mut self, program: &Compiled, env: &mut Env, qmd: &Qmd) -> Result<()> {
        match self {
            Threads::Serial(invocation) => {
                for thread in 0..qmd.threads_per_cta() {
                    env.special.tid = tid(thread, qmd);
                    invocation.reset();
                    invocation
                        .execute(program, env)
                        .map_err(|e| at_instruction(e, program, invocation.pc()))?;
                }
                Ok(())
            }
            Threads::Cooperative(invocations) => {
                for invocation in invocations.iter_mut() {
                    invocation.reset();
                }
                let mut waiting = vec![true; invocations.len()];
                // Each pass runs threads until exit, barrier or warp instruction. A pass with
                // nothing waiting releases the barrier.
                loop {
                    let mut arrived = false;
                    let mut exchanging = false;
                    for (thread, invocation) in invocations.iter_mut().enumerate() {
                        if !waiting[thread] {
                            continue;
                        }
                        env.special.lane = thread as u32 % WARP_LANES as u32;
                        env.special.tid = tid(thread as u32, qmd);
                        let halt = invocation
                            .resume(program, env)
                            .map_err(|e| at_instruction(e, program, invocation.pc()))?;
                        match halt {
                            Halt::Exited => waiting[thread] = false,
                            Halt::Barrier => arrived = true,
                            Halt::Warp => exchanging = true,
                        }
                    }
                    // Warps are runs of [`WARP_LANES`] threads in launch order.
                    if exchanging {
                        for warp in invocations.chunks_mut(WARP_LANES) {
                            resolve_warp(warp);
                        }
                    }
                    if !arrived && !exchanging {
                        return Ok(());
                    }
                }
            }
        }
    }
}

/// A thread's position in its CTA, x fastest.
fn tid(thread: u32, qmd: &Qmd) -> [u32; 3] {
    let [width, height, _] = qmd.cta_threads;
    let plane = width * height;
    [thread % width, (thread / width) % height, thread / plane]
}

/// Write the QMD's release semaphores, once the launch's work is done or queued.
pub fn release(qmd: &Qmd, ctx: &mut ExecCtx) -> Result<()> {
    for release in qmd.releases.into_iter().flatten() {
        let Release {
            addr,
            payload,
            one_word,
        } = release;
        if one_word {
            ctx.write_u32(addr, payload)?;
        } else {
            ctx.write_u64(addr, u64::from(payload))?;
            ctx.write_u64(addr + 8, ctx.stats.submissions)?;
        }
    }
    Ok(())
}

/// Everything a dispatch's threads read and write, through one mutable borrow of the context.
struct DispatchMemory<'a, 'b> {
    ctx: RefCell<&'a mut ExecCtx<'b>>,
    /// The QMD's constant buffers; entry `i` is `c[i]`.
    banks: [Option<ConstantBuffer>; CONSTANT_BUFFERS],
    consts: RefCell<ConstCache>,
    tex_header_pool: u64,
    tex_sampler_pool: u64,
    descriptors: RefCell<DescriptorCache>,
    blocks: RefCell<BlockCache>,
    /// Images for surface instructions, keyed by handle (TIC only, no sampler).
    surfaces: RefCell<crate::IdMap<u32, Option<Texture>>>,
}

impl DispatchMemory<'_, '_> {
    fn bank(&self, bank: u8) -> Option<(u64, u32)> {
        self.banks
            .get(bank as usize)
            .copied()
            .flatten()
            .map(|c| (c.addr, c.size))
    }
}

impl ConstantSource for DispatchMemory<'_, '_> {
    fn read_const(&self, bank: u8, offset: u16) -> ShaderResult<u32> {
        let key = ConstCache::key(bank, offset);
        if let Some(value) = self.consts.borrow().get(key) {
            return Ok(value);
        }
        let (addr, size) = self.bank(bank).ok_or_else(|| {
            Error::Gpu(format!(
                "compute: read from constant bank {bank}, which the QMD did not bind"
            ))
        })?;
        if u32::from(offset) + 4 > size {
            return Err(Error::Gpu(format!(
                "compute: constant read c{bank}[{offset:#x}] is past the bound \
                 buffer's size {size:#x}"
            ))
            .into());
        }
        let value = self.ctx.borrow().read_u32(addr + u64::from(offset))?;
        self.consts.borrow_mut().insert(key, value);
        Ok(value)
    }
}

impl GlobalMemory for DispatchMemory<'_, '_> {
    fn read_u32(&self, addr: u64) -> ShaderResult<u32> {
        Ok(self.ctx.borrow().read_u32(addr)?)
    }

    fn read_u8(&self, addr: u64) -> ShaderResult<u8> {
        Ok(self.ctx.borrow().vmm_read_u8(addr)?)
    }

    fn write_u32(&self, addr: u64, value: u32) -> ShaderResult<()> {
        Ok(self.ctx.borrow_mut().write_u32(addr, value)?)
    }

    fn write_u8(&self, addr: u64, value: u8) -> ShaderResult<()> {
        Ok(self.ctx.borrow_mut().vmm_write_u8(addr, value)?)
    }
}

impl DispatchMemory<'_, '_> {
    /// `None` for a null image: loads read zero and stores are dropped.
    fn surface(&self, handle: u32) -> ShaderResult<Option<Texture>> {
        if let Some(image) = self.surfaces.borrow().get(&handle).copied() {
            return Ok(image);
        }
        let at = self.tex_header_pool + u64::from(texture::image_id(handle)) * 32;
        let image = texture::read_bound_image(&self.ctx.borrow(), at)?;
        self.surfaces.borrow_mut().insert(handle, image);
        Ok(image)
    }

    /// The draw path's texture source over this dispatch's borrow.
    fn textures<R>(&self, read: impl FnOnce(&MemoryTextures) -> R) -> R {
        let ctx = self.ctx.borrow();
        read(&MemoryTextures {
            ctx: &ctx,
            tex_header_pool: self.tex_header_pool,
            tex_sampler_pool: self.tex_sampler_pool,
            descriptors: &self.descriptors,
            blocks: &self.blocks,
            surface_stores: None,
        })
    }
}

impl TextureSource for DispatchMemory<'_, '_> {
    fn sample(&self, handle: u32, u: f32, v: f32, layer: u32) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.sample(handle, u, v, layer))
    }

    fn sample_at(&self, handle: u32, at: SampleAt, lod: Lod) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.sample_at(handle, at, lod))
    }

    fn level_at(&self, handle: u32, at: SampleAt, lod: Lod) -> ShaderResult<[f32; 2]> {
        self.textures(|t| t.level_at(handle, at, lod))
    }

    fn sample_3d(&self, handle: u32, u: f32, v: f32, w: f32) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.sample_3d(handle, u, v, w))
    }

    fn sample_cube(&self, handle: u32, s: f32, t: f32, r: f32) -> ShaderResult<[f32; 4]> {
        self.textures(|x| x.sample_cube(handle, s, t, r))
    }

    fn sample_cube_array(
        &self,
        handle: u32,
        s: f32,
        t: f32,
        r: f32,
        cube: u32,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|x| x.sample_cube_array(handle, s, t, r, cube))
    }

    fn texel_step(&self, handle: u32) -> ShaderResult<(f32, f32)> {
        self.textures(|t| t.texel_step(handle))
    }

    fn dimensions(&self, handle: u32) -> ShaderResult<[u32; 4]> {
        self.textures(|t| t.dimensions(handle))
    }

    fn gather(
        &self,
        handle: u32,
        u: f32,
        v: f32,
        layer: u32,
        component: usize,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.gather(handle, u, v, layer, component))
    }

    fn gather_cube(
        &self,
        handle: u32,
        direction: [f32; 3],
        cube: u32,
        component: usize,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.gather_cube(handle, direction, cube, component))
    }

    fn gather_compare_cube(
        &self,
        handle: u32,
        direction: [f32; 3],
        cube: u32,
        reference: f32,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.gather_compare_cube(handle, direction, cube, reference))
    }

    fn fetch(&self, handle: u32, at: [u32; 3]) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.fetch(handle, at))
    }

    fn fetch_level(&self, handle: u32, at: [u32; 3], level: u32) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.fetch_level(handle, at, level))
    }

    fn gather_compare(
        &self,
        handle: u32,
        u: f32,
        v: f32,
        layer: u32,
        reference: f32,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.gather_compare(handle, u, v, layer, reference))
    }

    fn sample_compare(
        &self,
        handle: u32,
        u: f32,
        v: f32,
        layer: u32,
        reference: f32,
    ) -> ShaderResult<[f32; 4]> {
        self.textures(|t| t.sample_compare(handle, u, v, layer, reference))
    }

    fn surface_load(&self, handle: u32, at: [u32; 3], data: SurfaceData) -> ShaderResult<[u32; 4]> {
        let Some(image) = self.surface(handle)? else {
            return Ok([0; 4]);
        };
        Ok(texture::surface_load(&self.ctx.borrow(), &image, at, data)?)
    }

    fn surface_store(
        &self,
        handle: u32,
        at: [u32; 3],
        data: SurfaceData,
        regs: [u32; 4],
    ) -> ShaderResult<()> {
        let Some(image) = self.surface(handle)? else {
            return Ok(());
        };
        Ok(texture::surface_store(
            &mut self.ctx.borrow_mut(),
            &image,
            at,
            data,
            regs,
        )?)
    }

    fn surface_reduce(
        &self,
        handle: u32,
        at: [u32; 3],
        op: AtomOp,
        ty: AtomType,
        value: u32,
    ) -> ShaderResult<()> {
        let Some(image) = self.surface(handle)? else {
            return Ok(());
        };
        let Some((addr, bytes)) = image.surface_texel(at)? else {
            return Ok(());
        };
        let mut ctx = self.ctx.borrow_mut();
        let old = ctx.read_pixel(addr, bytes)? as u32;
        let new = switch_shader::interp::surface_reduced(bytes, old, op, ty, value)?;
        Ok(ctx.write_pixel(addr, bytes, u128::from(new))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::GpuStats;
    use crate::gpu::syncpt::Host1x;
    use crate::gpu::vmm::{AddressSpace, SMALL_PAGE_SIZE};
    use crate::mem::Memory;
    use switch_shader::isa::{self, MemSize, Operand};

    const SR_TIDX: u8 = 0x21;
    const SR_CTAIDX: u8 = 0x25;
    const RZ: u8 = isa::RZ;

    /// The guard-predicate field holding `PT`.
    const PT: u64 = 7 << 16;

    /// A control-flow instruction's condition-code test field holding `T`.
    const FLOW_TEST_T: u64 = 0xF;

    /// Assemble one instruction and check it against the decoder.
    fn encode(word: u64, expected: Op) -> u64 {
        assert_eq!(isa::decode(word).op, expected, "encoded {word:#018x}");
        word
    }

    fn mov32i(dst: u8, imm: u32) -> u64 {
        encode(
            0x0100_0000_0000_0000 | u64::from(imm) << 20 | 0xF << 12 | PT | u64::from(dst),
            Op::Mov32i { dst, imm },
        )
    }

    fn s2r(dst: u8, sr: u8) -> u64 {
        encode(
            0xf0c8u64 << 48 | u64::from(sr) << 20 | PT | u64::from(dst),
            Op::S2r { dst, sr },
        )
    }

    /// `iscadd dst, a, b, shift`: `(a << shift) + b`.
    fn iscadd(dst: u8, a: u8, b: u8, shift: u8) -> u64 {
        encode(
            0x5c18u64 << 48
                | u64::from(shift) << 39
                | u64::from(b) << 20
                | PT
                | u64::from(a) << 8
                | u64::from(dst),
            Op::Iscadd {
                dst,
                a,
                aneg: false,
                b: Operand::Reg(b),
                bneg: false,
                shift,
                cout: false,
            },
        )
    }

    /// `b32` is the base opcode `| 4`.
    fn stg(addr: u8, offset: u32, src: u8) -> u64 {
        encode(
            (0xeed8u64 | 4) << 48
                | (u64::from(offset) & 0xFF_FFFF) << 20
                | PT
                | u64::from(addr) << 8
                | u64::from(src),
            Op::Stg {
                addr,
                offset: offset as i32,
                src,
                size: MemSize::B32,
            },
        )
    }

    fn sts(addr: u8, offset: u32, src: u8) -> u64 {
        encode(
            (0xef58u64 | 4) << 48
                | (u64::from(offset) & 0xFF_FFFF) << 20
                | PT
                | u64::from(addr) << 8
                | u64::from(src),
            Op::Sts {
                addr,
                offset: offset as i32,
                src,
                size: MemSize::B32,
            },
        )
    }

    /// `shfl.bfly p0, dst, src, index, mask`.
    fn shfl_bfly(dst: u8, src: u8, index: u32, mask: u32) -> u64 {
        encode(
            0xef10u64 << 48
                | u64::from(mask) << 34
                | 3 << 30
                | 1 << 29
                | 1 << 28
                | u64::from(index) << 20
                | PT
                | u64::from(src) << 8
                | u64::from(dst),
            Op::Shfl {
                dst,
                pred: 0,
                src,
                index: Operand::Imm(index),
                mask: Operand::Imm(mask),
                mode: isa::ShflMode::Bfly,
            },
        )
    }

    /// `vote.all dst, PT, PT`: the ballot of every lane that reaches it.
    fn vote_all(dst: u8) -> u64 {
        encode(
            0x50d8_e380_0000_0000 | PT | u64::from(dst),
            Op::Vote {
                dst,
                pred: isa::Pred::PT,
                src: isa::Pred::ALWAYS,
                mode: isa::VoteMode::All,
            },
        )
    }

    /// `sust.p.2d.rgba [coords], src, handle_reg`.
    fn sust_p_2d(coords: u8, src: u8, handle_reg: u8) -> u64 {
        encode(
            0xeb20u64 << 48
                | u64::from(handle_reg) << 39
                | 3 << 33
                | 0xf << 20
                | PT
                | u64::from(coords) << 8
                | u64::from(src),
            Op::Sust {
                src,
                coords,
                handle: 0,
                handle_reg: Some(handle_reg),
                dim: isa::SurfaceDim::D2,
                data: isa::SurfaceData::Formatted([true; 4]),
            },
        )
    }

    /// `sured.op.u32 [coords], src, handle_reg` on a 2D image.
    fn sured_2d(op: isa::AtomOp, code: u64, coords: u8, src: u8, handle_reg: u8) -> u64 {
        encode(
            0xeb50u64 << 48
                | u64::from(handle_reg) << 39
                | 3 << 33
                | code << 24
                | PT
                | u64::from(coords) << 8
                | u64::from(src),
            Op::Sured {
                src,
                coords,
                handle: 0,
                handle_reg: Some(handle_reg),
                dim: isa::SurfaceDim::D2,
                op,
                ty: isa::AtomType::U32,
            },
        )
    }

    /// `suld.d.2d.b32 dst, [coords], handle_reg`.
    fn suld_d_2d_b32(dst: u8, coords: u8, handle_reg: u8) -> u64 {
        encode(
            0xeb00u64 << 48
                | 1 << 52
                | u64::from(handle_reg) << 39
                | 3 << 33
                | 4 << 20
                | PT
                | u64::from(coords) << 8
                | u64::from(dst),
            Op::Suld {
                dst,
                coords,
                handle: 0,
                handle_reg: Some(handle_reg),
                dim: isa::SurfaceDim::D2,
                data: isa::SurfaceData::Raw(isa::SurfaceSize::B32),
            },
        )
    }

    fn lds(dst: u8, addr: u8, offset: u32) -> u64 {
        encode(
            (0xef48u64 | 4) << 48
                | (u64::from(offset) & 0xFF_FFFF) << 20
                | PT
                | u64::from(addr) << 8
                | u64::from(dst),
            Op::Lds {
                dst,
                addr,
                offset: offset as i32,
                size: MemSize::B32,
            },
        )
    }

    fn bar_sync() -> u64 {
        encode(
            0xf0a8u64 << 48 | 1 << 39 | PT,
            Op::Bar {
                mode: isa::BarMode::Sync,
            },
        )
    }

    fn atom_add_u32(dst: u8, addr: u8, src: u8) -> u64 {
        encode(
            0xed00u64 << 48 | u64::from(src) << 20 | PT | u64::from(addr) << 8 | u64::from(dst),
            Op::Atom {
                dst,
                addr,
                offset: 0,
                src,
                op: isa::AtomOp::Add,
                ty: isa::AtomType::U32,
                space: isa::AtomSpace::Global,
            },
        )
    }

    /// `exit` with condition-code test `T`; zero would be `F`, never firing.
    fn exit() -> u64 {
        encode(0xe300_0000_0000_0000 | PT | FLOW_TEST_T, Op::Exit)
    }

    /// Lay out instructions as a binary does: one `sched` word then three instructions.
    fn blocks(insns: &[u64]) -> Vec<u64> {
        let mut out = Vec::new();
        for chunk in insns.chunks(3) {
            out.push(0);
            out.extend_from_slice(chunk);
        }
        out
    }

    const QMD_AT: u64 = 0;
    const PROGRAM_AT: u64 = 0x1000;
    const OUTPUT_AT: u64 = 0x2000;

    struct Harness {
        mem: Memory,
        vmm: AddressSpace,
        host1x: Host1x,
        stats: GpuStats,
        base: u64,
    }

    impl Harness {
        fn new() -> Harness {
            let mem = Memory::new();
            mem.map_zero(0x3000_0000, 0x1_0000).unwrap();
            let mut vmm = AddressSpace::new();
            let base = vmm
                .map(0x3000_0000, 0x1_0000, 1, 0, SMALL_PAGE_SIZE, 0, 0)
                .unwrap();
            Harness {
                mem,
                vmm,
                host1x: Host1x::new(),
                stats: GpuStats::default(),
                base,
            }
        }

        fn ctx(&mut self) -> ExecCtx<'_> {
            ExecCtx {
                mem: &self.mem,
                vmm: &self.vmm,
                as_id: 0,
                host1x: &mut self.host1x,
                stats: &mut self.stats,
                trace: false,
            }
        }

        fn write_words(&mut self, at: u64, words: &[u32]) {
            let base = self.base;
            let mut ctx = self.ctx();
            for (i, word) in words.iter().enumerate() {
                ctx.write_u32(base + at + i as u64 * 4, *word).unwrap();
            }
        }

        fn write_program(&mut self, insns: &[u64]) {
            let words: Vec<u32> = blocks(insns)
                .iter()
                .flat_map(|w| [*w as u32, (*w >> 32) as u32])
                .collect();
            self.write_words(PROGRAM_AT, &words);
        }

        fn read_output(&mut self, count: usize) -> Vec<u32> {
            let base = self.base;
            let ctx = self.ctx();
            (0..count)
                .map(|i| ctx.read_u32(base + OUTPUT_AT + i as u64 * 4).unwrap())
                .collect()
        }

        fn engine(&self) -> EngineCompute {
            let mut engine = EngineCompute::new();
            let program = self.base + PROGRAM_AT;
            engine.regs.set(0x582, (program >> 32) as u32);
            engine.regs.set(0x583, program as u32);
            engine.last_dispatch = Some(crate::gpu::engine::compute::Dispatch {
                qmd_addr: self.base + QMD_AT,
            });
            engine
        }
    }

    #[derive(Default)]
    struct Launch {
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        release: Option<(u64, u32)>,
    }

    impl Launch {
        fn words(&self) -> Vec<u32> {
            let mut words = [0u32; QMD_WORDS];
            let mut set = |lo: u32, hi: u32, value: u32| {
                for bit in 0..=(hi - lo) {
                    let at = (lo + bit) as usize;
                    if value >> bit & 1 != 0 {
                        words[at / 32] |= 1 << (at % 32);
                    }
                }
            };
            set(576, 579, 6);
            set(384, 415, self.grid[0]);
            set(416, 431, self.grid[1]);
            set(432, 447, self.grid[2]);
            set(592, 607, self.block[0]);
            set(608, 623, self.block[1]);
            set(624, 639, self.block[2]);
            set(544, 561, self.shared);
            if let Some((addr, payload)) = self.release {
                set(202, 202, 1);
                set(736, 767, addr as u32);
                set(768, 775, (addr >> 32) as u32);
                set(799, 799, 1);
                set(800, 831, payload);
            }
            words.to_vec()
        }
    }

    fn run(harness: &mut Harness, launch: &Launch, insns: &[u64]) -> Result<()> {
        let words = launch.words();
        harness.write_words(QMD_AT, &words);
        harness.write_program(insns);
        let engine = harness.engine();
        let mut ctx = harness.ctx();
        dispatch(&engine, &mut ctx)
    }

    #[test]
    fn the_shared_harness_program_stores_through_its_descriptor() {
        use crate::gpu::testing::{indexed_store_program, ComputeHarness};
        let mut h = ComputeHarness::new(&indexed_store_program(), [2, 1, 1], [4, 1, 1], 8);
        let engine = h.engine();
        dispatch(&engine, &mut h.ctx()).unwrap();
        assert_eq!(h.output(8), (0..8).map(|i| i * 4 + 7).collect::<Vec<u32>>());
    }

    #[test]
    fn every_thread_of_every_cta_writes_its_own_slot() {
        // Each thread writes its own slot, from `s2r` thread and CTA ids.
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            s2r(1, SR_CTAIDX),
            iscadd(0, 1, 0, 2),
            mov32i(4, out as u32),
            iscadd(2, 0, 4, 2),
            mov32i(3, (out >> 32) as u32),
            stg(2, 0, 0),
            exit(),
        ];
        let launch = Launch {
            grid: [2, 1, 1],
            block: [4, 1, 1],
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        assert_eq!(h.read_output(8), vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn a_thread_sees_what_another_thread_of_its_cta_wrote_before_the_barrier() {
        // Without the barrier, thread 0 would read thread 3's slot before it was written.
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            iscadd(5, 0, RZ, 2),
            sts(5, 0, 0),
            bar_sync(),
            lds(6, RZ, 12),
            mov32i(4, out as u32),
            iscadd(2, 0, 4, 2),
            mov32i(3, (out >> 32) as u32),
            stg(2, 0, 6),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [4, 1, 1],
            shared: 64,
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        assert_eq!(h.read_output(4), vec![3, 3, 3, 3]);
    }

    #[test]
    fn a_thread_reads_another_lane_of_its_warp_through_a_shuffle() {
        // Each thread reads its neighbour lane's id through a shuffle.
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            shfl_bfly(1, 0, 1, 0x1f),
            mov32i(4, out as u32),
            iscadd(2, 0, 4, 2),
            mov32i(3, (out >> 32) as u32),
            stg(2, 0, 1),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [4, 1, 1],
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        assert_eq!(h.read_output(4), vec![1, 0, 3, 2]);
    }

    /// `vote.all r2, PT, PT`. 36 threads are one full warp and one of four.
    #[test]
    fn a_vote_ballots_the_lanes_of_its_own_warp() {
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            vote_all(1),
            mov32i(4, out as u32),
            iscadd(2, 0, 4, 2),
            mov32i(3, (out >> 32) as u32),
            stg(2, 0, 1),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [36, 1, 1],
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        let mut expected = vec![u32::MAX; 32];
        expected.extend([0xf; 4]);
        assert_eq!(h.read_output(36), expected);
    }

    /// Ten threads reduce into three texels of a 4x2 `R32_UINT` image: each adds one to the
    /// first, raises the second to its id, and decrements the third, wrapping at five.
    #[test]
    fn a_dispatch_reduces_into_an_image() {
        use isa::AtomOp;
        const TIC_POOL_AT: u64 = 0x3000;
        const IMAGE_AT: u64 = 0x4000;
        const PITCH: u32 = 64;
        let mut h = Harness::new();
        let image = h.base + IMAGE_AT;
        let tic = [
            // R32 (0x0f) of UINT (4) data.
            0x0f | 4 << 7,
            image as u32,
            (image >> 32) as u32 | 2 << 21,
            PITCH / 32,
            3 | 1 << 23,
            1,
            0,
            0,
        ];
        h.write_words(TIC_POOL_AT, &tic);
        let program = [
            s2r(0, SR_TIDX),
            mov32i(39, 0),
            mov32i(20, 0),
            mov32i(21, 0),
            mov32i(5, 1),
            sured_2d(AtomOp::Add, 0, 20, 5, 39),
            mov32i(22, 1),
            mov32i(23, 0),
            sured_2d(AtomOp::Max, 2, 22, 0, 39),
            mov32i(24, 2),
            mov32i(25, 0),
            mov32i(6, 5),
            sured_2d(AtomOp::Dec, 4, 24, 6, 39),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [10, 1, 1],
            ..Launch::default()
        };
        h.write_words(QMD_AT, &launch.words());
        h.write_program(&program);
        let mut engine = h.engine();
        let pool = h.base + TIC_POOL_AT;
        engine.regs.set(0x55D, (pool >> 32) as u32);
        engine.regs.set(0x55E, pool as u32);
        dispatch(&engine, &mut h.ctx()).unwrap();

        let base = h.base;
        let ctx = h.ctx();
        let row: Vec<u32> = (0..4)
            .map(|x| ctx.read_u32(base + IMAGE_AT + x * 4).unwrap())
            .collect();
        // Ten decrements from zero: 5, 4, 3, 2, 1, 0, 5, 4, 3, 2.
        assert_eq!(row, vec![10, 9, 2, 0]);
    }

    /// Five threads store `100 + tid` to texel `tid` of a 4x2 `R32F` image, then read
    /// `tid + 1` past a barrier. Out-of-bounds stores drop and loads read zero.
    #[test]
    fn a_dispatch_stores_to_an_image_and_reads_it_back() {
        const TIC_POOL_AT: u64 = 0x3000;
        const IMAGE_AT: u64 = 0x4000;
        const PITCH: u32 = 64;
        let mut h = Harness::new();
        let image = h.base + IMAGE_AT;
        let tic = [
            // R32 (0x0f) of FLOAT (7) data.
            0x0f | 7 << 7,
            image as u32,
            (image >> 32) as u32 | 2 << 21,
            PITCH / 32,
            3 | 1 << 23,
            1,
            0,
            0,
        ];
        h.write_words(TIC_POOL_AT, &tic);

        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            mov32i(1, 0),
            mov32i(39, 0),
            mov32i(5, 100),
            iscadd(24, 0, 5, 0),
            sust_p_2d(0, 24, 39),
            bar_sync(),
            mov32i(5, 1),
            iscadd(2, 0, 5, 0),
            mov32i(3, 0),
            suld_d_2d_b32(8, 2, 39),
            mov32i(10, out as u32),
            iscadd(10, 0, 10, 2),
            mov32i(11, (out >> 32) as u32),
            stg(10, 0, 8),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [5, 1, 1],
            ..Launch::default()
        };
        h.write_words(QMD_AT, &launch.words());
        h.write_program(&program);
        let mut engine = h.engine();
        let pool = h.base + TIC_POOL_AT;
        engine.regs.set(0x55D, (pool >> 32) as u32);
        engine.regs.set(0x55E, pool as u32);
        dispatch(&engine, &mut h.ctx()).unwrap();

        assert_eq!(h.read_output(5), vec![101, 102, 103, 0, 0]);
        let base = h.base;
        let ctx = h.ctx();
        let row: Vec<u32> = (0..5)
            .map(|x| ctx.read_u32(base + IMAGE_AT + x * 4).unwrap())
            .collect();
        assert_eq!(
            row,
            vec![100, 101, 102, 103, 0],
            "the fifth store is dropped"
        );
    }

    /// A surface whose TIC entry has no address is a null image: the store is dropped
    /// and the load reads zero, rather than the dispatch being refused.
    #[test]
    fn a_null_surface_drops_stores_and_loads_zero() {
        const TIC_POOL_AT: u64 = 0x3000;
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            mov32i(0, 0),
            mov32i(1, 0),
            mov32i(39, 0),
            mov32i(24, 0x1234),
            sust_p_2d(0, 24, 39),
            mov32i(8, 0x5678),
            suld_d_2d_b32(8, 0, 39),
            mov32i(10, out as u32),
            mov32i(11, (out >> 32) as u32),
            stg(10, 0, 8),
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [1, 1, 1],
            ..Launch::default()
        };
        h.write_words(QMD_AT, &launch.words());
        h.write_program(&program);
        let mut engine = h.engine();
        let pool = h.base + TIC_POOL_AT;
        engine.regs.set(0x55D, (pool >> 32) as u32);
        engine.regs.set(0x55E, pool as u32);
        h.write_words(OUTPUT_AT, &[0xffff_ffff]);
        dispatch(&engine, &mut h.ctx()).unwrap();

        assert_eq!(h.read_output(1), vec![0]);
    }

    #[test]
    fn shared_memory_does_not_carry_from_one_cta_to_the_next() {
        // Shared memory is per CTA, not per grid.
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            s2r(0, SR_TIDX),
            iscadd(5, 0, RZ, 2),
            // Publish tid + 1 so an unwritten slot (zero) is distinguishable.
            iscadd(7, 0, RZ, 0),
            mov32i(6, 1),
            iscadd(7, 7, 6, 0),
            sts(5, 0, 7),
            bar_sync(),
            lds(6, RZ, 4),
            s2r(1, SR_CTAIDX),
            iscadd(1, 1, 0, 1),
            mov32i(4, out as u32),
            iscadd(2, 1, 4, 2),
            mov32i(3, (out >> 32) as u32),
            stg(2, 0, 6),
            exit(),
        ];
        let launch = Launch {
            grid: [2, 1, 1],
            block: [2, 1, 1],
            shared: 32,
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        // Every thread reads slot 1, which its own CTA's thread 1 wrote as 2.
        assert_eq!(h.read_output(4), vec![2, 2, 2, 2]);
    }

    #[test]
    fn an_atomic_accumulates_every_thread_of_the_grid() {
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        let program = [
            mov32i(2, out as u32),
            mov32i(3, (out >> 32) as u32),
            mov32i(1, 1),
            atom_add_u32(0, 2, 1),
            exit(),
        ];
        let launch = Launch {
            grid: [3, 2, 1],
            block: [4, 1, 1],
            ..Launch::default()
        };
        run(&mut h, &launch, &program).unwrap();
        assert_eq!(h.read_output(1), vec![24]);
    }

    #[test]
    fn the_release_semaphore_is_written_once_the_grid_has_run() {
        let mut h = Harness::new();
        let at = h.base + OUTPUT_AT + 0x100;
        let launch = Launch {
            grid: [1, 1, 1],
            block: [1, 1, 1],
            release: Some((at, 0xABCD)),
            ..Launch::default()
        };
        run(&mut h, &launch, &[exit()]).unwrap();
        assert_eq!(h.ctx().read_u32(at).unwrap(), 0xABCD);
    }

    #[test]
    fn a_launch_of_nothing_still_releases_its_semaphore() {
        // A zero-width grid still releases its semaphore.
        let mut h = Harness::new();
        let at = h.base + OUTPUT_AT + 0x100;
        let launch = Launch {
            grid: [0, 1, 1],
            block: [1, 1, 1],
            release: Some((at, 0x99)),
            ..Launch::default()
        };
        run(&mut h, &launch, &[exit()]).unwrap();
        assert_eq!(h.ctx().read_u32(at).unwrap(), 0x99);
    }

    #[test]
    fn a_grid_past_what_this_runs_in_software_is_refused_rather_than_started() {
        let mut h = Harness::new();
        let launch = Launch {
            grid: [0x10_0000, 4, 1],
            block: [64, 1, 1],
            ..Launch::default()
        };
        let err = run(&mut h, &launch, &[exit()]).unwrap_err();
        assert!(format!("{err:?}").contains("past the"), "got {err:?}");
    }

    #[test]
    fn a_kernel_the_interpreter_cannot_follow_fails_the_dispatch() {
        let mut h = Harness::new();
        let out = h.base + OUTPUT_AT;
        // An unknown instruction with a `PT` guard.
        let unknown = 0xffff_ffff_ff00_0000 | PT;
        assert!(matches!(isa::decode(unknown).op, Op::Unimplemented { .. }));
        let program = [
            mov32i(2, out as u32),
            mov32i(3, (out >> 32) as u32),
            mov32i(0, 0x1234),
            stg(2, 0, 0),
            unknown,
            exit(),
        ];
        let launch = Launch {
            grid: [1, 1, 1],
            block: [1, 1, 1],
            ..Launch::default()
        };
        let err = run(&mut h, &launch, &program).unwrap_err();
        assert!(format!("{err:?}").contains("unimplemented"), "got {err:?}");
    }

    #[test]
    fn a_thread_index_walks_x_fastest() {
        let qmd = Qmd::parse(&{
            let mut words = [0u32; QMD_WORDS];
            let launch = Launch {
                block: [2, 3, 2],
                ..Launch::default()
            };
            words.copy_from_slice(&launch.words());
            words
        })
        .unwrap();
        assert_eq!(tid(0, &qmd), [0, 0, 0]);
        assert_eq!(tid(1, &qmd), [1, 0, 0]);
        assert_eq!(tid(2, &qmd), [0, 1, 0]);
        assert_eq!(tid(5, &qmd), [1, 2, 0]);
        assert_eq!(tid(6, &qmd), [0, 0, 1]);
        assert_eq!(tid(11, &qmd), [1, 2, 1]);
    }
}
