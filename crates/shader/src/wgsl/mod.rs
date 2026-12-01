//! Translates a lowered program to WGSL. Control flow is a `switch` over a
//! program counter inside a `loop`, with an explicit reconvergence stack, so
//! nothing is restructured. Registers are untyped `u32`s. [`translate`] emits the
//! body against [`HOST_INTERFACE`]; [`module`] wraps it into a complete module.
//! `--dump-wgsl <dir>` dumps every module a run uses, for checking with `naga`.

use super::compiled::{Compiled, NO_TARGET};
use super::isa::{Op, Pred, TexDim};
use super::{interp, isa};
use crate::texture::TextureSlot;
use std::collections::BTreeSet;
use std::fmt;

mod alu;
mod blocks;
mod convert;
mod emitter;
mod float;
mod helpers;
mod integer;
mod layout;
mod module;
#[cfg(test)]
mod tests;
mod texture;

use emitter::Emitter;
pub use layout::{
    ComputeShape, Coverage, Crop, Fold, Global, ImageBinding, Layout, Stage, StorageFormat,
    StorageNumeric, TextureBinding, WidePoints, WordImage, WordPack, CONSTANTS_BINDING,
    CONSTANT_BANKS, GLOBAL_BINDING, IDENTITY_SWIZZLE, IMAGE_BINDING,
};
pub use module::module;

/// The source of the on-demand helper `name`, for checking it on a device.
pub fn helper_source(name: &str) -> Option<&'static str> {
    helpers::HELPERS
        .iter()
        .find(|(helper, _)| *helper == name)
        .map(|(_, source)| *source)
}

/// Why a program could not be translated; the caller falls back to the rasterizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unsupported {
    /// An opcode with no WGSL form here.
    Op { at: usize, op: Op },
    /// A branch target that was never decoded.
    UndecodedTarget { at: usize },
    /// A `brx` whose jump table could not be read.
    IndirectBranch { at: usize },
    /// A texture dimensionality [`module`] cannot bind.
    TextureDimension { dim: TexDim },
    /// An instruction that needs the 2x2 quad outside a fragment shader.
    Quad { at: usize },
    /// A shadow sample: a guest shadow map cannot become a `texture_depth_*`.
    DepthCompare { at: usize },
    /// A bindless `tex.b` whose handle is not loaded straight from a constant bank.
    UntracedHandle { at: usize },
    /// Two bindless handles of one program that the sampling hooks would key alike.
    SharedHandleKey { at: usize },
    /// A vertex shader's atomic, which WebGPU keeps out of the vertex stage.
    VertexWrite,
    /// A compute program reading a packed special register, whose field layout is unconfirmed.
    PackedSpecialRegister { sr: u8 },
    /// An image stored to whose format the backend did not fill in.
    ImageFormat,
}

impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unsupported::Op { at, op } => {
                write!(f, "instruction {at}: no WGSL form for {op:?}")
            }
            Unsupported::VertexWrite => {
                write!(f, "a vertex shader writing global memory")
            }
            Unsupported::PackedSpecialRegister { sr } => {
                write!(f, "s2r of the packed special register {sr:#x}")
            }
            Unsupported::Quad { at } => {
                write!(
                    f,
                    "instruction {at}: a quad operation outside a fragment shader"
                )
            }
            Unsupported::DepthCompare { at } => {
                write!(
                    f,
                    "instruction {at}: a shadow sample needs a depth texture and a comparison sampler"
                )
            }
            Unsupported::UndecodedTarget { at } => {
                write!(
                    f,
                    "instruction {at}: branches to a target that was never decoded"
                )
            }
            Unsupported::IndirectBranch { at } => {
                write!(f, "instruction {at}: brx with no known targets")
            }
            Unsupported::TextureDimension { dim } => {
                write!(f, "no binding for a {dim:?} texture")
            }
            Unsupported::UntracedHandle { at } => {
                write!(
                    f,
                    "instruction {at}: a bindless handle not loaded from a constant bank"
                )
            }
            Unsupported::SharedHandleKey { at } => {
                write!(
                    f,
                    "instruction {at}: two bindless handles ORed from the same first word"
                )
            }
            Unsupported::ImageFormat => write!(f, "an image stored to with no storage format"),
        }
    }
}

/// The functions the emitted text calls, as compilable stubs; [`module`]
/// supplies the real ones. `texSample` takes a [`TextureSlot::key`]; `dim` is [`tex_dim_code`].
pub const HOST_INTERFACE: &str = "\
fn attrIn(offset: u32) -> f32 { return 0.0; }
fn attrOut(offset: u32, value: f32) { }
fn cbRead(bank: u32, offset: u32) -> u32 { return 0u; }
fn sreg(sr: u32) -> u32 { return 0u; }
fn gRead(slot: u32, offset: u32) -> u32 { return 0u; }
fn gWrite(slot: u32, offset: u32, value: u32, mask: u32) { }
fn gAtom(op: u32, slot: u32, offset: u32, value: u32, stored: u32) -> u32 { return 0u; }
fn imgStore(key: u32, x: u32, y: u32, layer: u32, value: vec4<u32>) { }
fn imgReduce(op: u32, key: u32, x: u32, y: u32, layer: u32, value: u32) { }
fn texSample(imm: u32, dim: u32, u: f32, v: f32, layer: u32, w: f32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texSampleLod(imm: u32, dim: u32, u: f32, v: f32, layer: u32, w: f32, lod: f32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texImplicitLod(imm: u32, u: f32, v: f32, w: f32, bias: f32) -> f32 { return 0.0; }
fn texLod(imm: u32, u: f32, v: f32, w: f32, dx: vec3<f32>, dy: vec3<f32>) -> f32 { return 0.0; }
fn texLevel(imm: u32, lod: f32) -> vec2<u32> { return vec2<u32>(0u); }
fn texSampleCompare(imm: u32, dim: u32, u: f32, v: f32, layer: u32, dref: f32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
fn texDims(imm: u32, lod: u32) -> vec4<u32> {
  return vec4<u32>(1u, 1u, 1u, 1u);
}
fn texSampleOffset(imm: u32, offset: u32, u: f32, v: f32, layer: u32, w: f32, lod: f32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texGather(imm: u32, component: u32, u: f32, v: f32, w: f32, layer: u32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texStep(imm: u32) -> vec2<f32> {
  return vec2<f32>(1.0, 1.0);
}
fn texFetchLevel(imm: u32, level: u32, x: u32, y: u32, z: u32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texFetch(imm: u32, x: u32, y: u32, z: u32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
fn texGatherCompare(imm: u32, u: f32, v: f32, w: f32, layer: u32, dref: f32) -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
";

/// Emitted reconvergence stack depth, Maxwell's own.
const RECONVERGENCE_DEPTH: usize = 16;

/// The `dim` code [`HOST_INTERFACE`]'s `texSample` receives.
pub fn tex_dim_code(dim: TexDim) -> u32 {
    match dim {
        TexDim::T1d => 0,
        TexDim::T2d => 1,
        TexDim::T2dArray => 2,
        TexDim::T3d => 3,
        TexDim::TCube => 4,
        TexDim::TCubeArray => 5,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translation {
    /// WGSL source text; needs [`HOST_INTERFACE`] in front to compile.
    pub source: String,
    /// Declared registers, ascending; `var<private>` because a fragment's colour is `r0`..`r3`.
    pub registers: Vec<u8>,
    /// Generic `a[]` slots read, ascending.
    pub loads: Vec<usize>,
    /// Generic `a[]` slots written, ascending.
    pub stores: Vec<usize>,
    /// The [`Translation::loads`] read with `ipa.centroid`, ascending.
    pub centroid_loads: Vec<usize>,
    /// Constant banks read, ascending.
    pub const_banks: Vec<u8>,
    /// Bytes of each of [`Translation::const_banks`] the program can read.
    pub const_extents: Vec<u32>,
    /// Textures sampled, in first-mention order, with dimension and shadow flag.
    pub textures: Vec<(TextureSlot, TexDim, bool)>,
    /// 2D images stored to, in first-mention order.
    pub images: Vec<TextureSlot>,
    /// The [`Translation::images`] a `sured` reduces into.
    pub reduced_images: Vec<TextureSlot>,
    /// The [`Translation::textures`] only `txq` reads, whose texels nothing reads.
    pub sized_only: Vec<TextureSlot>,
    /// Bound textures a `tlds` fetches from a level a register names.
    pub fetched_levels: Vec<TextureSlot>,
    /// Distinct `tex.aoffi` offsets `(x, y, z)`, named by index since WGSL needs constants.
    pub texture_offsets: Vec<(i32, i32, i32)>,
    /// The first instruction asking which quad lane it is.
    pub quad: Option<usize>,
    /// The first instruction reading another lane.
    pub quad_swap: Option<usize>,
    /// Whether that uses the device's quad operations rather than [`QUAD_SWAP`].
    pub subgroups: bool,
    /// The first warp instruction run on a 32-lane subgroup; see [`Caps::warp`].
    pub warp: Option<usize>,
    pub subgroup_enable: bool,
    /// Each 64-bit `ldg` or atomic descriptor, in binding order.
    pub globals: Vec<Global>,
    /// Special registers `s2r` reads, ascending.
    pub special: Vec<u8>,
    /// [`TextureSlot::key`]s of textures read by anything but a plain sample, ascending.
    pub read_otherwise: Vec<u32>,
    /// Whether a sample takes its level from the quad's derivatives.
    pub implicit_lod: bool,
    /// The program header, whose output map says which registers a fragment's colours are in.
    pub header: Option<crate::ProgramHeader>,
}

/// Translate into a WGSL function `run`, returning whether it hit `kil`.
pub fn translate(program: &Compiled) -> Result<Translation, Unsupported> {
    translate_for(program, Caps::NONE)
}

/// Device features WGSL does not guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Caps {
    /// WGSL quad operations; without them [`QUAD_SWAP`] stands in.
    pub subgroups: bool,
    /// Whether to write `enable subgroups;`: browsers require it, naga rejects it.
    pub subgroup_enable: bool,
    /// For a compute program on a device whose subgroups are always 32 lanes: warp
    /// instructions run on the subgroup, one warp each.
    pub warp: bool,
}

impl Caps {
    pub const NONE: Caps = Caps {
        subgroups: false,
        subgroup_enable: false,
        warp: false,
    };
}

pub fn translate_for(program: &Compiled, caps: Caps) -> Result<Translation, Unsupported> {
    let leaders = leaders(program)?;
    let mut emitter = Emitter::new(program);
    emitter.warp_caps = caps.warp;
    emitter.emit_blocks(&leaders)?;
    // Textures whose size is queried without being sampled.
    let mut sized_only = Vec::new();
    for &slot in &emitter.queried {
        if !emitter.textures.iter().any(|&(seen, _, _)| seen == slot) {
            emitter.textures.push((slot, TexDim::T2d, false));
            sized_only.push(slot);
        }
    }
    Ok(Translation {
        source: emitter.finish(&leaders),
        registers: emitter.regs.iter().copied().collect(),
        loads: emitter.loads.iter().copied().collect(),
        stores: emitter.stores.iter().copied().collect(),
        centroid_loads: emitter.centroid_loads.iter().copied().collect(),
        const_banks: emitter.banks.keys().copied().collect(),
        const_extents: emitter.banks.values().copied().collect(),
        textures: emitter.textures.clone(),
        images: emitter.images.clone(),
        reduced_images: emitter.reduced_images.clone(),
        sized_only,
        fetched_levels: emitter.fetched_levels.clone(),
        texture_offsets: emitter.texture_offsets.clone(),
        quad: emitter.quad,
        quad_swap: emitter.quad_swap,
        subgroups: caps.subgroups,
        subgroup_enable: caps.subgroup_enable,
        warp: emitter.warp,
        globals: emitter.globals.clone(),
        special: emitter.special.iter().copied().collect(),
        read_otherwise: emitter.read_otherwise.iter().copied().collect(),
        implicit_lod: emitter.implicit_lod,
        header: program.header(),
    })
}

/// Whether an instruction ends its block. `ssy`/`pbk`/`pcnt` push and fall through.
fn is_terminator(op: Op) -> bool {
    matches!(
        op,
        Op::Bra { .. } | Op::Brx { .. } | Op::Exit | Op::Kil | Op::Sync | Op::Brk | Op::Cont
    )
}

/// Each instruction's possible predecessors: where the reconvergence stack can be followed,
/// a `sync`, `brk` or `cont` goes only to the target on top of it, else to every target an
/// `ssy`, `pbk` or `pcnt` could have pushed. An extra path refuses a trace, never confirms a
/// wrong one.
fn predecessors(program: &Compiled) -> Vec<Vec<usize>> {
    followed_predecessors(program).unwrap_or_else(|| pushed_predecessors(program))
}

/// The most reconvergence stacks one instruction may be reached with before the walk gives up.
const MAX_STACKS: usize = 16;
/// The deepest reconvergence stack the walk follows.
const MAX_STACK_DEPTH: usize = 16;

/// [`predecessors`] from the reconvergence stacks each instruction can be reached with, kept
/// as the interpreter keeps them: one stack of targets, pushed by `ssy`, `pbk` and `pcnt` and
/// popped by `sync`, `brk` and `cont` alike. `None` where the stacks cannot be followed: an
/// indirect branch with no decoded table, a pop of an empty stack, or more stacks than
/// [`MAX_STACKS`].
fn followed_predecessors(program: &Compiled) -> Option<Vec<Vec<usize>>> {
    let len = program.len();
    let mut stacks: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); len];
    let mut before: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); len];
    let mut pending = vec![(0usize, Vec::new())];
    while let Some((at, stack)) = pending.pop() {
        if at >= len || !stacks[at].insert(stack.clone()) {
            continue;
        }
        if stacks[at].len() > MAX_STACKS {
            return None;
        }
        let mut go = |to: usize, stack: Vec<usize>| {
            if to < len {
                before[to].insert(at);
                pending.push((to, stack));
            }
        };
        let target = match program.target(at) {
            NO_TARGET => None,
            target => Some(target as usize),
        };
        let falls_through = match program.op(at) {
            Op::Exit => false,
            Op::Bra { .. } => {
                go(target?, stack.clone());
                false
            }
            Op::Ssy { .. } | Op::Pbk { .. } | Op::Pcnt { .. } => {
                if stack.len() >= MAX_STACK_DEPTH {
                    return None;
                }
                let mut deeper = stack.clone();
                deeper.push(target?);
                go(at + 1, deeper);
                continue;
            }
            Op::Sync | Op::Brk | Op::Cont => {
                let (&to, rest) = stack.split_last()?;
                go(to, rest.to_vec());
                false
            }
            Op::Brx { .. } => {
                for &to in program.indirect_targets(at)? {
                    go(to as usize, stack.clone());
                }
                false
            }
            _ => true,
        };
        if falls_through || program.pred(at) != Pred::ALWAYS {
            go(at + 1, stack);
        }
    }
    Some(
        before
            .into_iter()
            .map(|from| from.into_iter().collect())
            .collect(),
    )
}

/// [`predecessors`] without following the stack: a `sync` or `brk` may take any later target
/// its `ssy` or `pbk` could have pushed.
fn pushed_predecessors(program: &Compiled) -> Vec<Vec<usize>> {
    let len = program.len();
    let targets_of = |wanted: fn(Op) -> bool| -> Vec<usize> {
        (0..len)
            .filter(|&at| wanted(program.op(at)) && program.target(at) != NO_TARGET)
            .map(|at| program.target(at) as usize)
            .collect()
    };
    let ssy = targets_of(|op| matches!(op, Op::Ssy { .. }));
    let pbk = targets_of(|op| matches!(op, Op::Pbk { .. }));
    let pcnt = targets_of(|op| matches!(op, Op::Pcnt { .. }));
    let mut before = vec![Vec::new(); len];
    for at in 0..len {
        let mut edge = |to: usize| {
            if to < len {
                before[to].push(at);
            }
        };
        let falls_through = match program.op(at) {
            Op::Exit => false,
            Op::Bra { .. } => {
                edge(program.target(at) as usize);
                false
            }
            Op::Brx { .. } => {
                program
                    .indirect_targets(at)
                    .into_iter()
                    .flatten()
                    .for_each(|&t| edge(t as usize));
                false
            }
            Op::Sync => {
                ssy.iter().filter(|&&t| t > at).for_each(|&t| edge(t));
                false
            }
            Op::Brk => {
                pbk.iter().filter(|&&t| t > at).for_each(|&t| edge(t));
                false
            }
            Op::Cont => {
                pcnt.iter().for_each(|&t| edge(t));
                false
            }
            _ => true,
        };
        if falls_through || program.pred(at) != Pred::ALWAYS {
            edge(at + 1);
        }
    }
    before
}

/// Block starts: the entry, branch targets, and instructions after terminators.
fn leaders(program: &Compiled) -> Result<Vec<usize>, Unsupported> {
    let mut leaders: BTreeSet<usize> = BTreeSet::new();
    leaders.insert(0);
    for at in 0..program.len() {
        let op = program.op(at);
        match op {
            Op::Bra { .. } | Op::Ssy { .. } | Op::Pbk { .. } | Op::Pcnt { .. } => {
                let target = program.target(at);
                if target == NO_TARGET {
                    return Err(Unsupported::UndecodedTarget { at });
                }
                leaders.insert(target as usize);
            }
            Op::Brx { .. } => match program.indirect_targets(at) {
                Some(targets) => leaders.extend(targets.iter().map(|&t| t as usize)),
                None => return Err(Unsupported::IndirectBranch { at }),
            },
            _ => {}
        }
        if is_terminator(op) && at + 1 < program.len() {
            leaders.insert(at + 1);
        }
    }
    Ok(leaders.into_iter().collect())
}
