//! Executing memory, atomic, texture and surface ops.

use super::*;

impl Invocation {
    /// `ld`/`st a[r + imm]`: the index register is a byte offset.
    pub(super) fn attr_index(&self, idx: u8) -> u16 {
        self.reg(idx) as u16
    }

    pub(super) fn reg64(&self, r: u8) -> u64 {
        u64::from(self.reg(r)) | (u64::from(self.reg(r.wrapping_add(1))) << 32)
    }

    fn reg_wide(&self, r: u8, width: usize) -> u64 {
        if width == 8 {
            self.reg64(r)
        } else {
            u64::from(self.reg(r))
        }
    }

    fn set_reg_wide(&mut self, r: u8, width: usize, value: u64) {
        self.set_reg(r, value as u32);
        if width == 8 {
            self.set_reg(r.wrapping_add(1), (value >> 32) as u32);
        }
    }

    pub(super) fn store_value(&self, src: u8, size: MemSize) -> ([u8; 16], usize) {
        let mut out = [0u8; 16];
        for i in 0..size.regs() as usize {
            let word = self.reg(src.wrapping_add(i as u8)).to_le_bytes();
            out[i * 4..i * 4 + 4].copy_from_slice(&word);
        }
        (out, size.bytes() as usize)
    }

    /// `atom`/`atoms`/`red`: read-modify-write, old value to `dst`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_atom(
        &mut self,
        dst: u8,
        addr: u8,
        offset: i32,
        src: u8,
        op: AtomOp,
        ty: AtomType,
        space: AtomSpace,
        env: &Env,
    ) -> ShaderResult<()> {
        let width = match ty {
            AtomType::U128 => {
                return Err(fault("shader: a 128-bit atomic is not implemented".into()))
            }
            AtomType::U64 | AtomType::S64 => 8usize,
            _ => 4usize,
        };
        // `cas` compares against `src` and stores the register after it.
        let operand = self.reg_wide(src, width);
        let stored = self.reg_wide(src.wrapping_add((width / 4) as u8), width);

        let old = match space {
            AtomSpace::Shared => {
                let shared = env.shared.ok_or_else(|| {
                    Error::Fault("shader: a shared atomic with no shared memory bound".into())
                })?;
                let base = (self.reg(addr) as i64).wrapping_add(offset as i64) as usize;
                let block = shared.borrow();
                let words = read_scratch(&block, base, wide_size(width));
                drop(block);
                let old = pack(&words, width);
                let new = atom_apply(op, ty, old, operand, stored)?;
                let mut block = shared.borrow_mut();
                let cap = block.len();
                write_scratch(&mut block, cap, base, &unpack(new, width)[..width]);
                old
            }
            AtomSpace::Global => {
                let mem = env.memory.ok_or_else(|| {
                    Error::Fault("shader: a global atomic with no global memory bound".into())
                })?;
                let base = (self.reg64(addr) as i64).wrapping_add(offset as i64) as u64;
                let mut old = u64::from(mem.read_u32(base)?);
                if width == 8 {
                    old |= u64::from(mem.read_u32(base + 4)?) << 32;
                }
                let new = atom_apply(op, ty, old, operand, stored)?;
                mem.write_u32(base, new as u32)?;
                if width == 8 {
                    mem.write_u32(base + 4, (new >> 32) as u32)?;
                }
                old
            }
        };
        self.set_reg_wide(dst, width, old);
        Ok(())
    }

    /// `texs` results are deferred: compiled code reads the destinations' old values
    /// between the fetch and its first consumer. Each is landed just before its first
    /// reader, or at the next branch or `exit`.
    pub(super) fn run_texs(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Texs {
            coords,
            dref,
            lod,
            handle,
            dim,
            ..
        } = op
        else {
            unreachable!("run_texs called with {op:?}");
        };
        // The bindless handle lives in the driver's constant bank; see `texture::handle_offset`.
        let handle = env
            .consts
            .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?;
        let u = self.reg_f32(coords[0]);
        let v = self.reg_f32(coords[1]);
        // An array layer is an integer in the low half of its register.
        let layer = match dim {
            TexDim::T2dArray => self.reg(coords[2]) & 0xffff,
            _ => 0,
        };
        let w = self.reg_f32(coords[2]);
        let lod = self.lod(lod, dim);
        let at = match (dref, dim) {
            (Some(reg), _) => SampleAt::Compare {
                u,
                v,
                layer,
                reference: self.reg_f32(reg),
            },
            // A 3D image's third coordinate is normalized.
            (None, TexDim::T3d) => SampleAt::Volume { u, v, w },
            // A cubemap's three are a direction.
            (None, TexDim::TCube) => SampleAt::Cube { s: u, t: v, r: w },
            (None, _) => SampleAt::Plane { u, v, layer },
        };
        let color = env.textures.sample_at(handle, at, lod)?;
        self.land_texture(program, pc, color, pending);
        Ok(())
    }

    /// `tlds`: the texel at integer coordinates, landing as a `texs` does.
    pub(super) fn run_tlds(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Tlds {
            coords,
            layer,
            lod,
            offset,
            handle,
            dim,
            ..
        } = op
        else {
            unreachable!("run_tlds called with {op:?}");
        };
        let level = lod.map_or(0, |reg| self.reg(reg));
        let handle = env
            .consts
            .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?;
        let mut at = [self.reg(coords[0]), self.reg(coords[1]), 0];
        if let Some(reg) = offset {
            let packed = self.reg(reg);
            let axis = |shift: u32| (((packed >> shift) as i32) << 28 >> 28) as u32;
            at[0] = at[0].wrapping_add(axis(0));
            at[1] = at[1].wrapping_add(axis(4));
        }
        at[2] = match dim {
            TexDim::T3d => self.reg(coords[2]),
            TexDim::T2dArray => layer.map_or(0, |reg| self.reg(reg) & 0xffff),
            _ => 0,
        };
        let texel = env.textures.fetch_level(handle, at, level)?;
        self.land_texture(program, pc, texel, pending);
        Ok(())
    }

    /// `tld`: [`Self::run_tlds`]'s fetch, with a bindless handle and a third offset for 3D.
    pub(super) fn run_tld(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Tld {
            coords,
            layer,
            lod,
            offset,
            handle,
            handle_reg,
            dim,
            sparse,
            ..
        } = op
        else {
            unreachable!("run_tld called with {op:?}");
        };
        let level = lod.map_or(0, |reg| self.reg(reg));
        let handle = match handle_reg {
            Some(reg) => self.reg(reg),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?,
        };
        let mut at = [self.reg(coords[0]), self.reg(coords[1]), 0];
        at[2] = match dim {
            TexDim::T3d => self.reg(coords[2]),
            TexDim::T2dArray => layer.map_or(0, |reg| self.reg(reg) & 0xffff),
            _ => 0,
        };
        if let Some(reg) = offset {
            let packed = self.reg(reg);
            let axis = |shift: u32| (((packed >> shift) as i32) << 28 >> 28) as u32;
            at[0] = at[0].wrapping_add(axis(0));
            at[1] = at[1].wrapping_add(axis(4));
            if dim == TexDim::T3d {
                at[2] = at[2].wrapping_add(axis(8));
            }
        }
        let texel = env.textures.fetch_level(handle, at, level)?;
        self.set_pred(sparse, false);
        self.land_texture(program, pc, texel, pending);
        Ok(())
    }

    /// The general `tex`: LOD, offset and shadow reference share one register, and
    /// an array's layer comes before the coordinates.
    pub(super) fn run_tex(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Tex {
            coords,
            layer,
            dref,
            offset,
            lod,
            handle,
            handle_reg,
            dim,
            ..
        } = op
        else {
            unreachable!("run_tex called with {op:?}");
        };
        // A bindless sample holds the handle in a register.
        let handle = match handle_reg {
            Some(reg) => self.reg(reg),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?,
        };
        let mut u = self.reg_f32(coords[0]);
        // A 1D image has one coordinate.
        let mut v = match dim {
            TexDim::T1d => 0.0,
            _ => self.reg_f32(coords[1]),
        };
        let mut w = self.reg_f32(coords[2]);
        let lod = self.lod(lod, dim);
        // `.AOFFI` packs a signed four-bit offset per axis into one register.
        if let Some(reg) = offset {
            let packed = self.reg(reg);
            let axis = |shift: u32| ((packed >> shift) as i32) << 28 >> 28;
            let (du, dv) = env.textures.texel_step(handle)?;
            u += axis(0) as f32 * du;
            v += axis(4) as f32 * dv;
            if dim == TexDim::T3d {
                let depth = env.textures.dimensions(handle)?[2];
                w += axis(8) as f32 / depth.max(1) as f32;
            }
        }
        let layer = layer.map_or(0, |reg| self.reg(reg) & 0xffff);
        let at = match (dref, dim) {
            (Some(reg), _) => SampleAt::Compare {
                u,
                v,
                layer,
                reference: self.reg_f32(reg),
            },
            (None, TexDim::T3d) => SampleAt::Volume { u, v, w },
            (None, TexDim::TCube) => SampleAt::Cube { s: u, t: v, r: w },
            (None, TexDim::TCubeArray) => SampleAt::CubeArray {
                s: u,
                t: v,
                r: w,
                cube: layer,
            },
            (None, _) => SampleAt::Plane { u, v, layer },
        };
        let color = env.textures.sample_at(handle, at, lod)?;
        self.land_texture(program, pc, color, pending);
        Ok(())
    }

    /// Whether the sample about to run needs its quad's coordinates first.
    pub(super) fn wants_footprint(&self, lod: LodMode, env: &Env) -> bool {
        env.special.derivatives
            && matches!(lod, LodMode::Implicit | LodMode::Bias(_))
            && self.footprint.is_none()
    }

    /// Suspend at the sample, handing the quad its coordinates; it runs again once
    /// [`resolve_warp`] has set the footprint.
    pub(super) fn ask_footprint(&mut self, coords: [u8; 3], dim: TexDim) -> Halt {
        let v = match dim {
            TexDim::T1d => 0.0,
            _ => self.reg_f32(coords[1]),
        };
        let w = match dim {
            TexDim::T3d | TexDim::TCube | TexDim::TCubeArray => self.reg_f32(coords[2]),
            _ => 0.0,
        };
        self.exchange = Some(Exchange::Coordinates([self.reg_f32(coords[0]), v, w]));
        Halt::Warp
    }

    /// How a sample with `mode` picks its level, taking the footprint a quad answered with.
    fn lod(&mut self, mode: LodMode, dim: TexDim) -> Lod {
        let footprint = self.footprint.take();
        let gradient = |bias: f32| match footprint {
            Some(Footprint { dx, dy }) => Lod::Gradient { dx, dy, bias },
            None => Lod::Level(bias),
        };
        match mode {
            LodMode::Zero => Lod::Level(0.0),
            LodMode::Level(reg) => Lod::Level(self.reg_f32(reg)),
            LodMode::Implicit => gradient(0.0),
            LodMode::Bias(reg) => gradient(self.reg_f32(reg)),
            LodMode::Gradient(reg) => {
                let at = |i: u8| self.reg_f32(reg.wrapping_add(i));
                let [dudx, dudy] = [at(0), at(1)];
                let [dvdx, dvdy] = match dim {
                    TexDim::T1d => [0.0, 0.0],
                    _ => [at(2), at(3)],
                };
                Lod::Gradient {
                    dx: [dudx, dvdx, 0.0],
                    dy: [dudy, dvdy, 0.0],
                    bias: 0.0,
                }
            }
        }
    }

    /// `tmml`: the raw level of detail and the level a sample would read, as unsigned 8.8 fixed
    /// point.
    pub(super) fn run_tmml(&mut self, op: Op, env: &Env) -> ShaderResult<()> {
        let Op::Tmml {
            dst,
            mask,
            coords,
            layer,
            handle,
            handle_reg,
            dim,
        } = op
        else {
            unreachable!("run_tmml called with {op:?}");
        };
        let handle = match handle_reg {
            Some(reg) => self.reg(reg),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?,
        };
        let (u, v, w) = (
            self.reg_f32(coords[0]),
            self.reg_f32(coords[1]),
            self.reg_f32(coords[2]),
        );
        let lod = self.lod(LodMode::Implicit, dim);
        let layer = layer.map_or(0, |reg| self.reg(reg) & 0xffff);
        let at = match dim {
            TexDim::T3d => SampleAt::Volume { u, v, w },
            TexDim::TCube => SampleAt::Cube { s: u, t: v, r: w },
            TexDim::TCubeArray => SampleAt::CubeArray {
                s: u,
                t: v,
                r: w,
                cube: layer,
            },
            _ => SampleAt::Plane { u, v, layer },
        };
        let answers = env.textures.level_at(handle, at, lod)?;
        let wanted = answers
            .iter()
            .zip(mask)
            .filter_map(|(&level, wanted)| wanted.then_some(level));
        for (reg, level) in (dst..).zip(wanted) {
            self.set_reg(reg, (level.max(0.0) * 256.0) as u32);
        }
        Ok(())
    }

    /// `txq`: texture size at the `lod` register's level, as integers; layers don't shrink.
    pub(super) fn run_txq(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Txq {
            lod,
            handle,
            handle_reg,
            ..
        } = op
        else {
            unreachable!("run_txq called with {op:?}");
        };
        let handle = match handle_reg {
            Some(reg) => self.reg(reg),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?,
        };
        let [width, height, depth, levels] = env.textures.dimensions(handle)?;
        let level = self.reg(lod);
        let at = |size: u32| size.checked_shr(level).unwrap_or(0).max(1);
        let size = [at(width), at(height), depth, levels];
        self.land_texture(program, pc, size.map(f32::from_bits), pending);
        Ok(())
    }

    /// `tld4`: one channel of a bilinear footprint, or each texel's comparison, offset by
    /// `.AOFFI` or by `.PTP`'s offset per texel.
    pub(super) fn run_tld4(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Tld4 {
            coords,
            layer,
            offset,
            ptp,
            dref,
            handle,
            handle_reg,
            sparse,
            dim,
            component,
            ..
        } = op
        else {
            unreachable!("run_tld4 called with {op:?}");
        };
        let handle = match handle_reg {
            Some(reg) => self.reg(reg),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?,
        };
        let (mut u, mut v) = (self.reg_f32(coords[0]), self.reg_f32(coords[1]));
        let layer = layer.map_or(0, |reg| self.reg(reg) & 0xffff);
        let reference = dref.map(|reg| self.reg_f32(reg));
        let component = usize::from(component);
        let texels = if matches!(dim, TexDim::TCube | TexDim::TCubeArray) {
            let r = self.reg_f32(coords[2]);
            match reference {
                Some(reference) => {
                    env.textures
                        .gather_compare_cube(handle, [u, v, r], layer, reference)?
                }
                None => env
                    .textures
                    .gather_cube(handle, [u, v, r], layer, component)?,
            }
        } else {
            let gather = |u, v| match reference {
                Some(reference) => env.textures.gather_compare(handle, u, v, layer, reference),
                None => env.textures.gather(handle, u, v, layer, component),
            };
            if let Some(regs) = ptp {
                // Texel `i` of the footprint comes from the gather moved by its own offset.
                let step = env.textures.texel_step(handle)?;
                let mut texels = [0.0; 4];
                for (i, texel) in texels.iter_mut().enumerate() {
                    let packed = self.reg(regs[i / 2]) >> (16 * (i % 2));
                    let (u, v) = gather_offset(packed, (u, v), step);
                    *texel = gather(u, v)?[i];
                }
                texels
            } else {
                if let Some(reg) = offset {
                    (u, v) = gather_offset(self.reg(reg), (u, v), env.textures.texel_step(handle)?);
                }
                gather(u, v)?
            }
        };
        self.set_pred(sparse, false);
        self.land_texture(program, pc, texels, pending);
        Ok(())
    }

    /// `tld4s`: `tld4`'s gather of a 2D image, landing as a `texs` does.
    pub(super) fn run_tld4s(
        &mut self,
        program: &Compiled,
        pc: usize,
        op: Op,
        env: &Env,
        pending: &mut Vec<(usize, u8, u32)>,
    ) -> ShaderResult<()> {
        let Op::Tld4s {
            coords,
            offset,
            dref,
            handle,
            component,
            ..
        } = op
        else {
            unreachable!("run_tld4s called with {op:?}");
        };
        let handle = env
            .consts
            .read_const(env.tex_cb_index, crate::texture::handle_offset(handle))?;
        let mut u = self.reg_f32(coords[0]);
        let mut v = self.reg_f32(coords[1]);
        if let Some(reg) = offset {
            (u, v) = gather_offset(self.reg(reg), (u, v), env.textures.texel_step(handle)?);
        }
        let texels = match dref {
            Some(reg) => env
                .textures
                .gather_compare(handle, u, v, 0, self.reg_f32(reg))?,
            None => env
                .textures
                .gather(handle, u, v, 0, usize::from(component))?,
        };
        self.land_texture(program, pc, texels, pending);
        Ok(())
    }

    /// A surface instruction's handle: from its register if bindless, else the texture bank.
    pub(super) fn surface_handle(
        &self,
        handle: u16,
        handle_reg: Option<u8>,
        env: &Env,
    ) -> ShaderResult<u32> {
        match handle_reg {
            Some(reg) => Ok(self.reg(reg)),
            None => env
                .consts
                .read_const(env.tex_cb_index, crate::texture::handle_offset(handle)),
        }
    }

    /// A surface instruction's x, y and layer (low half of its register).
    pub(super) fn surface_coords(&self, coords: u8, dim: SurfaceDim) -> [u32; 3] {
        let at = |i: u8| self.reg(coords.wrapping_add(i));
        match dim {
            SurfaceDim::D1 | SurfaceDim::Buffer1d => [at(0), 0, 0],
            SurfaceDim::Array1d => [at(0), 0, at(1) & 0xffff],
            SurfaceDim::D2 => [at(0), at(1), 0],
            SurfaceDim::Array2d => [at(0), at(1), at(2) & 0xffff],
            SurfaceDim::D3 => [at(0), at(1), at(2)],
        }
    }

    /// Queue a sample's channels, each due before the first instruction that reads it.
    pub(super) fn land_texture(
        &self,
        program: &Compiled,
        pc: usize,
        color: [f32; 4],
        pending: &mut Vec<(usize, u8, u32)>,
    ) {
        for &(reg, store, due) in program.texs_writes(pc) {
            let raw = match store {
                isa::TexsStore::Float(channel) => color[channel].to_bits(),
                // Low half first; an odd channel count pads with zero.
                isa::TexsStore::Halves(low, high) => {
                    let pack = |c: Option<usize>| {
                        u32::from(f32_to_f16(c.map_or(0.0, |channel| color[channel])))
                    };
                    pack(Some(low)) | pack(high) << 16
                }
            };
            pending.retain(|&(_, r, _)| r != reg);
            pending.push((due, reg, raw));
        }
    }
}

/// `(u, v)` moved by a gather's `.AOFFI` register: signed six-bit texel offsets at bits 0 and 8,
/// as Eden's `texture_gather.cpp` reads them. The last pair is one texel in normalized coordinates.
fn gather_offset(packed: u32, (u, v): (f32, f32), (du, dv): (f32, f32)) -> (f32, f32) {
    let axis = |shift: u32| ((packed >> shift) as i32) << 26 >> 26;
    (u + axis(0) as f32 * du, v + axis(8) as f32 * dv)
}
