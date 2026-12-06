//! Shader modules, scratch buffers, device errors, and cache eviction.

use crate::bind::{bytes_fingerprint, same_bytes};
use crate::readback::Scratch;
use crate::{
    Gpu, Input, InputKey, CONSTANT_ARENA_BYTES, CONSTANT_BANKS_BYTES, CONSTANT_BINDING_BYTES,
    CONSTANT_TABLES_BYTES, INPUT_CACHE_BYTES, PAGE_BITS, POOL_ALIGN, SHARED_BUFFER_BYTES,
    TABLE_BYTES, TABLE_WORDS, TEXTURE_CACHE_BYTES,
};
use switch_core::gpu::exec::ExecCtx;
use switch_core::gpu::renderer::Software;
use switch_core::gpu::upload::{ConstantUpload, TextureKey, TextureUpload};
use switch_shader::wgsl::{self, Layout, Stage, Translation};

/// Bounds [`Gpu::views`]; a title's draws bind far fewer textures.
const MAX_VIEWS: usize = 4096;

/// Bounds [`Gpu::built_modules`]; a title draws with far fewer program and layout pairs.
const BUILT_MODULE_ENTRIES: usize = 4096;

/// The CPU pages behind `len` bytes at `addr`, as far as the mapping goes.
pub(super) fn guest_pages(ctx: &ExecCtx, addr: u64, len: u64) -> Vec<u32> {
    let end = addr.saturating_add(len);
    let mut pages = Vec::new();
    let mut at = addr;
    while at < end {
        let Some((cpu, run)) = ctx.vmm.translate(at) else {
            break;
        };
        let take = run.min(end - at);
        if take == 0 {
            break;
        }
        let first = cpu >> PAGE_BITS;
        let last = (cpu + take - 1) >> PAGE_BITS;
        pages.extend((first..=last).map(|p| p as u32));
        at += take;
    }
    pages
}

impl Gpu {
    /// The module for this WGSL and its cache key; rejections arrive via the error handler.
    pub(super) fn module(&mut self, what: &str, source: &str) -> (u64, wgpu::ShaderModule) {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        source.hash(&mut hasher);
        let key = hasher.finish();
        if let Some(module) = self.modules.get(&key) {
            return (key, module.clone());
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                // The hash names the module in device time and in `browser_boot.mjs --dump-wgsl`.
                label: Some(&format!("{what} {key:016x}")),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        self.modules.insert(key, module.clone());
        (key, module)
    }

    /// The module of `translation`, numbered `serial`, as `stage` with `layout`; written and
    /// hashed only the first time.
    pub(super) fn built_module(
        &mut self,
        what: &str,
        (translation, serial): (&Translation, u64),
        stage: Stage,
        layout: &Layout,
    ) -> std::result::Result<(u64, wgpu::ShaderModule), String> {
        let key = (
            serial,
            match stage {
                Stage::Vertex => 0,
                Stage::Fragment => 1,
                Stage::Compute => 2,
            },
        );
        // Most recent first: a translation drawn with many layouts compares each until a match.
        if let Some(built) = self.built_modules.get_mut(&key) {
            if let Some(at) = built.iter().position(|(l, _, _)| l == layout) {
                built[..=at].rotate_right(1);
                let (_, hash, module) = &built[0];
                return Ok((*hash, module.clone()));
            }
        }
        let source =
            wgsl::module(translation, stage, layout).map_err(|e| format!("module: {e}"))?;
        let (hash, module) = self.module(what, &source);
        // Translations replaced since leave entries no draw will ask for.
        if self.built_modules.len() >= BUILT_MODULE_ENTRIES {
            self.built_modules.clear();
        }
        self.built_modules
            .entry(key)
            .or_default()
            .insert(0, (layout.clone(), hash, module.clone()));
        Ok((hash, module))
    }

    /// Whatever the device rejected since this was last asked.
    pub(super) fn device_error(&self) -> Option<String> {
        self.failed.lock().ok().and_then(|mut e| e.fresh.take())
    }

    /// Every distinct rejection and the total count, without draining.
    pub(super) fn device_errors(&self) -> (u64, Vec<String>) {
        match self.failed.lock() {
            Ok(e) => (e.count, e.distinct.clone()),
            Err(_) => (0, Vec::new()),
        }
    }

    /// A buffer for the draw in progress; see [`Gpu::scratch`].
    pub(super) fn buffer(
        &mut self,
        what: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = self.kept_buffer(what, bytes, usage);
        self.scratch.push(Scratch::Buffer(buffer.clone()));
        buffer
    }

    /// A buffer of `bytes` the device may already hold from an earlier draw. Nothing may write
    /// to it, since later draws share it.
    pub(super) fn shared_buffer(
        &mut self,
        what: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let key = (usage.bits(), bytes_fingerprint(bytes));
        if let Some((_, buffer)) = self
            .shared_buffers
            .get(&key)
            .and_then(|kept| kept.iter().find(|(held, _)| same_bytes(held, bytes)))
        {
            self.buffers_reused += 1;
            return buffer.clone();
        }
        self.buffers_uploaded += 1;
        let buffer = self.kept_buffer(what, bytes, usage);
        if self.shared_bytes + bytes.len() as u64 > SHARED_BUFFER_BYTES {
            // Recorded draws may still bind them, so they go when the scratch does.
            for (_, buffer) in self.shared_buffers.drain().flat_map(|(_, kept)| kept) {
                self.scratch.push(Scratch::Buffer(buffer));
            }
            self.shared_bytes = 0;
        }
        self.shared_bytes += bytes.len() as u64;
        self.shared_buffers
            .entry(key)
            .or_default()
            .push((bytes.to_vec(), buffer.clone()));
        buffer
    }

    /// A buffer of `bytes` that its owner destroys.
    pub(super) fn kept_buffer(
        &mut self,
        what: &str,
        bytes: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        // Queue writes take whole words, so only a ragged or empty upload is copied to pad it.
        let padded;
        let bytes = if bytes.len().is_multiple_of(4) && !bytes.is_empty() {
            bytes
        } else {
            let mut words = bytes.to_vec();
            words.resize(bytes.len().next_multiple_of(4).max(4), 0);
            padded = words;
            &padded[..]
        };
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(what),
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, bytes);
        buffer
    }

    /// Drop every cached texture the guest has written over, and those under surfaces retired
    /// since, whose texels guest memory does not have yet.
    pub(super) fn evict_written(&mut self, ctx: &mut ExecCtx) {
        for span in std::mem::take(&mut self.space.retired_spans) {
            let pages = guest_pages(ctx, span.start, span.end - span.start);
            self.evict_pages(pages);
        }
        if !ctx.mem.has_dirty_gpu() {
            self.watch_held(ctx, &[]);
            return;
        }
        let dirty = ctx.mem.dirty_gpu_pages();
        self.watch_held(ctx, &dirty);
        self.evict_pages(dirty);
    }

    /// Stencil the device does not hold goes straight to guest memory, on a held surface's
    /// pages: what was just written there is ours, and no reason to sync. Run `write`
    /// between what the guest wrote before it and what it writes after.
    pub(super) fn writing_guest_memory<T>(
        &mut self,
        ctx: &mut ExecCtx,
        write: impl FnOnce(&mut Software, &mut ExecCtx) -> T,
    ) -> T {
        self.evict_written(ctx);
        let out = write(&mut self.software, ctx);
        let dirty = ctx.mem.dirty_gpu_pages();
        // A stencil clear dirties every page of its surface; a list lookup per watched page was quadratic.
        let written: std::collections::HashSet<u32> = dirty.iter().copied().collect();
        for held in self.space.held.values() {
            for &page in held.watched.iter().filter(|page| written.contains(page)) {
                ctx.mem.mark_gpu_page(u64::from(page) << PAGE_BITS);
            }
        }
        self.evict_pages(dirty);
        out
    }

    fn evict_pages(&mut self, dirty: Vec<u32>) {
        self.evict_shaders(&dirty);
        for page in &dirty {
            for key in self.space.input_pages.remove(page).unwrap_or_default() {
                self.forget_input(key);
            }
        }
        for page in dirty {
            let Some(keys) = self.space.page_owners.remove(&page) else {
                continue;
            };
            for key in keys {
                if let Some(bytes) = self.space.texture_cache.remove(&key) {
                    self.cached_bytes -= bytes.len() as u64;
                    self.drop_gpu_texture(&key, bytes.len() as u64);
                }
            }
        }
    }

    /// The device copy of `len` bytes at `addr` that a compute launch only reads, uploaded
    /// on first use and kept until the guest writes them.
    pub(super) fn compute_input(
        &mut self,
        addr: u64,
        len: usize,
        ctx: &ExecCtx,
    ) -> std::result::Result<wgpu::Buffer, String> {
        let (buffer, kept) = self.kept_input(addr, len as u64, wgpu::BufferUsages::STORAGE, ctx)?;
        match kept {
            true => self.inputs_reused += 1,
            false => self.inputs_uploaded += 1,
        }
        Ok(buffer)
    }

    /// The device copy of an indirect draw's index or vertex array, `len` bytes at `addr`:
    /// a mesh pool the draw reads only parts of, kept until the guest writes it.
    pub(super) fn kept_array(
        &mut self,
        addr: u64,
        len: u64,
        usage: wgpu::BufferUsages,
        ctx: &ExecCtx,
    ) -> std::result::Result<wgpu::Buffer, String> {
        let (buffer, kept) = self.kept_input(addr, len, usage, ctx)?;
        match kept {
            true => self.buffers_reused += 1,
            false => self.buffers_uploaded += 1,
        }
        Ok(buffer)
    }

    /// An indirect draw's index or vertex pool from `addr`, as a window of its mapping many
    /// draws share, and `addr`'s offset in it: each draw starting elsewhere in the pool would
    /// otherwise keep a copy of its own.
    pub(super) fn kept_window(
        &mut self,
        addr: u64,
        usage: wgpu::BufferUsages,
        ctx: &ExecCtx,
    ) -> std::result::Result<(wgpu::Buffer, u64), String> {
        let mapping = ctx
            .vmm
            .mapping_at(addr)
            .ok_or("an indirect draw's pool is unmapped")?;
        let end = mapping.gpu_va + mapping.size;
        let base = (addr & !(POOL_ALIGN - 1)).max(mapping.gpu_va);
        let len = (end - base).min(2 * POOL_ALIGN);
        let buffer = self.kept_array(base, len, usage, ctx)?;
        Ok((buffer, addr - base))
    }

    /// The kept device copy of `len` bytes at `addr` for `usage`, uploaded on first use, and
    /// whether it was already there.
    fn kept_input(
        &mut self,
        addr: u64,
        len: u64,
        usage: wgpu::BufferUsages,
        ctx: &ExecCtx,
    ) -> std::result::Result<(wgpu::Buffer, bool), String> {
        let key = (addr, len, usage);
        let pages = guest_pages(ctx, addr, len);
        if let Some(kept) = self.space.inputs.get(&key) {
            if kept.pages == pages {
                return Ok((kept.buffer.clone(), true));
            }
        }
        self.forget_input(key);
        // Watched before the read, so a store racing it is reported.
        for &page in &pages {
            ctx.mem.mark_gpu_page(u64::from(page) << PAGE_BITS);
        }
        let mut bytes = vec![0u8; len as usize];
        ctx.vmm
            .read_into(ctx.mem, addr, &mut bytes)
            .map_err(|e| format!("{e:?}"))?;
        let buffer = self.kept_buffer("kept input", &bytes, usage);
        if pages.is_empty() {
            self.scratch.push(Scratch::Buffer(buffer.clone()));
            return Ok((buffer, false));
        }
        if self.space.input_bytes + buffer.size() > INPUT_CACHE_BYTES {
            let keys: Vec<_> = self.space.inputs.keys().copied().collect();
            for key in keys {
                self.forget_input(key);
            }
        }
        for &page in &pages {
            self.space.input_pages.entry(page).or_default().push(key);
        }
        self.space.input_bytes += buffer.size();
        self.space.inputs.insert(
            key,
            Input {
                buffer: buffer.clone(),
                pages,
            },
        );
        Ok((buffer, false))
    }

    /// Drop a kept compute input; launches recorded but not yet submitted may still bind it.
    fn forget_input(&mut self, key: InputKey) {
        let Some(input) = self.space.inputs.remove(&key) else {
            return;
        };
        for page in &input.pages {
            if let Some(keys) = self.space.input_pages.get_mut(page) {
                keys.retain(|k| *k != key);
                if keys.is_empty() {
                    self.space.input_pages.remove(page);
                }
            }
        }
        self.space.input_bytes -= input.buffer.size();
        self.scratch.push(Scratch::Buffer(input.buffer));
    }

    /// Destroy a cached texture's device copy.
    fn drop_gpu_texture(&mut self, key: &TextureKey, bytes: u64) {
        if let Some(made) = self.space.gpu_textures.remove(key) {
            self.submit_batch();
            for (_, texture) in made {
                texture.destroy();
                self.gpu_texture_bytes = self.gpu_texture_bytes.saturating_sub(bytes);
            }
        }
    }

    /// Keep the textures a draw read before it binds them, so a new texture's device copy is
    /// kept from its first draw; textures with no watchable pages are not kept.
    pub(super) fn keep_textures(&mut self, ctx: &ExecCtx, uploads: &[TextureUpload]) {
        for upload in uploads {
            let key = upload.key;
            // Left unread, so there is nothing to keep.
            let Some(bytes) = upload.bytes() else {
                continue;
            };
            if self.space.texture_cache.contains_key(&key) {
                continue;
            }
            self.uploaded.add_texture(bytes.len());
            self.texture_misses += 1;
            // `source_len` is an upper bound that can exceed the mapping, so stop where the mapping does.
            let pages = guest_pages(ctx, key.addr, upload.source_len);
            // A null image's stand-in has no pages, and nothing can write it.
            if pages.is_empty() && key.addr != 0 {
                continue;
            }
            // Whole-cache eviction, every address space's: the limit is shared.
            let len = bytes.len() as u64;
            if self.cached_bytes + len > TEXTURE_CACHE_BYTES {
                self.submit_batch();
                for space in std::iter::once(&mut self.space).chain(self.parked.values_mut()) {
                    for (_, made) in space.gpu_textures.drain() {
                        for (_, texture) in made {
                            texture.destroy();
                        }
                    }
                    space.texture_cache.clear();
                    space.page_owners.clear();
                }
                self.gpu_texture_bytes = 0;
                self.cached_bytes = 0;
            }
            for &page in &pages {
                self.texture_pages_to_watch.push(page);
                self.space.page_owners.entry(page).or_default().push(key);
            }
            self.space.texture_cache.insert(key, bytes.clone());
            self.cached_bytes += len;
        }
    }

    /// Watch the pages of what the last draw or launch kept, now that `ctx` is mutable.
    pub(super) fn remember_textures(&mut self, ctx: &mut ExecCtx) {
        for (page, key) in std::mem::take(&mut self.shader_to_watch) {
            ctx.mem.mark_gpu_page(u64::from(page) << PAGE_BITS);
            self.space.shader_pages.entry(page).or_default().push(key);
        }
        for page in std::mem::take(&mut self.texture_pages_to_watch) {
            ctx.mem.mark_gpu_page(u64::from(page) << PAGE_BITS);
        }
    }

    /// A view of the whole of `texture`, of `dimension` or the texture's own; kept, since a
    /// browser makes each view a JavaScript object and draws keep binding the same ones.
    pub(super) fn view(
        &mut self,
        texture: &wgpu::Texture,
        dimension: Option<wgpu::TextureViewDimension>,
    ) -> wgpu::TextureView {
        let key = (texture.clone(), dimension);
        if let Some(view) = self.views.get(&key) {
            return view.clone();
        }
        // Views of destroyed textures are never asked for again; this bounds them.
        if self.views.len() >= MAX_VIEWS {
            self.views.clear();
        }
        let layered_as_2d = dimension == Some(wgpu::TextureViewDimension::D2)
            && texture.depth_or_array_layers() > 1;
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension,
            base_array_layer: 0,
            array_layer_count: if layered_as_2d { Some(1) } else { None },
            ..Default::default()
        });
        self.views.insert(key, view.clone());
        view
    }

    /// The buffer [`Gpu::stage_constants`] places constants in.
    pub(super) fn constant_arena(&mut self) -> wgpu::Buffer {
        self.constant_arena
            .get_or_insert_with(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("constants"),
                    size: CONSTANT_ARENA_BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .clone()
    }

    /// Place a stage's constant banks in the arena (`stage` 0 for vertex, 1 for fragment) with
    /// the table `cbRead` indexes them by, answering the table's dynamic offset and the size to
    /// bind; `None` when they could never fit. Each bank is placed once and found again by its
    /// bytes, so a draw that changes one bank places that bank and a table, not every bank.
    pub(super) fn stage_constants(
        &mut self,
        stage: usize,
        banks: &[&ConstantUpload],
    ) -> Option<(u32, u64)> {
        let in_table = |bank: &&&ConstantUpload| bank.bank < wgsl::CONSTANT_BANKS;
        let wanted: u64 = banks
            .iter()
            .filter(in_table)
            .map(|bank| (bank.bytes.len() & !3) as u64)
            .sum();
        if wanted > CONSTANT_BANKS_BYTES {
            return None;
        }
        // Whether this draw placed constants already, which the arena must keep until it is
        // recorded and submitted.
        let placed_already = self.constants_unrecorded;
        self.constants_unrecorded = true;
        let align = u64::from(self.device_limits.min_storage_buffer_offset_alignment);
        let table_end = (self.constant_tables.len() as u64).next_multiple_of(align) + TABLE_BYTES;
        if table_end > CONSTANT_TABLES_BYTES
            || self.constant_banks.len() as u64 + wanted > CONSTANT_BANKS_BYTES
        {
            // Starting over would let later draws overwrite what this one placed first.
            if placed_already {
                return None;
            }
            // Every draw placed so far goes with this submit, so the arena can start over.
            self.constants_unrecorded = false;
            self.submit_batch();
            self.constants_unrecorded = true;
            self.start_constants_over();
        }
        // Each bank's place and length in words, from the start of the banks.
        let mut placed = [0u32; TABLE_WORDS];
        for bank in banks.iter().filter(in_table) {
            let bytes = &bank.bytes[..bank.bytes.len() & !3];
            if bytes.is_empty() {
                continue;
            }
            let at = self.place_bank(stage, bank.bank as usize, bytes);
            let slot = bank.bank as usize * 2;
            placed[slot] = at / 4;
            placed[slot + 1] = (bytes.len() / 4) as u32;
        }
        Some((self.place_table(stage, &placed), CONSTANT_BINDING_BYTES))
    }

    /// Where the banks hold `bytes`, placing them there unless they already are.
    fn place_bank(&mut self, stage: usize, bank: usize, bytes: &[u8]) -> u32 {
        let held = |banks: &[u8], at: u32| {
            let at = at as usize;
            banks
                .get(at..at + bytes.len())
                .is_some_and(|held| same_bytes(held, bytes))
        };
        let len = bytes.len() as u64;
        if let Some(at) = self.last_banks[stage][bank].filter(|&at| held(&self.constant_banks, at))
        {
            self.constants_reused += len;
            return at;
        }
        let print = bytes_fingerprint(bytes);
        if let Some(&at) = self
            .placed_banks
            .get(&print)
            .filter(|&&at| held(&self.constant_banks, at))
        {
            self.last_banks[stage][bank] = Some(at);
            self.constants_reused += len;
            return at;
        }
        let at = self.constant_banks.len() as u32;
        self.constant_banks.extend_from_slice(bytes);
        self.last_banks[stage][bank] = Some(at);
        self.placed_banks.insert(print, at);
        self.constants_placed += len;
        at
    }

    /// The offset of a table pointing at the banks `placed` names, placing one unless an
    /// earlier draw's points at the same. Instances of one draw usually repeat their constants,
    /// and the same offset lets the next instance widen the draw call before it.
    fn place_table(&mut self, stage: usize, placed: &[u32; TABLE_WORDS]) -> u32 {
        // `cbRead` counts each bank's start in words from the table, which sits below every bank.
        let table_at = |offset: u32| {
            let mut table = [0u8; TABLE_BYTES as usize];
            let below = (CONSTANT_TABLES_BYTES as u32 - offset) / 4;
            for (pair, out) in placed.chunks(2).zip(table.chunks_mut(8)) {
                if pair[1] == 0 {
                    continue;
                }
                out[..4].copy_from_slice(&(below + pair[0]).to_le_bytes());
                out[4..].copy_from_slice(&pair[1].to_le_bytes());
            }
            table
        };
        let held = |tables: &[u8], offset: u32| {
            let at = offset as usize;
            tables
                .get(at..at + TABLE_BYTES as usize)
                .is_some_and(|held| held == table_at(offset))
        };
        if let Some(offset) = self.last_tables[stage].filter(|&at| held(&self.constant_tables, at))
        {
            return offset;
        }
        let mut words = [0u8; TABLE_BYTES as usize];
        for (word, out) in placed.iter().zip(words.chunks_mut(4)) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        let print = bytes_fingerprint(&words);
        if let Some(&offset) = self
            .placed_tables
            .get(&print)
            .filter(|&&at| held(&self.constant_tables, at))
        {
            self.last_tables[stage] = Some(offset);
            return offset;
        }
        let align = self.device_limits.min_storage_buffer_offset_alignment as usize;
        let offset = self.constant_tables.len().next_multiple_of(align);
        self.constant_tables.resize(offset, 0);
        self.constant_tables
            .extend_from_slice(&table_at(offset as u32));
        let offset = offset as u32;
        self.last_tables[stage] = Some(offset);
        self.placed_tables.insert(print, offset);
        offset
    }

    /// Forget everything placed in the arena, once every draw that reads it is submitted.
    fn start_constants_over(&mut self) {
        self.constant_tables.clear();
        self.constant_banks.clear();
        self.tables_flushed = 0;
        self.banks_flushed = 0;
        self.placed_tables.clear();
        self.placed_banks.clear();
        self.last_tables = [None; 2];
        self.last_banks = [[None; wgsl::CONSTANT_BANKS as usize]; 2];
    }

    /// Write what was placed in the arena since the last submit, ahead of the next one. Only
    /// new bytes are written: draws recorded but not yet submitted still read the older ones.
    fn flush_constants(&mut self) {
        let Some(arena) = &self.constant_arena else {
            self.tables_flushed = self.constant_tables.len();
            self.banks_flushed = self.constant_banks.len();
            return;
        };
        for (staged, flushed, base) in [
            (&self.constant_tables, &mut self.tables_flushed, 0),
            (
                &self.constant_banks,
                &mut self.banks_flushed,
                CONSTANT_TABLES_BYTES,
            ),
        ] {
            let from = *flushed;
            if staged.len() > from {
                self.queue
                    .write_buffer(arena, base + from as u64, &staged[from..]);
                *flushed = staged.len();
            }
        }
    }

    /// Submit the draws recorded so far. A queue submit costs over a millisecond in a browser,
    /// so draws share one; anything else that submits, or destroys what they use, goes first.
    #[track_caller]
    pub(super) fn submit_batch(&mut self) {
        self.end_pass();
        self.flush_constants();
        if let Some(mut batch) = self.batch.take() {
            self.batched_draws = 0;
            let times = self.resolve_times(&mut batch);
            timed!(self, encode, self.queue.submit([batch.finish()]));
            self.map_times(times);
        }
    }

    /// The batch's encoder with no pass open, for the backend's own copies and passes between
    /// draws, which then run in order with them. Hand it back with [`Gpu::restore_batch`].
    #[track_caller]
    pub(super) fn take_batch(&mut self) -> wgpu::CommandEncoder {
        self.end_pass();
        self.batch.take().unwrap_or_else(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("draws"),
                })
        })
    }

    pub(super) fn restore_batch(&mut self, encoder: wgpu::CommandEncoder) {
        self.batch = Some(encoder);
    }

    /// Submit an encoder after the draws recorded before it.
    #[track_caller]
    pub(super) fn submit_with_batch(&mut self, mut encoder: wgpu::CommandEncoder) {
        self.end_pass();
        self.flush_constants();
        let batch = self.batch.take().map(|batch| batch.finish());
        self.batched_draws = 0;
        let times = self.resolve_times(&mut encoder);
        timed!(
            self,
            encode,
            self.queue
                .submit(batch.into_iter().chain([encoder.finish()]))
        );
        self.map_times(times);
    }

    /// Destroy `texture`, and the whole clear waiting for it: whatever read it since the clear
    /// recorded that clear first.
    pub(super) fn destroy_texture(&mut self, texture: &wgpu::Texture) {
        self.pending_clears
            .retain(|(pending, _)| pending != texture);
        texture.destroy();
    }

    pub(super) fn release_scratch(&mut self) {
        if self.batch.is_some() {
            // Recorded draws still use it, unless they are submitted first: a pass of hundreds of
            // draws can each leave a large stale copy behind.
            let pending: u64 = self.scratch.iter().map(Scratch::bytes).sum();
            if pending < crate::MAX_SCRATCH_BYTES && self.scratch.len() < crate::MAX_SCRATCH_ITEMS {
                return;
            }
            self.submit_batch();
        }
        for made in std::mem::take(&mut self.scratch) {
            match made {
                Scratch::Buffer(buffer) => buffer.destroy(),
                Scratch::Texture(texture) => self.destroy_texture(&texture),
            }
        }
        if self.bind_groups.len() >= crate::MAX_BIND_GROUPS {
            for binding in self.bind_groups.drain().map(|(_, binding)| binding) {
                for buffer in binding.buffers {
                    buffer.destroy();
                }
            }
        }
    }
}
