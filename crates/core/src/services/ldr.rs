//! `ldr:ro`: run-time NRO loading into the process's `ro` region (see [`crate::cpu::MemoryLayout`]).

use crate::cpu::Cpu;
use crate::trace::Level;
use crate::Result;

const RO_RESULT_MODULE: u32 = 22;

/// One NRO `ldr:ro` has mapped into the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RoModule {
    /// The caller's NRO buffer, so an unload naming the source still finds the module.
    source: u64,
    /// The caller's BSS buffer, whose pages follow the NRO's at `base`.
    bss_source: u64,
    /// The image at `base` followed by its zero-filled BSS, `size` bytes in total; below
    /// 4 GiB, in the module region, as all code is.
    base: u32,
    size: u32,
    nro_size: u32,
    text: (u32, u32),
}

impl Cpu {
    /// `ldr:ro` (`nn::ro::detail::IRoInterface`). `LoadModule` maps the caller's
    /// NRO; relocation is the caller's job. NRR registrations are recorded but not
    /// verified.
    pub(crate) fn ldr_ro_request(
        &mut self,
        tls: u64,
        handle: u64,
        cmd_id: Option<u32>,
    ) -> Result<()> {
        const CONVERT_TO_DOMAIN: u32 = 0;
        if self.ipc_is_control_request(tls) {
            return match cmd_id {
                Some(CONVERT_TO_DOMAIN) => {
                    let obj = self.alloc_domain_object();
                    self.record_domain_object(handle, obj, "ldr:ro");
                    self.write_ipc_response(tls, 0, &[], &obj.to_le_bytes(), &[])
                }
                _ => self.unimplemented_command(tls, "ldr:ro-control", cmd_id),
            };
        }
        // The pid placeholder shifts each argument one word in.
        let data = self.ipc_request_data(tls);
        let mut args = [0u64; 4];
        for (index, arg) in args.iter_mut().enumerate() {
            *arg = self
                .mem
                .read_u64(data.wrapping_add(8 * (index as u64 + 1)))
                .unwrap_or(0);
        }
        match cmd_id {
            // LoadModule(pid, nro_address, nro_size, bss_address, bss_size) -> u64 address.
            Some(0) => self.ldr_ro_load_module(tls, args[0], args[1], args[2], args[3]),
            // UnloadModule(pid, address).
            Some(1) => self.ldr_ro_unload_module(tls, args[0]),
            // RegisterModuleInfo(pid, nrr_address, nrr_size), and 7.0.0+ RegisterProcessModuleInfo.
            Some(2) | Some(10) => self.ldr_ro_register_module_info(tls, args[0], args[1]),
            // UnregisterModuleInfo(pid, nrr_address).
            Some(3) => {
                const NOT_REGISTERED: u32 = RO_RESULT_MODULE | (1029 << 9);
                let nrr_address = args[0];
                match self.process_mut().ro_registrations.remove(&nrr_address) {
                    Some(_) => self.write_ipc_response(tls, 0, &[], &[], &[]),
                    None => self.write_ipc_response(tls, NOT_REGISTERED, &[], &[], &[]),
                }
            }
            // RegisterProcessHandle [3.0.0+]: `nn::ro::Initialize`'s first call.
            Some(4) => self.write_ipc_response(tls, 0, &[], &[], &[]),
            _ => self.unimplemented_command(tls, "ldr:ro", cmd_id),
        }
    }

    /// Move the caller's NRO and BSS pages into the module region and return the address;
    /// both buffers fault until the module is unloaded.
    fn ldr_ro_load_module(
        &mut self,
        tls: u64,
        nro_address: u64,
        nro_size: u64,
        bss_address: u64,
        bss_size: u64,
    ) -> Result<()> {
        const OUT_OF_ADDRESS_SPACE: u32 = RO_RESULT_MODULE | (2 << 9);
        const INVALID_NRO: u32 = RO_RESULT_MODULE | (4 << 9);
        const INVALID_ADDRESS: u32 = RO_RESULT_MODULE | (1025 << 9);
        const INVALID_SIZE: u32 = RO_RESULT_MODULE | (1026 << 9);

        if !Self::ro_is_page_aligned(nro_address) || !Self::ro_is_page_aligned(bss_address) {
            return self.write_ipc_response(tls, INVALID_ADDRESS, &[], &[], &[]);
        }
        // Also keeps a nonsense size from becoming a huge host allocation.
        let too_big = u64::from(self.memory_layout().ro_size);
        if nro_size == 0
            || !Self::ro_is_page_aligned(nro_size)
            || !Self::ro_is_page_aligned(bss_size)
            || nro_size > too_big
            || bss_size > too_big
        {
            return self.write_ipc_response(tls, INVALID_SIZE, &[], &[], &[]);
        }
        let (nro_end, bss_end) = (
            nro_address.saturating_add(nro_size),
            bss_address.saturating_add(bss_size),
        );
        let lendable = |cpu: &Self, start: u64, end: u64| {
            start == end || (cpu.mem.owns_range(start, end) && cpu.mem.lendable(start, end))
        };
        if (nro_address < bss_end && bss_address < nro_end)
            || !lendable(self, nro_address, nro_end)
            || !lendable(self, bss_address, bss_end)
        {
            return self.write_ipc_response(tls, INVALID_ADDRESS, &[], &[], &[]);
        }

        let image = self.read_bytes(nro_address, nro_size as u32);
        let header = match crate::nro::NroHeader::parse(&image) {
            Ok(header) => header,
            Err(e) => {
                self.log(
                    Level::Warn,
                    &format!("[ro] refusing the module at {nro_address:#010x}: {e}"),
                );
                return self.write_ipc_response(tls, INVALID_NRO, &[], &[], &[]);
            }
        };
        // A short BSS would spill the module's data onto the next mapping.
        if bss_size < u64::from(header.bss_size) {
            self.log(
                Level::Warn,
                &format!(
                    "[ro] refusing the module at {nro_address:#010x}: it needs {:#x} bytes of bss \
                 and the caller supplied {bss_size:#x}",
                    header.bss_size
                ),
            );
            return self.write_ipc_response(tls, INVALID_SIZE, &[], &[], &[]);
        }

        let size = (nro_size + bss_size) as u32;
        let Some(base) = self.ro_free_region(size) else {
            self.log(
                Level::Warn,
                &format!(
                    "[ro] no room for a {size:#x}-byte module: {} already mapped",
                    self.process().ro_modules.len()
                ),
            );
            return self.write_ipc_response(tls, OUT_OF_ADDRESS_SPACE, &[], &[], &[]);
        };

        self.quiesce_cores();
        let bss_at = u64::from(base) + nro_size;
        self.mem
            .move_pages(u64::from(base), nro_address, nro_size)?;
        self.mem.move_pages(bss_at, bss_address, bss_size)?;
        self.mem.map_zero(bss_at, bss_size)?;
        self.mem.revoke(nro_address, nro_end);
        self.mem.revoke(bss_address, bss_end);
        let text = (
            base.wrapping_add(header.text_offset),
            base.wrapping_add(header.text_offset)
                .wrapping_add(header.text_size),
        );
        // `.text` is read-execute; `UnloadModule` must undo this.
        self.mem.mark_readonly(u64::from(text.0), u64::from(text.1));
        // Run-time modules carry the `Alias*` memory states; see `Memory::mark_module`.
        let data_at = u64::from(base.wrapping_add(header.data_offset));
        self.mem.mark_module(
            (u64::from(text.0), data_at),
            (data_at, u64::from(base.wrapping_add(size))),
            true,
        );
        self.record_module_name(
            base,
            base.wrapping_add(size),
            &format!("ro@{nro_address:#x}"),
        );
        self.process_mut().ro_modules.insert(
            base,
            RoModule {
                source: nro_address,
                bss_source: bss_address,
                base,
                size,
                nro_size: nro_size as u32,
                text,
            },
        );
        self.log(
            Level::Debug,
            &format!(
                "[ro] mapped the module at {nro_address:#010x} to {base:#010x}: text \
             {:#010x}..{:#010x}, rodata {:#010x}..{:#010x}, data {:#010x}..{:#010x}, bss \
             {:#010x}..{:#010x}",
                text.0,
                text.1,
                base.wrapping_add(header.ro_offset),
                base.wrapping_add(header.ro_offset)
                    .wrapping_add(header.ro_size),
                base.wrapping_add(header.data_offset),
                base.wrapping_add(header.data_offset)
                    .wrapping_add(header.data_size),
                base.wrapping_add(nro_size as u32),
                base.wrapping_add(size),
            ),
        );
        self.write_ipc_response(tls, 0, &[], &u64::from(base).to_le_bytes(), &[])
    }

    /// Unmap a module by the address `LoadModule` returned, or by its source buffer.
    fn ldr_ro_unload_module(&mut self, tls: u64, address: u64) -> Result<()> {
        const NOT_LOADED: u32 = RO_RESULT_MODULE | (1028 << 9);
        let loaded = u32::try_from(address)
            .ok()
            .filter(|base| self.process().ro_modules.contains_key(base));
        let base = if loaded.is_some() {
            loaded
        } else {
            self.process()
                .ro_modules
                .values()
                .find(|m| m.source == address)
                .map(|m| m.base)
        };
        let Some(module) = base.and_then(|base| self.process_mut().ro_modules.remove(&base)) else {
            return self.write_ipc_response(tls, NOT_LOADED, &[], &[], &[]);
        };
        self.quiesce_cores();
        let (start, end) = (
            u64::from(module.base),
            u64::from(module.base) + u64::from(module.size),
        );
        self.mem
            .unmark_readonly(u64::from(module.text.0), u64::from(module.text.1));
        self.mem.unmark_module(start, end);
        let nro_size = u64::from(module.nro_size);
        let bss_size = u64::from(module.size) - nro_size;
        self.mem.restore(module.source, module.source + nro_size);
        self.mem
            .restore(module.bss_source, module.bss_source + bss_size);
        self.mem.move_pages(module.source, start, nro_size)?;
        self.mem
            .move_pages(module.bss_source, start + nro_size, bss_size)?;
        self.forget_module_name(module.base);
        self.log(
            Level::Debug,
            &format!(
                "[ro] unmapped the module at {:#010x} ({:#x} bytes)",
                module.base, module.size
            ),
        );
        self.write_ipc_response(tls, 0, &[], &[], &[])
    }

    /// Record an NRR registration. Only the magic is checked; the signature
    /// chain cannot be verified without console keys.
    fn ldr_ro_register_module_info(
        &mut self,
        tls: u64,
        nrr_address: u64,
        nrr_size: u64,
    ) -> Result<()> {
        /// "NRR0".
        const NRR0_MAGIC: u32 = 0x3052_524E;
        const INVALID_NRR: u32 = RO_RESULT_MODULE | (6 << 9);
        const INVALID_ADDRESS: u32 = RO_RESULT_MODULE | (1025 << 9);
        const INVALID_SIZE: u32 = RO_RESULT_MODULE | (1026 << 9);

        if !Self::ro_is_page_aligned(nrr_address) {
            return self.write_ipc_response(tls, INVALID_ADDRESS, &[], &[], &[]);
        }
        if nrr_size == 0 || !Self::ro_is_page_aligned(nrr_size) || nrr_size > u64::from(u32::MAX) {
            return self.write_ipc_response(tls, INVALID_SIZE, &[], &[], &[]);
        }
        if self.mem.read_u32(nrr_address).unwrap_or(0) != NRR0_MAGIC {
            self.log(Level::Warn, &format!("[ro] no NRR at {nrr_address:#010x}"));
            return self.write_ipc_response(tls, INVALID_NRR, &[], &[], &[]);
        }
        self.process_mut()
            .ro_registrations
            .insert(nrr_address, nrr_size);
        self.write_ipc_response(tls, 0, &[], &[], &[])
    }

    /// First fit over live mappings, so load/unload cycles do not exhaust the region.
    fn ro_free_region(&self, size: u32) -> Option<u32> {
        let layout = self.memory_layout();
        let region_end = layout.ro_addr + layout.ro_size;
        let mut candidate = layout.ro_addr;
        for module in self.process().ro_modules.values() {
            if size <= module.base.saturating_sub(candidate) {
                return Some(candidate);
            }
            candidate = candidate.max(module.base.wrapping_add(module.size));
        }
        (size <= region_end.saturating_sub(candidate)).then_some(candidate)
    }

    fn ro_is_page_aligned(value: u64) -> bool {
        value.is_multiple_of(crate::mem::PAGE_SIZE as u64)
    }
}
