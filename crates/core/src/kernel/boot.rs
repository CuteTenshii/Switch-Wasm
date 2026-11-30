//! Booting homebrew and retail programs.

use crate::cpu::*;
use crate::trace::Level;
use crate::{Error, Result};
use switch_arm::regs::SP_SLOT;

impl Cpu {
    /// Map a runtime environment and point SP at a stack, as the loader does before
    /// jumping to a program's entry point. Only hosts booting real homebrew call this.
    pub fn bootstrap(&mut self) {
        self.map_runtime();
        self.regs[SP_SLOT] = STACK_TOP;
        // TLS base, clear of the heap, the stack and the GPU driver's own allocations.
        self.tpidr = u64::from(MAIN_THREAD_TLS_BASE);
    }

    /// The address-space half of [`Cpu::bootstrap`]: the stack and the exit trampolines.
    pub(crate) fn map_runtime(&mut self) {
        // The whole guest space is lazily mapped: reads see zeros, writes allocate on first touch.
        self.refresh_memory_layout();
        let _ = self.mem.map_zero(STACK_TOP - STACK_SIZE, STACK_SIZE);
        // LR points at a stub that calls ExitProcess (svc 0x07), so returning from main exits cleanly.
        let _ = self.mem.map_zero(u64::from(SELF_RETURN_TRAMPOLINE), 0x10);
        self.mem
            .write_u32(u64::from(SELF_RETURN_TRAMPOLINE), 0xD400_00E1)
            .ok(); // svc #7
        self.mem
            .write_u32(u64::from(SELF_RETURN_TRAMPOLINE + 4), 0x1400_0000)
            .ok(); // b .
                   // Returning from a thread entry point is `svcExitThread` (svc 0x0A).
        let _ = self.mem.map_zero(u64::from(THREAD_EXIT_TRAMPOLINE), 0x10);
        self.mem
            .write_u32(u64::from(THREAD_EXIT_TRAMPOLINE), 0xD400_0141)
            .ok(); // svc #0xa
        self.mem
            .write_u32(u64::from(THREAD_EXIT_TRAMPOLINE + 4), 0x1400_0000)
            .ok(); // b .
    }

    /// Boot a homebrew NRO as HBL does, entering its crt0 with the environment block. `at` is
    /// the SD card path it came from, passed as `argv[0]` so it finds the files beside it.
    pub fn boot_homebrew(
        &mut self,
        data: &[u8],
        at: Option<&str>,
    ) -> Result<crate::nro::LoadedNro> {
        let argv0 = match at {
            Some(path) => format!("sdmc:{}", path.strip_prefix("sdmc:").unwrap_or(path)),
            None => {
                self.fs
                    .write_file(crate::nro::HOMEBREW_NRO_PATH, data.to_vec());
                crate::nro::HOMEBREW_NRO_PATH.to_owned()
            }
        };
        self.mem.clear_modules();
        self.process_mut().module_names.clear();
        let loaded = crate::nro::load_nro(&self.mem, data)?;
        let end = loaded
            .data
            .mem_addr
            .wrapping_add(loaded.data.file_size)
            .wrapping_add(loaded.bss_size);
        self.record_module_name(loaded.base, end, "homebrew");
        self.process_mut().image_size = u64::from(end - loaded.base);
        if loaded.env_addr != 0 {
            crate::nro::write_argv0(&self.mem, &argv0);
        }
        self.out.clear();
        self.trace.clear();
        self.halted = false;
        self.process_mut().guest_fatal = None;
        self.trace_enabled = false;
        self.set_entry_regs(loaded.env_addr);
        self.set_pc(loaded.entry);
        Ok(loaded)
    }

    /// The path a homebrew that exited asked to run next, as hbmenu does through `envSetNextLoad`.
    pub fn next_load_path(&self) -> Option<String> {
        let mut buf = [0u8; crate::nro::NEXT_LOAD_BUFFER_SIZE];
        self.mem
            .read_into(u64::from(crate::nro::NEXT_LOAD_PATH_ADDR), &mut buf)
            .ok()?;
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        let path = std::str::from_utf8(&buf[..len]).ok()?;
        (!path.is_empty()).then(|| path.to_owned())
    }

    /// Load an AArch64 or 32-bit ARM ELF and point the CPU at its entry.
    pub fn boot_elf(&mut self, data: &[u8]) -> Result<crate::elf::LoadedElf> {
        let elf = crate::elf::load_elf(&self.mem, data)?;
        self.set_pc(elf.entry as u32);
        self.set_entry_regs(0);
        if elf.is_32_bit {
            self.set_mode(crate::cpu::ExecMode::A32);
            // A Thumb entry point has bit 0 set.
            if elf.entry & 1 != 0 {
                self.thumb = true;
                self.pc = elf.entry as u32 & !1;
            }
        }
        Ok(elf)
    }

    /// Reset the registers to the entry convention: `x1 = UINT64_MAX` with an env block, else 1.
    fn set_entry_regs(&mut self, env_addr: u32) {
        for i in 0..=30u8 {
            self.set_reg(i, 0);
        }
        self.set_reg(0, env_addr as u64);
        self.set_reg(1, if env_addr != 0 { u64::MAX } else { 1 });
        self.set_reg(30, SELF_RETURN_TRAMPOLINE as u64);
    }

    /// Boot a retail title's modules (`rtld`, `main`, `subsdk*`, `sdk`, in that order)
    /// back to back in one address space and enter `rtld`, which relocates the rest.
    pub fn boot_retail_program(
        &mut self,
        modules: &[(&str, &[u8])],
    ) -> Result<Vec<crate::nso::LoadedNso>> {
        self.out.clear();
        self.trace.clear();
        self.halted = false;
        self.process_mut().guest_fatal = None;
        self.trace_enabled = false;
        for i in 0..=30u8 {
            self.set_reg(i, 0);
        }
        // Horizon's entry ABI: X0 is 0 for a normal launch, X1 the main thread handle
        // (`nnSdk` compares `SdkMutex` lock words against it).
        self.set_reg(1, MAIN_THREAD_HANDLE);
        if self.mode == ExecMode::A32 {
            // A32 keeps SP in r13; restore it after clearing the registers.
            self.regs[13] = self.regs[SP_SLOT];
            self.regs[14] = SELF_RETURN_TRAMPOLINE as u64;
        } else {
            self.set_reg(30, SELF_RETURN_TRAMPOLINE as u64);
        }

        let loaded = self.load_modules(modules)?;
        self.set_pc(loaded[0].entry);
        self.seed_applet_launch_arguments();
        self.seed_launch_parameters();
        Ok(loaded)
    }

    /// Load `modules` back to back from [`crate::nso::NSO_BASE`] into the running process.
    pub(crate) fn load_modules(
        &mut self,
        modules: &[(&str, &[u8])],
    ) -> Result<Vec<crate::nso::LoadedNso>> {
        self.mem.clear_modules();
        self.process_mut().module_names.clear();
        const MODULE_ALIGN: u32 = 0x1000;
        let (code_start, code_end) = self.memory_layout().code_range();
        let mut base = crate::nso::NSO_BASE;
        let mut loaded = Vec::with_capacity(modules.len());
        // Name the title, so fault addresses are read against the right binary.
        self.log(
            Level::Info,
            &format!("[loader] program {:#018x}", self.process().program_id),
        );
        for (name, data) in modules {
            let span = crate::nso::image_span(data)
                .map_err(|e| Error::Cpu(format!("loading module {name:?}: {e}")))?;
            let span_end = u64::from(base) + span;
            if u64::from(base) < code_start || span_end > code_end {
                return Err(Error::Cpu(format!(
                    "module {name:?} would span {base:#x}..{span_end:#x}, past the code region \
                     {code_start:#x}..{code_end:#x}"
                )));
            }
            let module = crate::nso::load_nso(&self.mem, data, base).map_err(|e| {
                Error::Cpu(format!("loading module {:?} at {:#x}: {}", name, base, e))
            })?;
            let image_end = module
                .data
                .mem_addr
                .wrapping_add(module.data.file_size)
                .wrapping_add(module.bss_size);
            // Where each module landed; `rtld` finds them itself via `svcQueryMemory`.
            self.log(Level::Debug, &format!(
                "[loader] {} at {:#010x}: text {:#010x}..{:#010x}, rodata {:#010x}..{:#010x}, data {:#010x}..{:#010x}, bss {:#010x}..{:#010x}",
                name,
                module.base,
                module.text.mem_addr,
                module.text.mem_addr.wrapping_add(module.text.file_size),
                module.ro.mem_addr,
                module.ro.mem_addr.wrapping_add(module.ro.file_size),
                module.data.mem_addr,
                module.data.mem_addr.wrapping_add(module.data.file_size),
                module.data.mem_addr.wrapping_add(module.data.file_size),
                image_end,
            ));
            self.record_module_name(module.base, image_end, name);
            base = image_end.wrapping_add(MODULE_ALIGN - 1) & !(MODULE_ALIGN - 1);
            loaded.push(module);
        }
        if loaded.is_empty() {
            return Err(Error::Cpu("no modules to boot".into()));
        }
        self.process_mut().image_size = u64::from(base - crate::nso::NSO_BASE);
        Ok(loaded)
    }

    /// Seed `am`'s launch parameters as a console's launcher would, including the
    /// `PreselectedUser` that `nn::account::OpenPreselectedUser` requires.
    pub(crate) fn seed_launch_parameters(&mut self) {
        self.process_mut().am_launch_parameters.clear();
        if crate::services::am::is_library_applet(self.process().program_id) {
            return;
        }
        let user = crate::services::am::preselected_user_parameter(self.current_user().uid);
        self.process_mut()
            .am_launch_parameters
            .insert(crate::services::am::LAUNCH_PARAMETER_PRESELECTED_USER, user);
    }

    /// Queue what a library applet's caller would push: `LibAppletCommonArguments`, then
    /// the applet's own launch structs (see [`crate::services::am::applet_launch_storages`]).
    pub(crate) fn seed_applet_launch_arguments(&mut self) {
        self.process_mut().am_in_data.clear();
        self.process_mut().am_out_data.clear();
        self.process_mut().am_interactive_in.clear();
        self.process_mut().am_interactive_out.clear();
        if !crate::services::am::is_library_applet(self.process().program_id) {
            return;
        }
        const COMMON_ARGS_VERSION: u32 = 1;
        const COMMON_ARGS_SIZE: u32 = 0x20;
        let mut args = Vec::with_capacity(COMMON_ARGS_SIZE as usize);
        args.extend_from_slice(&COMMON_ARGS_VERSION.to_le_bytes());
        args.extend_from_slice(&COMMON_ARGS_SIZE.to_le_bytes());
        // LaVersion: the applet's own interface revision.
        args.extend_from_slice(
            &crate::services::am::applet_interface_version(self.process().program_id).to_le_bytes(),
        );
        // ExpectedThemeColor: 0 is the basic white theme.
        args.extend_from_slice(&0u32.to_le_bytes());
        // PlayStartupSound, then padding out to the tick field.
        args.resize(0x18, 0);
        // The tick the caller started the applet at.
        args.extend_from_slice(&0u64.to_le_bytes());
        self.process_mut().am_in_data.push_back(args);
        // Then the applet's own launch structs.
        let user = self.current_user().uid;
        for storage in crate::services::am::applet_launch_storages(self.process().program_id, user)
        {
            self.process_mut().am_in_data.push_back(storage);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cpu::*;
    use crate::mem::MemoryState;
    use crate::nso::tests::build_nso;

    fn runtime_words(cpu: &Cpu) -> [u32; 2] {
        [SELF_RETURN_TRAMPOLINE, THREAD_EXIT_TRAMPOLINE]
            .map(|at| cpu.mem.read_u32(u64::from(at)).unwrap())
    }

    #[test]
    fn a_module_with_gigabytes_of_bss_leaves_the_runtime_alone() {
        let mut cpu = Cpu::new();
        cpu.bootstrap();
        let stubs = runtime_words(&cpu);
        let backed = cpu.mem.mapped_bytes();
        // Hatsune Miku: Project DIVA Mega Mix's `main`.
        let main = build_nso(&[0; 0x100], &[0; 0x100], &[0; 0x100], 0xBDD2_2928);
        let span = crate::nso::image_span(&main).unwrap();

        let loaded = cpu.boot_retail_program(&[("main", &main)]).unwrap();

        assert_eq!(runtime_words(&cpu), stubs);
        assert!(cpu.mem.mapped_bytes() - backed < 0x10_0000);
        let bss = u64::from(loaded[0].data.mem_addr + loaded[0].data.file_size) + 0x1000_0000;
        let run = cpu.mem.state_run(bss, cpu.memory_layout().space_end);
        assert_eq!(run.state, MemoryState::CodeData);
        assert!(run.mapped, "an untouched `.bss` page is the module's");
        let used = cpu.used_memory_size();
        assert!(
            (span..span + 0x1000).contains(&used),
            "{used:#x} for {span:#x}"
        );
    }

    #[test]
    fn a_module_past_the_code_region_is_refused_before_it_is_mapped() {
        for is_64_bit in [true, false] {
            let mut cpu = Cpu::new();
            cpu.set_64_bit(is_64_bit);
            cpu.bootstrap();
            let stubs = runtime_words(&cpu);
            let backed = cpu.mem.mapped_bytes();
            let (start, end) = cpu.memory_layout().code_range();
            let main = build_nso(&[0; 0x100], &[], &[0; 0x100], (end - start) as u32);

            assert!(cpu.boot_retail_program(&[("main", &main)]).is_err());
            assert_eq!(runtime_words(&cpu), stubs);
            assert_eq!(cpu.mem.mapped_bytes(), backed);
        }
    }
}
