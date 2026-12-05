//! Programs as the loader sees them: an ExeFS's modules and `main.npdm`, booted into
//! the running process or into a new one.

use std::rc::Rc;

use crate::cpu::*;
use crate::npdm::{AddressSpaceType, Npdm};
use crate::trace::Level;
use crate::{Error, Result};
use switch_formats::nca::Nca;
use switch_formats::nsp::Pfs0;
use switch_formats::source::ByteSource;

/// ExeFS modules in load order.
const MODULE_ORDER: &[&str] = &[
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];

/// A program's ExeFS, parsed.
pub struct Program {
    pub program_id: u64,
    exefs: Vec<u8>,
    pfs0: Pfs0,
}

impl Program {
    pub fn parse(program_id: u64, exefs: Vec<u8>) -> Result<Program> {
        let pfs0 = Pfs0::parse(&exefs)?;
        Ok(Program {
            program_id,
            exefs,
            pfs0,
        })
    }

    /// The modules present, in load order.
    pub fn modules(&self) -> Vec<(&'static str, &[u8])> {
        MODULE_ORDER
            .iter()
            .filter_map(|&name| {
                let file = self.pfs0.find(name)?;
                let start = file.offset as usize;
                Some((name, &self.exefs[start..start + file.size as usize]))
            })
            .collect()
    }

    pub fn is_64_bit(&self) -> bool {
        Npdm::is_64_bit_of(&self.pfs0, &self.exefs)
    }

    pub fn address_space(&self) -> AddressSpaceType {
        Npdm::address_space_of(&self.pfs0, &self.exefs)
    }

    pub fn system_resource_size(&self) -> u32 {
        Npdm::system_resource_size_of(&self.pfs0, &self.exefs)
    }
}

/// A program on the NAND the kernel can start on its own, with sources that already decrypt.
#[derive(Debug, Clone)]
pub struct Installed {
    pub nca: Nca,
    /// The ExeFS section, decrypted.
    pub exefs: Rc<dyn ByteSource>,
    pub exefs_index: usize,
    pub romfs: Option<Rc<dyn ByteSource>>,
    /// An application's add-on content, by content id, mounted in each process that runs it.
    pub add_on_content: Vec<(u64, Rc<dyn ByteSource>)>,
    /// The RomFS of an application's `HtmlDocument` NCA, which its web applets open.
    pub manual: Option<Rc<dyn ByteSource>>,
    /// An application's NACP: its save sizes and add-on content base id.
    pub nacp: Option<crate::control::Nacp>,
}

impl Cpu {
    pub fn install_program(&mut self, installed: Installed) {
        self.installed.insert(installed.nca.program_id, installed);
    }

    /// Take back an installed program; a process already running it keeps running.
    pub fn uninstall_program(&mut self, program_id: u64) {
        self.installed.remove(&program_id);
    }

    pub(crate) fn is_installed(&self, program_id: u64) -> bool {
        self.installed.contains_key(&program_id)
    }

    /// `installed`'s ExeFS, read and checked against its section hash table.
    fn installed_program(&mut self, installed: &Installed) -> Result<Program> {
        let nca = &installed.nca;
        let exefs = nca.pfs0_from_section(&*installed.exefs, installed.exefs_index)?;
        match nca.pfs0_hash_coverage(installed.exefs_index) {
            Some((block, blocks)) => self.log(
                Level::Info,
                &format!(
                    "[exefs] {:#x} bytes, {blocks} blocks of {block:#x} verified against the section hash table",
                    exefs.len()
                ),
            ),
            None => self.log(
                Level::Warn,
                &format!(
                    "[exefs] {:#x} bytes; hash table geometry unrecognised, contents NOT verified",
                    exefs.len()
                ),
            ),
        }
        Program::parse(nca.program_id, exefs)
    }

    /// Boot `installed` as the title, in the running process, with its RomFS, Manual, NACP
    /// and add-on content. Returns where each module landed, entry first.
    pub fn boot_installed(&mut self, installed: &Installed) -> Result<Vec<crate::nso::LoadedNso>> {
        let program = self.installed_program(installed)?;
        if let Some(romfs) = &installed.romfs {
            self.set_romfs_source(Box::new(romfs.clone()));
        }
        self.adopt_application(installed);
        let loaded = self.boot_program(&program)?;
        // After the modules, so its lines follow the boot's.
        self.mount_add_on_content(installed);
        Ok(loaded)
    }

    /// Give the running process what an application brings besides its modules and RomFS:
    /// its Manual, and its NACP's save sizes and add-on content base id.
    fn adopt_application(&mut self, installed: &Installed) {
        if let Some(manual) = &installed.manual {
            self.set_manual_source(Box::new(manual.clone()));
        }
        if let Some(nacp) = &installed.nacp {
            self.set_save_data_quota(crate::services::fs::SaveDataQuota::from(nacp));
            self.set_add_on_content_base_id(nacp.add_on_content_base_id);
        }
    }

    /// Mount the add-on content of `installed` that belongs to it; report and skip the rest.
    fn mount_add_on_content(&mut self, installed: &Installed) {
        for (content_id, src) in &installed.add_on_content {
            let size = src.len();
            match self.add_add_on_content(*content_id, Box::new(src.clone())) {
                Some(index) => self.log(
                    Level::Info,
                    &format!(
                        "[aoc] {content_id:016x} mounted as add-on content {index}, {size:#x} bytes"
                    ),
                ),
                None => self.log(
                    Level::Warn,
                    &format!(
                        "[aoc] {content_id:016x} is not this title's add-on content; not mounted"
                    ),
                ),
            }
        }
    }

    /// Take `program`'s identity and `main.npdm` settings for the running process.
    fn adopt_program(&mut self, program: &Program) -> Result<()> {
        let modules = program.modules();
        self.log(
            Level::Debug,
            &format!(
                "[exefs] entries: {}, loading: {}",
                program
                    .pfs0
                    .files
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                modules
                    .iter()
                    .map(|(name, _)| *name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
        if !modules.iter().any(|(name, _)| *name == "main") {
            return Err(Error::Cpu("no 'main' executable in this ExeFS".into()));
        }
        self.set_program_id(program.program_id);
        self.set_64_bit(program.is_64_bit());
        self.set_address_space(program.address_space());
        let system_resource = program.system_resource_size();
        self.log(
            Level::Debug,
            &format!(
                "[npdm] system resource {system_resource:#x}: {}",
                if system_resource == 0 {
                    "plain heap"
                } else {
                    "virtual address memory"
                }
            ),
        );
        self.set_system_resource_size(system_resource);
        if let Some(priority) = Npdm::main_thread_priority_of(&program.pfs0, &program.exefs) {
            self.set_main_thread_priority(priority);
        }
        if let Some(core) = Npdm::main_thread_core_of(&program.pfs0, &program.exefs) {
            self.set_main_thread_core(core);
        }
        if let Some(mask) = Npdm::core_mask_of(&program.pfs0, &program.exefs) {
            self.set_process_core_mask(mask);
        }
        Ok(())
    }

    /// Boot `program` in the running process. Returns where each module landed, entry first.
    pub fn boot_program(&mut self, program: &Program) -> Result<Vec<crate::nso::LoadedNso>> {
        self.adopt_program(program)?;
        self.ensure_launch_cache_storage();
        if !program.is_64_bit() {
            self.log(Level::Info, "[npdm] AArch32 title: running in A32 state");
            self.set_mode(ExecMode::A32);
        }
        self.boot_retail_program(&program.modules())
    }

    /// ns's `EnsureApplicationSaveData`: the NACP's cache storage exists before the title
    /// runs, so a title may mount it without creating it.
    pub(crate) fn ensure_launch_cache_storage(&mut self) {
        let quota = self.save_data_quota();
        if quota.cache_storage_size > 0 {
            let key = crate::cpu::SaveKey::cache_storage(self.program_id(), 0);
            self.create_cache_storage(
                key,
                quota.cache_storage_size,
                quota.cache_storage_journal_size,
            );
        }
    }

    /// Start installed application `program_id` as a new process beside the running one, set
    /// up as [`Cpu::boot_installed`] sets up a booted one.
    pub(crate) fn spawn_application(&mut self, program_id: u64) -> Result<u64> {
        let pid = self.spawn_installed(program_id)?;
        if let Some(installed) = self.installed.get(&program_id).cloned() {
            self.in_process(pid, |cpu| {
                cpu.adopt_application(&installed);
                cpu.ensure_launch_cache_storage();
                cpu.mount_add_on_content(&installed);
            });
        }
        Ok(pid)
    }

    /// Start installed program `program_id` as a new process beside the running one.
    pub(crate) fn spawn_installed(&mut self, program_id: u64) -> Result<u64> {
        let installed = self
            .installed
            .get(&program_id)
            .cloned()
            .ok_or_else(|| Error::Cpu(format!("{program_id:016x} is not installed")))?;
        let program = self.installed_program(&installed)?;
        if !program.is_64_bit() {
            return Err(Error::Cpu(format!(
                "{program_id:016x} is a 32-bit program, which only runs as the booted title"
            )));
        }
        let pid = self.create_process();
        let entry = self.in_process(pid, |cpu| -> Result<u32> {
            cpu.adopt_program(&program)?;
            if let Some(romfs) = installed.romfs {
                cpu.set_romfs_source(Box::new(romfs));
            }
            let loaded = cpu.load_modules(&program.modules())?;
            Ok(loaded[0].entry)
        });
        match entry {
            Ok(entry) => {
                self.start_main_thread(pid, entry, 0);
                Ok(pid)
            }
            Err(e) => {
                self.machine.processes.remove(&pid);
                Err(e)
            }
        }
    }
}
