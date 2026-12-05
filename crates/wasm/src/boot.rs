//! Loading and booting programs.

use switch_core::cpu::{Cpu, MissingArchive};
use switch_core::nro::LoadedNro;
use switch_core::trace::Level;
use switch_formats::nca::{ContentType, Nca};
use switch_formats::source::{ByteSource, Window};
use wasm_bindgen::prelude::*;

use crate::games::GameParts;
use crate::{container, nsp_file_source, session, HostSource, Session};

/// End the running title and its applets, leaving the console ready for the next one.
#[wasm_bindgen]
pub fn switch_end_title() {
    let s = session();
    s.cpu.end_title();
    s.activity.forget_threads();
    crate::audio::drop_queued();
    crate::input::reset();
    s.control = None;
    s.needs_firmware = false;
    s.last_error.clear();
}

/// Whether the booted title reads system data archives that only firmware provides.
#[wasm_bindgen]
pub fn switch_needs_firmware() -> bool {
    session().needs_firmware
}

/// A booted program: where it starts, and the system data archives it reads that are missing.
pub(crate) struct Booted {
    pub(crate) entry: u64,
    pub(crate) missing: Vec<MissingArchive>,
}

/// Finish loading the NRO `data`, which `booted` the CPU.
fn load_nro_bytes(
    s: &mut Session,
    data: &[u8],
    booted: switch_core::Result<LoadedNro>,
) -> Result<u64, String> {
    s.control = None;
    let loaded = booted.map_err(|e| e.to_string())?;
    // Cached for display only: homebrew runs in another title's process.
    s.control = switch_core::control::Control::from_nro(data);
    let what = match &s.control {
        Some(c) if !c.publisher.is_empty() => format!("{} - {}", c.name, c.publisher),
        Some(c) if !c.name.is_empty() => c.name.clone(),
        _ => "an NRO".to_owned(),
    };
    s.cpu.log(
        Level::Info,
        &format!("Loaded {what}, entry {:#010x}", loaded.entry),
    );
    crate::log::collect(&mut s.cpu);
    s.cpu.halted = false;
    Ok(loaded.entry as u64)
}

/// Load the program in `file`, an ELF or an NRO by its magic, read here. Returns the entry
/// address, or fails with the reason.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn switch_load_program(file: web_sys::Blob) -> Result<f64, String> {
    let data = crate::blob::read_vec(&file)
        .await
        .map_err(|e| format!("the file could not be read: {e:?}"))?;
    load_image(session(), &data, None).map(|entry| entry as f64)
}

/// Load `data`, an ELF or an NRO by its magic, from `sd_path` on the SD card if it came from there.
fn load_image(s: &mut Session, data: &[u8], sd_path: Option<&str>) -> Result<u64, String> {
    if data.starts_with(b"\x7fELF") {
        return load_elf_bytes(s, data);
    }
    crate::log::collect(&mut s.cpu);
    let booted = s.cpu.boot_homebrew(data, sd_path);
    load_nro_bytes(s, data, booted)
}

/// The path the exited homebrew asked to run next, or empty.
#[wasm_bindgen]
pub fn switch_next_load() -> String {
    session().cpu.next_load_path().unwrap_or_default()
}

/// Load the ELF or NRO at `path` on the SD card.
#[wasm_bindgen]
pub fn switch_load_sd(path: &str) -> Result<f64, String> {
    let s = session();
    let Some(size) = s.cpu.fs.size(path) else {
        return Err(format!("{path} is not on the SD card"));
    };
    let mut data = vec![0u8; size as usize];
    s.cpu.fs.read(path, 0, &mut data);
    load_image(s, &data, Some(path)).map(|entry| entry as f64)
}

/// Boot the game `parts` make as the title, logging what it reads that only firmware provides.
pub(crate) fn boot_game<S: ByteSource + Clone + 'static>(
    keys: &switch_formats::keys::KeySet,
    cpu: &mut Cpu,
    parts: GameParts<S>,
) -> Result<Booted, String> {
    let installed = crate::games::assemble(keys, cpu, parts)?;
    crate::log::collect(cpu);
    let title = installed.nca.program_id;
    let loaded = cpu.boot_installed(&installed).map_err(|e| e.to_string())?;
    let entry = u64::from(loaded[0].entry);
    let missing = cpu.missing_system_archives(&loaded);
    for archive in &missing {
        cpu.log(
            Level::Warn,
            &format!(
                "[launch] this title reads the {} system archive ({:016x}), which only firmware provides",
                archive.name, archive.data_id
            ),
        );
    }
    cpu.log(
        Level::Info,
        &format!("Launched {title:016x}, entry {entry:#010x}"),
    );
    crate::log::collect(cpu);
    Ok(Booted { entry, missing })
}

/// Boot the open container: NSP file `index`, else the container's Program NCA, else the
/// container itself when it is a standalone NCA. Returns the entry address, or fails with
/// the reason (including that no `prod.keys` are loaded).
#[wasm_bindgen]
pub fn switch_launch(index: Option<u32>) -> Result<f64, String> {
    let s = session();
    let container = container(s)?;
    let (program, manual) = if index.is_none() && s.nsp_files.is_empty() {
        let nca = Nca::parse_source(&container, Some(&s.keys)).map_err(|e| e.to_string())?;
        let whole = Window::new(container, 0, container.len, "nca")?;
        ((nca, whole), None)
    } else {
        let index = match index {
            Some(index) => index as usize,
            None => s
                .ncas
                .iter()
                .find(|(_, nca)| nca.content_type == ContentType::Program)
                .map(|(index, _)| *index)
                .ok_or("no Program NCA in this container (or its header couldn't be decrypted; load prod.keys)")?,
        };
        let nca_src = nsp_file_source(s, index as u32)?;
        // An NCA whose header did not parse is parsed again for the reason.
        let nca = match s.ncas.iter().find(|(i, _)| *i == index) {
            Some((_, nca)) => nca.clone(),
            None => Nca::parse_source(&nca_src, Some(&s.keys)).map_err(|e| e.to_string())?,
        };
        s.cpu.log(
            Level::Info,
            &format!("[launch] {}", s.nsp_files[index].name),
        );
        // Try the bundled ticket before external title.keys.
        let _ = switch_formats::ticket::load_bundled_title_key(
            &mut s.keys,
            &nca,
            &s.nsp_files,
            &container,
        );
        ((nca, nca_src), manual_part(s, container))
    };
    let update = match &s.update {
        Some(update) => Some((update.nca.clone(), update.program_window()?)),
        None => None,
    };
    let mut dlc = Vec::new();
    for held in &s.dlc {
        match held.window() {
            Ok(window) => dlc.push((held.content_id, window)),
            Err(e) => s.cpu.log(
                Level::Error,
                &format!("[aoc] {:016x} could not be read: {e}", held.content_id),
            ),
        }
    }
    let parts = GameParts {
        program,
        update,
        dlc,
        manual,
        nacp: s.container_nacp.clone(),
    };
    let booted = boot_game(&s.keys, &mut s.cpu, parts)?;
    s.needs_firmware = !booted.missing.is_empty();
    Ok(booted.entry as f64)
}

/// The open container's `HtmlDocument` NCA and the window it is read through.
fn manual_part(s: &Session, container: HostSource) -> Option<(Nca, Window<HostSource>)> {
    let (index, nca) =
        switch_formats::nca::find_html_document(&s.ncas, &s.nsp_files, &container, &s.keys)?;
    let f = &s.nsp_files[*index];
    let window = Window::new(container, f.offset, f.size, &f.name).ok()?;
    Some((nca.clone(), window))
}

/// Load an AArch64 ELF into the CPU. Returns the entry address.
fn load_elf_bytes(s: &mut Session, data: &[u8]) -> Result<u64, String> {
    // An ELF carries no control data.
    s.control = None;
    let elf = s.cpu.boot_elf(data).map_err(|e| e.to_string())?;
    s.cpu.log(
        Level::Info,
        &format!("Loaded an ELF, entry {:#010x}", elf.entry),
    );
    crate::log::collect(&mut s.cpu);
    s.cpu.halted = false;
    Ok(elf.entry)
}
