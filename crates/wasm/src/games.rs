//! Games as the kernel starts them, whether booted from the open container or started by the
//! Home Menu from the game folder: the same program, update, add-on content, Manual and NACP.

#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

use std::rc::Rc;

use switch_core::control::Nacp;
use switch_core::cpu::{Cpu, Installed};
use switch_core::trace::Level;
use switch_formats::keys::KeySet;
use switch_formats::nca::{ContentType, Nca};
use switch_formats::nsp::Pfs0File;
use switch_formats::source::{ByteSource, Window};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

use crate::container::{is_add_on_content_id, read_control};
#[cfg(target_arch = "wasm32")]
use crate::session;
#[cfg(target_arch = "wasm32")]
use crate::HostSource;

/// A game's NCAs, each with the source it is read through.
pub(crate) struct GameParts<S> {
    /// The Program NCA that is booted.
    pub(crate) program: (Nca, S),
    /// An update's Program NCA, used only when it patches `program`.
    pub(crate) update: Option<(Nca, S)>,
    /// Add-on content Data NCAs, by content id.
    pub(crate) dlc: Vec<(u64, S)>,
    /// The `HtmlDocument` NCA.
    pub(crate) manual: Option<(Nca, S)>,
    pub(crate) nacp: Option<Nacp>,
}

/// The game `parts` make, as [`Cpu::boot_installed`] boots it and the Home Menu starts it.
/// Fails without an ExeFS; parts that cannot be read are logged to `cpu` and left out.
pub(crate) fn assemble<S: ByteSource + Clone + 'static>(
    keys: &KeySet,
    cpu: &mut Cpu,
    parts: GameParts<S>,
) -> Result<Installed, String> {
    let (base, base_src) = parts.program;
    let update = parts
        .update
        .filter(|(update, _)| update.is_update() && update.program_id == base.program_id);
    // An update's ExeFS is a complete replacement set of modules, and its RomFS a patch.
    let (program, program_src) = match &update {
        Some((update, src)) => {
            cpu.log(
                Level::Info,
                &format!(
                    "[update] {:016x} runs the update's modules, over its own RomFS",
                    base.program_id
                ),
            );
            (update.clone(), src.clone())
        }
        None => (base.clone(), base_src.clone()),
    };
    let exefs_index = program
        .exefs_section_index()
        .ok_or("no ExeFS (PFS0) section in this NCA")?;
    let exefs = Rc::new(program.section_source(program_src, keys, exefs_index)?);
    let romfs = match update {
        Some((update, src)) => {
            match switch_formats::bktr::patched_romfs_source(&update, src, &base, base_src, keys) {
                Ok(romfs) => Some(Rc::new(romfs) as Rc<dyn ByteSource>),
                Err(e) => {
                    cpu.log(
                        Level::Error,
                        &format!("the update's RomFS is unreadable: {e}"),
                    );
                    None
                }
            }
        }
        None => base.romfs_section_index().and_then(|index| {
            match base.romfs_source(base_src, keys, index) {
                Ok(romfs) => Some(Rc::new(romfs) as Rc<dyn ByteSource>),
                Err(e) => {
                    cpu.log(Level::Error, &format!("romfs unavailable: {e}"));
                    None
                }
            }
        }),
    };
    let mut add_on_content = Vec::new();
    for (content_id, src) in parts.dlc {
        match data_romfs(src, keys) {
            Ok(romfs) => add_on_content.push((content_id, romfs)),
            Err(e) => cpu.log(
                Level::Error,
                &format!("[aoc] {content_id:016x} could not be read: {e}"),
            ),
        }
    }
    let manual = parts
        .manual
        .and_then(|(nca, src)| match romfs_of(&nca, src, keys) {
            Ok(romfs) => Some(romfs),
            Err(e) => {
                cpu.log(Level::Warn, &format!("the Manual is unreadable: {e}"));
                None
            }
        });
    Ok(Installed {
        nca: program,
        exefs,
        exefs_index,
        romfs,
        add_on_content,
        manual,
        nacp: parts.nacp,
    })
}

/// The RomFS of the Data NCA `src` holds.
fn data_romfs<S: ByteSource + 'static>(
    src: S,
    keys: &KeySet,
) -> Result<Rc<dyn ByteSource>, String> {
    let nca = Nca::parse_source(&src, Some(keys))?;
    romfs_of(&nca, src, keys)
}

fn romfs_of<S: ByteSource + 'static>(
    nca: &Nca,
    src: S,
    keys: &KeySet,
) -> Result<Rc<dyn ByteSource>, String> {
    let index = nca
        .romfs_section_index()
        .ok_or_else(|| "NCA: no RomFS in this archive".to_owned())?;
    Ok(Rc::new(nca.romfs_source(src, keys, index)?))
}

/// A container's files, its NCAs whose headers parse (bundled title keys loaded into `keys`),
/// and the source over it.
struct Opened<S> {
    src: S,
    files: Vec<Pfs0File>,
    ncas: Vec<(usize, Nca)>,
}

impl<S: ByteSource + Clone> Opened<S> {
    fn read(src: S, keys: &mut KeySet) -> Result<Opened<S>, String> {
        let files = switch_formats::xci::read_container(&src)
            .map_err(|e| e.to_string())?
            .files;
        let ncas = switch_formats::nca::parse_ncas(&files, &src, keys);
        for (_, nca) in &ncas {
            let _ = switch_formats::ticket::load_bundled_title_key(keys, nca, &files, &src);
        }
        Ok(Opened { src, files, ncas })
    }

    /// File `index` and the window it is read through.
    fn part(&self, index: usize, nca: &Nca) -> Option<(Nca, Window<S>)> {
        let f = &self.files[index];
        let window = Window::new(self.src.clone(), f.offset, f.size, &f.name).ok()?;
        Some((nca.clone(), window))
    }

    /// The Program NCA and the window it is read through.
    fn program(&self) -> Option<(Nca, Window<S>)> {
        let (index, nca) = self
            .ncas
            .iter()
            .find(|(_, nca)| nca.content_type == ContentType::Program)?;
        self.part(*index, nca)
    }

    /// Each add-on content Data NCA, by content id.
    fn add_on_content(&self) -> Vec<(u64, Window<S>)> {
        self.ncas
            .iter()
            .filter(|(_, nca)| {
                matches!(
                    nca.content_type,
                    ContentType::Data | ContentType::PublicData
                ) && is_add_on_content_id(nca.title_id)
            })
            .filter_map(|(index, nca)| Some((nca.title_id, self.part(*index, nca)?.1)))
            .collect()
    }
}

/// The game in `base`, with `update` and the add-on content in `dlc`, as the Home Menu starts
/// it. Fails with the reason it cannot be started.
pub(crate) fn install_game<S: ByteSource + Clone + 'static>(
    keys: &KeySet,
    cpu: &mut Cpu,
    base: S,
    update: Option<S>,
    dlc: &[S],
) -> Result<Installed, String> {
    let mut keys = keys.clone();
    let base = Opened::read(base, &mut keys)?;
    let program = base
        .program()
        .filter(|(nca, _)| !nca.is_update())
        .ok_or("holds no game program (or its header couldn't be decrypted; load prod.keys)")?;
    let manual = switch_formats::nca::find_html_document(&base.ncas, &base.files, &base.src, &keys)
        .and_then(|(index, nca)| base.part(*index, nca));
    let nacp = read_control(&base.files, &base.ncas, &base.src, &keys).map(|control| control.nacp);
    let update = match update {
        Some(src) => Opened::read(src, &mut keys)?.program(),
        None => None,
    };
    let mut add_on_content = Vec::new();
    for src in dlc {
        add_on_content.extend(Opened::read(src.clone(), &mut keys)?.add_on_content());
    }
    let parts = GameParts {
        program,
        update,
        dlc: add_on_content,
        manual,
        nacp,
    };
    assemble(&keys, cpu, parts)
}

/// Register a blob as a host file, read by range for as long as the game is installed.
#[cfg(target_arch = "wasm32")]
fn host_source(blob: &web_sys::Blob) -> HostSource {
    HostSource {
        file: crate::hostfiles::add(blob),
        len: blob.size() as u64,
    }
}

/// Install the folder game in `file`, with its `update` and `dlc` files, so the Home Menu can
/// start it; it replaces an earlier install of the same title. Returns its title id in hex, or
/// fails with the reason.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_install_game(
    file: &web_sys::Blob,
    update: Option<web_sys::Blob>,
    dlc: Vec<web_sys::Blob>,
) -> Result<String, String> {
    let s = session();
    let base = host_source(file);
    let update = update.as_ref().map(host_source);
    let dlc: Vec<HostSource> = dlc.iter().map(host_source).collect();
    let held: Vec<u32> = std::iter::once(base)
        .chain(update)
        .chain(dlc.iter().copied())
        .map(|src| src.file)
        .collect();
    match install_game(&s.keys, &mut s.cpu, base, update, &dlc) {
        Ok(installed) => {
            let program_id = installed.nca.program_id;
            forget_game(s, program_id);
            s.cpu.install_program(installed);
            s.installed_games.insert(program_id, held);
            Ok(format!("{program_id:016x}"))
        }
        Err(e) => {
            for file in held {
                crate::hostfiles::forget(file);
            }
            Err(e)
        }
    }
}

/// Take back the folder game `title_id` (hex) installed, as when it leaves the folder.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_uninstall_game(title_id: &str) {
    if let Ok(program_id) = u64::from_str_radix(title_id, 16) {
        forget_game(session(), program_id);
    }
}

/// Uninstall a folder game and drop its host files.
#[cfg(target_arch = "wasm32")]
fn forget_game(s: &mut crate::Session, program_id: u64) {
    if let Some(files) = s.installed_games.remove(&program_id) {
        s.cpu.uninstall_program(program_id);
        for file in files {
            crate::hostfiles::forget(file);
        }
    }
}

/// The game the Home Menu started, in hex, while it runs; empty while only the booted title
/// does.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_started_game() -> String {
    session()
        .cpu
        .running_application()
        .map_or_else(String::new, |id| format!("{id:016x}"))
}

/// Game `title_id`'s (hex) details as `switch_peek_title` gives a game's, from the control data
/// its peek registered, or `{}` when there is none.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_game_details(title_id: &str) -> String {
    match game_control(title_id) {
        Some(control) => crate::container::title_details("game", title_id, &control),
        None => "{}".to_owned(),
    }
}

/// Game `title_id`'s (hex) icon, or empty.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_game_icon(title_id: &str) -> Vec<u8> {
    game_control(title_id).map_or_else(Vec::new, |control| control.icon)
}

#[cfg(target_arch = "wasm32")]
fn game_control(title_id: &str) -> Option<switch_core::control::Control> {
    let id = u64::from_str_radix(title_id, 16).ok()?;
    session().cpu.application_control(id)
}
