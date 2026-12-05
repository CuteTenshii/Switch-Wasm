//! Firmware NCAs from the NAND.

use switch_core::json;
use switch_formats::nca::Nca;
use wasm_bindgen::prelude::wasm_bindgen;

use crate::session;
use crate::HostSource;

/// Identify a firmware NCA from its header as `{ id, kind }` JSON, where `kind` is 0 for a
/// program, 1 for a data archive and 2 for anything else; empty when it cannot be read.
#[wasm_bindgen]
pub fn switch_nand_identify(content: &web_sys::Blob) -> String {
    let s = session();
    let src = HostSource {
        file: crate::hostfiles::add(content),
        len: content.size() as u64,
    };
    let nca = match Nca::parse_source(&src, Some(&s.keys)) {
        Ok(nca) => nca,
        Err(e) => {
            s.last_error = e.to_string();
            return String::new();
        }
    };
    use switch_formats::nca::ContentType;
    let kind = match nca.content_type {
        ContentType::Program => 0,
        ContentType::Data | ContentType::PublicData => 1,
        _ => 2,
    };
    s.last_error.clear();
    json::object(|o| {
        o.field("id", format!("{:016x}", nca.title_id))
            .field("kind", kind);
    })
}

/// Boot a Program NCA from the NAND (an applet), read by range from the browser's copy
/// rather than copied into linear memory. Returns the entry address, or fails with the reason.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn switch_nand_launch(content: &web_sys::Blob) -> Result<f64, String> {
    use crate::games::GameParts;
    let s = session();
    let src = HostSource {
        file: crate::hostfiles::add(content),
        len: content.size() as u64,
    };
    let nca =
        switch_formats::nca::Nca::parse_source(&src, Some(&s.keys)).map_err(|e| e.to_string())?;
    let parts = GameParts {
        program: (nca, src),
        update: None,
        dlc: Vec::new(),
        manual: None,
        nacp: None,
    };
    let booted = crate::boot::boot_game(&s.keys, &mut s.cpu, parts)?;
    s.needs_firmware = !booted.missing.is_empty();
    Ok(booted.entry as f64)
}
