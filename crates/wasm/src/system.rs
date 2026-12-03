//! System settings: operation mode, clock, battery, and the console's name, language and region.

use wasm_bindgen::prelude::wasm_bindgen;

use switch_core::cpu::{ConsoleSettings, OperationMode};
use switch_core::gpu::renderer::{DeviceTiming, PostFilter};
use switch_core::json;

use crate::log::{push, PageLevel};
use crate::session;

/// Dock or undock the console, and say what that changes. Queues the AM messages titles react to.
#[wasm_bindgen]
pub fn switch_set_operation_mode(docked: bool) {
    let mode = if docked {
        OperationMode::Docked
    } else {
        OperationMode::Handheld
    };
    session().cpu.set_operation_mode(mode);
    let (_, height) = mode.display_size();
    let (name, rest) = match mode {
        OperationMode::Docked => ("Docked", "boost clocks, no touchscreen"),
        OperationMode::Handheld => ("Handheld", "normal clocks, touchscreen"),
    };
    push(PageLevel::Log, &format!("{name} - {height}p, {rest}."));
}

/// Draw every frame on the CPU rasterizer (or give the frames back to the device), so the two
/// can be compared on the same scene.
#[wasm_bindgen]
pub fn switch_force_software(on: bool) {
    session().cpu.nv.gpu.force_software(on);
}

/// Measure how long the device takes over each pass (`"passes"`), each draw in a pass of its
/// own (`"draws"`), or nothing (anything else), for the GPU report.
#[wasm_bindgen]
pub fn switch_set_device_timing(mode: &str) {
    let timing = match mode {
        "passes" => DeviceTiming::Passes,
        "draws" => DeviceTiming::Draws,
        _ => DeviceTiming::Off,
    };
    session().cpu.nv.gpu.set_device_timing(timing);
}

/// Filter frames on their way to the canvas: FXAA (`"fxaa"`) or nothing (anything else).
/// Without a WebGPU canvas the page paints frames itself, unfiltered.
#[wasm_bindgen]
pub fn switch_set_post_filter(name: &str) {
    let filter = match name {
        "fxaa" => PostFilter::Fxaa,
        _ => PostFilter::Off,
    };
    session().cpu.nv.gpu.set_post_filter(filter);
}

/// Set the battery level `psm` reports.
#[wasm_bindgen]
pub fn switch_set_battery(percent: u32, charging: bool) {
    session().cpu.set_battery(percent.min(100) as u8, charging);
}

/// The console's `{nickname, language, region}` as JSON. Read only after the saves are restored:
/// the first read caches the settings.
#[wasm_bindgen]
pub fn switch_console_settings_json() -> String {
    let settings = session().cpu.console_settings();
    json::object(|o| {
        o.field("nickname", settings.nickname)
            .field("language", settings.language)
            .field("region", settings.region);
    })
}

/// Store the console's name, language and region in the settings save; the page flushes it.
#[wasm_bindgen]
pub fn switch_set_console_settings(
    nickname: String,
    language: String,
    region: u32,
) -> Result<(), String> {
    session()
        .cpu
        .set_console_settings(&ConsoleSettings {
            nickname,
            language,
            region,
        })
        .map_err(str::to_owned)
}
