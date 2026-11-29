//! Prints a title's NACP control data and icon from an `.nsp`, `.xci` or Control `.nca`.
//!
//! Usage: cargo run -p switch-core --example title_info -- <container> --keys <prod.keys> [--icon <out.jpg>]
mod common;

use clap::Parser;
use switch_core::source::FileSource;
use switch_formats::source::ByteSource;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    target: common::Target,
    /// Write the icon here.
    #[arg(long, value_name = "OUT")]
    icon: Option<String>,
}

fn main() {
    let cli = Cli::parse();
    let container = &cli.target.target;
    let mut keys = cli.target.keys();
    if let Ok(src) = FileSource::open(container) {
        println!("{container}: {} bytes", src.len());
    }

    let control = match common::open_control(container, &mut keys) {
        Ok(control) => control,
        Err(e) => {
            println!("control data unavailable: {e}");
            std::process::exit(1);
        }
    };
    let nacp = &control.nacp;

    println!("title id:       {:016x}", control.title_id);
    println!("name:           {}", control.name);
    println!("publisher:      {}", control.publisher);
    println!("version:        {}", nacp.display_version);
    println!("language shown: {}", control.language);
    println!(
        "localized:      {}",
        nacp.titles
            .iter()
            .map(|t| t.language)
            .collect::<Vec<_>>()
            .join(", ")
    );
    if !nacp.ratings.is_empty() {
        println!(
            "age rating:     {}",
            nacp.ratings
                .iter()
                .map(|r| format!("{} {}", r.organisation, r.age))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!("demo:           {}", nacp.is_demo);
    println!("user account:   {}", nacp.startup_user_account.name());
    println!("screenshots:    {}", nacp.screenshot.name());
    println!("video capture:  {}", nacp.video_capture.name());
    println!(
        "save data:      user {} (+{} journal), device {} (+{} journal), bcat {}",
        nacp.user_account_save_data_size,
        nacp.user_account_save_data_journal_size,
        nacp.device_save_data_size,
        nacp.device_save_data_journal_size,
        nacp.bcat_delivery_cache_storage_size
    );
    if nacp.add_on_content_base_id != 0 {
        println!("dlc base id:    {:016x}", nacp.add_on_content_base_id);
    }
    if nacp.save_data_owner_id != 0 {
        println!("save owner id:  {:016x}", nacp.save_data_owner_id);
    }
    if !nacp.application_error_code_category.is_empty() {
        println!("error codes:    {}", nacp.application_error_code_category);
    }
    if !nacp.isbn.is_empty() {
        println!("isbn:           {}", nacp.isbn);
    }
    println!(
        "icon:           {} bytes, {}",
        control.icon.len(),
        control.icon_mime()
    );

    if let Some(path) = &cli.icon {
        if control.icon.is_empty() {
            println!("no icon to write");
        } else {
            std::fs::write(path, &control.icon).expect("write icon");
            println!("wrote {path}");
        }
    }
}
