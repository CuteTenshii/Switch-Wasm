//! Time zones as the browser knows them: their names, and their offsets from UTC.

#[cfg(target_arch = "wasm32")]
use js_sys::{Array, Date, Function, Intl, Object, Reflect};
#[cfg(target_arch = "wasm32")]
use std::collections::HashMap;
#[cfg(target_arch = "wasm32")]
use switch_core::cpu::ZoneOffsets;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::{JsCast, JsValue};

/// Each zone's offset at a POSIX time, through one formatter per zone, made on first use.
#[cfg(target_arch = "wasm32")]
pub(crate) fn offsets() -> ZoneOffsets {
    // `None` for a zone the browser does not know.
    let mut formats: HashMap<String, Option<Intl::DateTimeFormat>> = HashMap::new();
    Box::new(move |zone, posix| {
        let format = formats
            .entry(zone.to_owned())
            .or_insert_with(|| formatter(zone))
            .as_ref()?;
        let at = Date::new(&JsValue::from_f64(posix as f64 * 1000.0));
        gmt_offset(&zone_name_part(format, &at)?)
    })
}

/// The zones the browser knows, for System Settings to list.
#[cfg(target_arch = "wasm32")]
pub(crate) fn names() -> Vec<String> {
    let mut names: Vec<String> = Intl::supported_values_of(Intl::SupportedValuesKey::TimeZone)
        .iter()
        .map(String::from)
        .collect();
    // Browsers list only canonical zones, and some leave UTC out.
    if !names.iter().any(|name| name == "UTC") {
        names.push("UTC".to_owned());
    }
    names
}

/// A formatter whose zone name is the offset, such as `GMT+05:30`; `None` for a zone the
/// browser does not know, where the constructor throws.
#[cfg(target_arch = "wasm32")]
fn formatter(zone: &str) -> Option<Intl::DateTimeFormat> {
    let options = Object::new();
    Reflect::set(&options, &"timeZone".into(), &zone.into()).ok()?;
    Reflect::set(&options, &"timeZoneName".into(), &"longOffset".into()).ok()?;
    let intl = Reflect::get(&js_sys::global(), &"Intl".into()).ok()?;
    let class: Function = Reflect::get(&intl, &"DateTimeFormat".into())
        .ok()?
        .dyn_into()
        .ok()?;
    let args = Array::of2(&JsValue::from_str("en-US"), &options);
    Reflect::construct(&class, &args)
        .ok()
        .map(JsCast::unchecked_into)
}

#[cfg(target_arch = "wasm32")]
fn zone_name_part(format: &Intl::DateTimeFormat, at: &Date) -> Option<String> {
    format.format_to_parts(at).iter().find_map(|part| {
        let kind = Reflect::get(&part, &"type".into()).ok()?;
        (kind.as_string()? == "timeZoneName")
            .then(|| Reflect::get(&part, &"value".into()).ok()?.as_string())
            .flatten()
    })
}

/// Seconds east of UTC from a `longOffset` zone name: `GMT`, `GMT+05:30`, `GMT-03:00`, or
/// with seconds for an old local mean time, `GMT+00:19:32`.
#[cfg(any(target_arch = "wasm32", test))]
fn gmt_offset(name: &str) -> Option<i32> {
    let rest = name.strip_prefix("GMT")?;
    if rest.is_empty() {
        return Some(0);
    }
    let sign = match rest.as_bytes()[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let mut seconds = 0;
    let mut fields = 0;
    for (field, scale) in rest[1..].split(':').zip([3600, 60, 1]) {
        if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        seconds += field.parse::<i32>().ok()? * scale;
        fields += 1;
    }
    (fields == rest[1..].split(':').count()).then_some(sign * seconds)
}

#[cfg(test)]
mod tests {
    use super::gmt_offset;

    #[test]
    fn long_offset_names_read_as_seconds_east_of_utc() {
        assert_eq!(gmt_offset("GMT"), Some(0));
        assert_eq!(gmt_offset("GMT+05:30"), Some(5 * 3600 + 30 * 60));
        assert_eq!(gmt_offset("GMT-03:00"), Some(-3 * 3600));
        assert_eq!(gmt_offset("GMT+14:00"), Some(14 * 3600));
        assert_eq!(gmt_offset("GMT+00:19:32"), Some(19 * 60 + 32));
        assert_eq!(gmt_offset("GMT-9"), Some(-9 * 3600));
    }

    #[test]
    fn names_that_are_not_an_offset_are_refused() {
        for name in [
            "",
            "UTC",
            "GMT+",
            "GMT+5:",
            "GMT*05:00",
            "GMT+05:30:00:00",
            "GMT+a",
        ] {
            assert_eq!(gmt_offset(name), None, "{name:?}");
        }
    }
}
