//! Motion, battery and colours from a Joy-Con or Pro Controller, read over WebHID beside the core.

// Only the wasm build reads the device; host builds compile the parsing for its tests.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

use switch_core::cpu::{color4u8, Cpu, HostController, HostPad, PadColors};

/// Nintendo's vendor id, and the product ids of the controllers with an IMU.
pub(crate) const VENDOR: u16 = 0x057e;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Left,
    Right,
    Pro,
}

impl Kind {
    fn from_product(id: u16) -> Option<Self> {
        match id {
            0x2006 => Some(Self::Left),
            0x2007 => Some(Self::Right),
            0x2009 => Some(Self::Pro),
            _ => None,
        }
    }

    fn host_pad(self) -> HostPad {
        match self {
            Self::Left => HostPad::JoyLeft,
            Self::Right => HostPad::JoyRight,
            Self::Pro => HostPad::Full,
        }
    }

    /// Signs that bring each kind's sensor into one frame.
    fn signs(self) -> ([f32; 3], [f32; 3]) {
        match self {
            Self::Left => ([1.0, -1.0, -1.0], [-1.0, 1.0, 1.0]),
            Self::Right => ([-1.0, -1.0, 1.0], [1.0, 1.0, -1.0]),
            Self::Pro => ([1.0, -1.0, -1.0], [-1.0, 1.0, 1.0]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Axis {
    offset: f32,
    scale: f32,
}

/// The sensor's offsets and scales, in the report's axis order.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Calibration {
    accel: [Axis; 3],
    gyro: [Axis; 3],
}

impl Default for Calibration {
    fn default() -> Self {
        let axis = |scale| Axis { offset: 0.0, scale };
        Self {
            accel: [axis(16384.0); 3],
            gyro: [axis(15335.0); 3],
        }
    }
}

impl Calibration {
    /// The 0x18 bytes at SPI `0x6020` or `0x8028`: accelerometer offsets and scales, then the
    /// gyroscope's, each three `i16`. An axis whose scale equals its offset keeps the default.
    fn from_spi(raw: &[u8]) -> Self {
        let mut cal = Self::default();
        if raw.len() < 0x18 {
            return cal;
        }
        let word = |i: usize| f32::from(i16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
        for (first, axes) in [(0, &mut cal.accel), (6, &mut cal.gyro)] {
            for (i, axis) in axes.iter_mut().enumerate() {
                let (offset, scale) = (word(first + i), word(first + 3 + i));
                if scale != offset {
                    *axis = Axis { offset, scale };
                }
            }
        }
        cal
    }
}

/// Where the IMU samples start in a `0x30` report (the report id excluded), and their size.
const IMU: usize = 12;
const IMU_SAMPLES: usize = 3;
const SAMPLE_BYTES: usize = 12;

/// The byte of a `0x30` report (the report id excluded) holding the battery level, 0 to 8 in
/// steps of 2, in its high nibble with charging in that nibble's low bit, and in its low bit
/// whether the controller is on USB power.
const BATTERY: usize = 1;

/// The twelve bytes at SPI `0x6050`: body, buttons, left grip and right grip, each RGB.
fn colors(raw: &[u8]) -> Option<PadColors> {
    let rgb = |at: usize| Some(color4u8(raw.get(at..at + 3)?.try_into().ok()?));
    Some(PadColors {
        body: rgb(0)?,
        buttons: rgb(3)?,
        grips: (rgb(6)?, rgb(9)?),
    })
}

/// The controller as a report describes it.
fn controller(report: &[u8], kind: Kind, colors: Option<PadColors>) -> Option<HostController> {
    let byte = *report.get(BATTERY)?;
    let level = byte >> 4;
    Some(HostController {
        pad: kind.host_pad(),
        colors,
        battery: u32::from(level >> 1).min(4),
        charging: level & 1 != 0,
        powered: byte & 1 != 0,
    })
}

/// One IMU sample: acceleration in G, angular velocity in revolutions per second.
type Reading = ([f32; 3], [f32; 3]);

/// The three samples of a report, oldest first and 5 ms apart. The report's x and y axes are
/// swapped.
fn samples(report: &[u8], kind: Kind, cal: &Calibration) -> Option<[Reading; IMU_SAMPLES]> {
    if report.len() < IMU + IMU_SAMPLES * SAMPLE_BYTES {
        return None;
    }
    let (accel_signs, gyro_signs) = kind.signs();
    Some(std::array::from_fn(|s| {
        let at = IMU + s * SAMPLE_BYTES;
        let raw = |i: usize| {
            f32::from(i16::from_le_bytes([
                report[at + i * 2],
                report[at + i * 2 + 1],
            ]))
        };
        let mut accel = [0.0; 3];
        let mut gyro = [0.0; 3];
        for (i, axis) in [1, 0, 2].into_iter().enumerate() {
            let a = cal.accel[axis];
            let g = cal.gyro[axis];
            accel[i] = raw(axis) / (a.scale - a.offset) * 4.0 * accel_signs[i];
            gyro[i] =
                (raw(3 + axis) - g.offset) * (936.0 / (g.scale - g.offset)) / 360.0 * gyro_signs[i];
        }
        (accel, gyro)
    }))
}

/// Hand the core a report's samples, or the loss of the controller.
pub(crate) fn publish(cpu: &mut Cpu, readings: Option<&[Reading]>) {
    match readings {
        Some(readings) => {
            for &(accel, gyro) in readings {
                cpu.push_motion_sample(accel, gyro);
            }
        }
        None => {
            cpu.disconnect_motion();
            cpu.set_host_controller(None);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod device;

#[cfg(test)]
mod tests {
    use super::*;

    fn report(samples: [[i16; 6]; 3]) -> Vec<u8> {
        let mut out = vec![0u8; IMU];
        for sample in samples {
            out.extend(sample.iter().flat_map(|v| v.to_le_bytes()));
        }
        out
    }

    #[test]
    fn a_report_at_rest_reads_one_g() {
        // A left Joy-Con lying flat reports gravity on its z axis.
        let at_rest = [0, 0, 4096, 0, 0, 0];
        let [(accel, gyro), ..] =
            samples(&report([at_rest; 3]), Kind::Left, &Calibration::default()).unwrap();
        assert_eq!(accel, [0.0, 0.0, -1.0]);
        assert_eq!(gyro, [0.0; 3]);
    }

    #[test]
    fn each_sample_of_a_report_is_kept_in_order() {
        let tilt = |z: i16| [0, 0, z, 0, 0, 0];
        let read = samples(
            &report([tilt(1024), tilt(2048), tilt(4096)]),
            Kind::Left,
            &Calibration::default(),
        )
        .unwrap();
        assert_eq!(read.map(|(accel, _)| accel[2]), [-0.25, -0.5, -1.0]);
    }

    #[test]
    fn x_and_y_swap_and_each_kind_flips_its_own_axes() {
        let moving = [100, 200, 300, 400, 500, 600];
        let accel_of =
            |kind| samples(&report([moving; 3]), kind, &Calibration::default()).unwrap()[0].0;
        let g = 4.0 / 16384.0;
        assert_eq!(accel_of(Kind::Left), [200.0 * g, -100.0 * g, -300.0 * g]);
        assert_eq!(accel_of(Kind::Right), [-200.0 * g, -100.0 * g, 300.0 * g]);
    }

    #[test]
    fn the_gyro_is_scaled_to_revolutions_per_second() {
        let mut cal = Calibration::default();
        cal.gyro[2] = Axis {
            offset: 100.0,
            scale: 13471.0,
        };
        let gyro_of =
            |z: i16| samples(&report([[0, 0, 0, 0, 0, z]; 3]), Kind::Left, &cal).unwrap()[0].1;
        // The scale reads 936 degrees per second over the offset: 2.6 turns.
        assert!(
            (gyro_of(13471)[2] - 2.6).abs() < 1e-5,
            "{:?}",
            gyro_of(13471)
        );
        assert_eq!(gyro_of(100), [0.0; 3]);
    }

    #[test]
    fn a_short_report_is_no_sample() {
        assert!(samples(&[0; 30], Kind::Pro, &Calibration::default()).is_none());
    }

    #[test]
    fn calibration_comes_from_the_spi_words_and_a_blank_axis_keeps_the_default() {
        let mut raw = [0u8; 0x18];
        raw[0..2].copy_from_slice(&(-8i16).to_le_bytes()); // accel x offset
        raw[6..8].copy_from_slice(&(16000i16).to_le_bytes()); // accel x scale
        let cal = Calibration::from_spi(&raw);
        assert_eq!(
            cal.accel[0],
            Axis {
                offset: -8.0,
                scale: 16000.0
            }
        );
        assert_eq!(cal.accel[1], Calibration::default().accel[1]);
        assert_eq!(cal.gyro, Calibration::default().gyro);
    }

    #[test]
    fn the_battery_byte_gives_level_charging_and_power() {
        let read = |byte: u8| {
            let c = controller(&[0, byte], Kind::Pro, None).unwrap();
            (c.battery, c.charging, c.powered)
        };
        assert_eq!(read(0x8e), (4, false, false));
        assert_eq!(read(0x41), (2, false, true));
        assert_eq!(read(0x39), (1, true, true));
        assert_eq!(read(0x00), (0, false, false));
    }

    #[test]
    fn colours_are_body_buttons_then_grips_as_opaque_rgba() {
        let raw = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        assert_eq!(
            colors(&raw),
            Some(PadColors {
                body: 0xff03_0201,
                buttons: 0xff06_0504,
                grips: (0xff09_0807, 0xff0c_0b0a),
            })
        );
        assert_eq!(colors(&raw[..11]), None);
    }

    #[test]
    fn only_controllers_with_an_imu_are_recognised() {
        assert_eq!(Kind::from_product(0x2006), Some(Kind::Left));
        assert_eq!(Kind::from_product(0x2007), Some(Kind::Right));
        assert_eq!(Kind::from_product(0x2009), Some(Kind::Pro));
        assert_eq!(Kind::from_product(0x200e), None);
    }
}
