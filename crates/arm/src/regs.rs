//! The register file's slot layout and the condition-code table.

/// Meaningful register slots: X0..=X30, then the zero register's discard slot and SP,
/// so register 31's meaning is an index chosen at decode time.
pub const REG_SLOTS: usize = 34;

/// Slots allocated: the full `u8` range, so indexing by a slot byte needs no bounds check.
pub const REG_FILE: usize = 256;
const _: () = assert!(REG_FILE == u8::MAX as usize + 1 && REG_FILE >= REG_SLOTS);

/// Reads of `XZR`; never written.
const ZR_SLOT: usize = 31;
/// The read path indexes with the encoding's 5-bit field, so this must be 31.
const _: () = assert!(ZR_SLOT == 31);
/// Writes to `XZR` land here.
pub const ZR_DISCARD: usize = 32;

/// Exposed for difftest harnesses, which must skip it: its contents are not guest state.
pub const DISCARD_SLOT: usize = ZR_DISCARD;
pub const SP_SLOT: usize = 33;

/// Per condition code, a 16-bit mask with bit `nzcv` set when the code holds.
/// Branchless evaluation of `B.cond`.
pub const CONDITION_MASKS: [u16; 16] = condition_masks();

const fn condition_masks() -> [u16; 16] {
    let mut table = [0u16; 16];
    let mut cond = 0usize;
    while cond < 16 {
        let mut nzcv = 0usize;
        while nzcv < 16 {
            let n = (nzcv >> 3) & 1;
            let z = (nzcv >> 2) & 1;
            let c = (nzcv >> 1) & 1;
            let v = nzcv & 1;
            let holds = match cond {
                0x0 => z == 1,           // EQ
                0x1 => z == 0,           // NE
                0x2 => c == 1,           // CS
                0x3 => c == 0,           // CC
                0x4 => n == 1,           // MI
                0x5 => n == 0,           // PL
                0x6 => v == 1,           // VS
                0x7 => v == 0,           // VC
                0x8 => c == 1 && z == 0, // HI
                0x9 => c == 0 || z == 1, // LS
                0xA => n == v,           // GE
                0xB => n != v,           // LT
                0xC => z == 0 && n == v, // GT
                0xD => z == 1 || n != v, // LE
                _ => true,               // AL / NV
            };
            if holds {
                table[cond] |= 1 << nzcv;
            }
            nzcv += 1;
        }
        cond += 1;
    }
    table
}

/// The slot a register number names when 31 means SP.
#[inline(always)]
pub fn x_slot(idx: u8) -> u8 {
    let idx = idx & 0x1F;
    idx + (SP_SLOT as u8 - 31) * u8::from(idx == 31)
}

/// The slot a register number names when 31 means `XZR` and is written.
#[inline(always)]
pub fn zr_write_slot(idx: u8) -> u8 {
    let idx = idx & 0x1F;
    idx + (ZR_DISCARD as u8 - 31) * u8::from(idx == 31)
}

/// All ones at the operation's width: 64 bits when `sf` is set, else 32.
#[inline(always)]
pub fn mask(sf: bool) -> u64 {
    if sf {
        u64::MAX
    } else {
        u32::MAX as u64
    }
}
