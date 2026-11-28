//! Sparse NCA sections: a [`crate::bucket`] tree maps ranges to kept bytes
//! (storage 0) or holes (storage 1). `SparseInfo` (FS header 0x148) adds the body's
//! physical offset (0x20) and the table's own counter generation (0x28). The layer
//! sits under AES-CTR, which counts from the reassembled offset, so holes decrypt
//! to keystream.

use crate::bucket;
use crate::nca::{BktrTable, BKTR_MAGIC};
use crate::source::{ByteSource, SliceSource};

/// The range was kept, at `phys` in the stored body.
pub(crate) const STORAGE_DATA: u32 = 0;
/// The range is a hole.
pub(crate) const STORAGE_HOLE: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    virt: u64,
    phys: u64,
    storage: u32,
}

impl bucket::Entry for Entry {
    const NODE_SIZE: u64 = 0x4000;
    /// `s64 virt, s64 phys, s32 storage index`, unpadded.
    const SIZE: u64 = 0x14;

    fn parse(raw: &[u8]) -> Entry {
        Entry {
            virt: crate::nsp::read_u64(raw, 0),
            phys: crate::nsp::read_u64(raw, 8),
            storage: crate::nsp::read_u32(raw, 0x10),
        }
    }

    fn virt(&self) -> u64 {
        self.virt
    }
}

#[derive(Debug, Clone)]
pub struct SparseTable {
    entries: Vec<Entry>,
    /// Size of the stored body, which every entry must point inside.
    body_len: u64,
}

impl SparseTable {
    /// Parse the table. `meta` is already decrypted by the caller, since it uses its
    /// own counter ([`crate::nca::FsHeader::sparse_counter`]).
    pub fn parse(meta: &[u8], table: BktrTable, body_len: u64) -> Result<SparseTable, String> {
        if table.magic != BKTR_MAGIC {
            return Err(crate::error::nca(format!(
                "sparse table has magic {:#010x}, not BKTR",
                table.magic
            )));
        }
        let (entries, _) = bucket::read::<Entry, _>(&SliceSource(meta), table.entries, "sparse")?;
        let sparse = SparseTable { entries, body_len };
        sparse.validate()?;
        Ok(sparse)
    }

    /// Check every entry once, so reads don't have to.
    fn validate(&self) -> Result<(), String> {
        for (i, entry) in self.entries.iter().enumerate() {
            match entry.storage {
                STORAGE_HOLE => continue,
                STORAGE_DATA => {}
                other => {
                    return Err(crate::error::nca(format!(
                    "sparse entry {i} names storage {other}, which is neither the body nor a hole"
                )))
                }
            }
            if entry.phys > self.body_len {
                return Err(crate::error::out_of_range(
                    format!("sparse entry {i}"),
                    entry.phys,
                    entry.phys,
                    self.body_len,
                ));
            }
        }
        Ok(())
    }

    /// Read still-encrypted bytes of the reassembled section at `offset`. `len` is
    /// the declared section size.
    pub fn read_raw<S: ByteSource>(
        &self,
        body: &S,
        len: u64,
        offset: u64,
        out: &mut [u8],
    ) -> Result<usize, String> {
        if offset >= len {
            return Ok(0);
        }
        let want = ((out.len() as u64).min(len - offset)) as usize;
        let mut done = 0;
        while done < want {
            let at = offset + done as u64;
            let index = bucket::index_of(&self.entries, at);
            let entry = self.entries[index];
            let next = self.entries.get(index + 1).map_or(len, |e| e.virt);
            if next <= at {
                break;
            }
            let take = (want - done).min((next - at) as usize);
            let into = &mut out[done..done + take];
            if entry.storage == STORAGE_HOLE {
                into.fill(0);
            } else {
                let got = body.read_at(entry.phys + (at - entry.virt), into)?;
                if got < take {
                    return Ok(done + got);
                }
            }
            done += take;
        }
        Ok(done)
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::bucket::Entry as _;

    /// Lay out a sparse table over `(virtual, physical, storage)` triples.
    pub(crate) fn write_table(entries: &[(u64, u64, u32)], end: u64) -> Vec<u8> {
        let rows: Vec<Vec<u8>> = entries
            .iter()
            .map(|&(virt, phys, storage)| {
                let mut row = vec![0u8; Entry::SIZE as usize];
                row[..8].copy_from_slice(&virt.to_le_bytes());
                row[8..16].copy_from_slice(&phys.to_le_bytes());
                row[0x10..0x14].copy_from_slice(&storage.to_le_bytes());
                row
            })
            .collect();
        crate::bucket::testing::write_table::<Entry>(&rows, end)
    }

    pub(crate) enum Range {
        Data(Vec<u8>),
        Hole(usize),
    }

    /// Build a stored body (kept bytes then table); returns the body, the
    /// reassembled section and the `SparseInfo` header.
    pub(crate) fn build(ranges: &[Range]) -> (Vec<u8>, Vec<u8>, BktrTable) {
        let mut body = Vec::new();
        let mut whole = Vec::new();
        let mut entries: Vec<(u64, u64, u32)> = Vec::new();
        for range in ranges {
            let virt = whole.len() as u64;
            let (storage, phys) = match range {
                Range::Data(bytes) => {
                    let phys = body.len() as u64;
                    body.extend_from_slice(bytes);
                    whole.extend_from_slice(bytes);
                    (STORAGE_DATA, phys)
                }
                Range::Hole(len) => {
                    whole.resize(whole.len() + len, 0);
                    (STORAGE_HOLE, 0)
                }
            };
            entries.push((virt, phys, storage));
        }
        // The table follows the kept bytes (`GetPhysicalSize`).
        let table_offset = body.len() as u64;
        let meta = write_table(&entries, whole.len() as u64);
        body.extend_from_slice(&meta);
        let table = BktrTable {
            offset: table_offset,
            size: meta.len() as u64,
            magic: BKTR_MAGIC,
            entries: entries.len() as u32,
        };
        (body, whole, table)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{build, Range};
    use super::*;

    fn sample() -> (Vec<u8>, Vec<u8>, BktrTable, SparseTable) {
        let (body, whole, table) = build(&[
            Range::Data((0..0x40u8).collect()),
            Range::Hole(0x100),
            Range::Data((0..0x80u8).map(|b| b ^ 0x33).collect()),
            Range::Hole(0x20),
        ]);
        let meta = body[table.offset as usize..].to_vec();
        let sparse = SparseTable::parse(&meta, table, table.offset).expect("parse");
        (body, whole, table, sparse)
    }

    #[test]
    fn puts_the_holes_back_where_the_table_says() {
        let (body, whole, table, sparse) = sample();
        let len = whole.len() as u64;
        let stored = crate::source::SliceSource(&body[..table.offset as usize]);

        let mut all = vec![0xAAu8; whole.len()];
        assert_eq!(
            sparse.read_raw(&stored, len, 0, &mut all).unwrap(),
            whole.len()
        );
        assert_eq!(all, whole);

        for &(offset, size) in &[
            (0u64, 1usize),
            (0x3f, 2),    // the last kept byte and the first of the hole
            (0x80, 0x40), // inside the hole
            (0x13f, 4),   // out of the hole and into the next kept range
            (0x140, 0x80),
            (0x1bf, 2), // into the trailing hole
            (0x10, 0x1d0),
        ] {
            let mut out = vec![0xAAu8; size];
            assert_eq!(
                sparse.read_raw(&stored, len, offset, &mut out).unwrap(),
                size,
                "short read at {offset:#x}+{size:#x}"
            );
            assert_eq!(
                out,
                &whole[offset as usize..offset as usize + size],
                "wrong bytes at {offset:#x}+{size:#x}"
            );
        }
    }

    /// Reads are bounded by the declared size, not the body.
    #[test]
    fn the_section_is_longer_than_the_body_that_stores_it() {
        let (body, whole, table, sparse) = sample();
        assert!(table.offset < whole.len() as u64, "body is the smaller one");
        let stored = crate::source::SliceSource(&body[..table.offset as usize]);
        let len = whole.len() as u64;

        let mut out = vec![0u8; 0x40];
        assert_eq!(
            sparse.read_raw(&stored, len, len - 0x10, &mut out).unwrap(),
            0x10
        );
        assert_eq!(sparse.read_raw(&stored, len, len, &mut out).unwrap(), 0);
    }

    #[test]
    fn rejects_a_table_that_is_not_one() {
        let (body, _, table, _) = sample();
        let meta = body[table.offset as usize..].to_vec();

        let mut wrong = table;
        wrong.magic = 0;
        assert!(matches!(
            SparseTable::parse(&meta, wrong, table.offset),
            Err(e) if e.starts_with("NCA: ")
        ));

        let mut bad = meta.clone();
        let set = bucket::node_storage_size::<Entry>(table.entries) as usize;
        bad[set + bucket::NODE_HEADER_SIZE as usize + 0x10] = 2;
        assert!(matches!(
            SparseTable::parse(&bad, table, table.offset),
            Err(e) if e.starts_with("NCA: ")
        ));

        let mut past = meta.clone();
        let at = set + bucket::NODE_HEADER_SIZE as usize;
        past[at + 8..at + 16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            SparseTable::parse(&past, table, table.offset),
            Err(e) if e.contains("bytes available")
        ));
    }
}
