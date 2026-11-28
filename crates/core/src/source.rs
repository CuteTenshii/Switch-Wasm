//! [`switch_formats::source`], plus [`FileSource`] for reading containers off the host's disk.

pub use switch_formats::source::*;

/// A source over a file on disk, reading only the requested ranges.
#[derive(Debug)]
pub struct FileSource {
    file: std::cell::RefCell<std::fs::File>,
    len: u64,
}

impl FileSource {
    pub fn open(path: impl AsRef<std::path::Path>) -> std::io::Result<FileSource> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        Ok(FileSource {
            file: std::cell::RefCell::new(file),
            len,
        })
    }
}

impl ByteSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<usize, String> {
        use std::io::{Read, Seek, SeekFrom};
        if offset >= self.len {
            return Ok(0);
        }
        let want = ((out.len() as u64).min(self.len - offset)) as usize;
        crate::trace!(
            crate::trace::Trace::Io,
            "[io] file read {want:#x} bytes at {offset:#x}"
        );
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| switch_formats::error::io(format!("seek to {offset:#x}: {e}")))?;
        file.read_exact(&mut out[..want]).map_err(|e| {
            switch_formats::error::io(format!("read {want} bytes at {offset:#x}: {e}"))
        })?;
        Ok(want)
    }
}
