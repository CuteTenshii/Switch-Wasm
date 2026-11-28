//! Error type shared by all parsers.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A buffer ended before a declared structure was complete.
    Truncated {
        what: String,
        expected: usize,
        got: usize,
    },
    /// A magic value did not match the expected format magic.
    BadMagic { what: String, found: u32 },
    /// The host's copy of a container file could not be read.
    Io(String),
    /// Arithmetic overflow while computing an address or extent.
    Overflow,
    /// The file is not an ELF we can load (bad class, machine, etc).
    Elf(String),
    /// The file is not an NRO we can load.
    Nro(String),
    /// An NCA body couldn't be decrypted or extracted.
    Nca(String),
    /// The file is not an NSO we can load.
    Nso(String),
    /// A RomFS image couldn't be walked.
    RomFs(String),
    /// A CPU fault (bad memory access, invalid state, unreachable).
    Cpu(String),
    /// A GPU fault: an unmapped address, a malformed command stream, or an
    /// unimplemented class or format.
    Gpu(String),
    /// A container failed to parse or read; the message [`switch_formats`] gave.
    Format(String),
    /// A GPU method that needs guest memory the backend has not finished putting back; the
    /// channel parks the submission to run on from that method later.
    GpuSyncPending,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Truncated {
                what,
                expected,
                got,
            } => write!(
                f,
                "{}: expected at least {} bytes, got {}",
                what, expected, got
            ),
            Error::BadMagic { what, found } => {
                write!(f, "{}: bad magic 0x{:08x}", what, found)
            }
            Error::Io(msg) => write!(f, "read failed: {}", msg),
            Error::Overflow => write!(f, "arithmetic overflow"),
            Error::Elf(msg) => write!(f, "ELF: {}", msg),
            Error::Nro(msg) => write!(f, "NRO: {}", msg),
            Error::Nca(msg) => write!(f, "NCA: {}", msg),
            Error::Nso(msg) => write!(f, "NSO: {}", msg),
            Error::RomFs(msg) => write!(f, "RomFS: {}", msg),
            Error::Cpu(msg) => write!(f, "CPU: {}", msg),
            Error::Gpu(msg) => write!(f, "GPU: {}", msg),
            Error::Format(msg) => f.write_str(msg),
            Error::GpuSyncPending => write!(f, "GPU: waiting for the backend's readbacks"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// A [`switch_formats`] failure, so `?` carries it into core code.
impl From<String> for Error {
    fn from(msg: String) -> Error {
        Error::Format(msg)
    }
}

/// A guest-memory failure under a shader, carried through it whole.
impl From<Error> for switch_shader::Error {
    fn from(error: Error) -> switch_shader::Error {
        switch_shader::Error::Host(Box::new(error))
    }
}

/// The same, boxed as the interpreter returns it per operand.
impl From<Error> for Box<switch_shader::Error> {
    fn from(error: Error) -> Box<switch_shader::Error> {
        Box::new(error.into())
    }
}

/// A carried error comes back unchanged, so a `GpuSyncPending` still parks the channel.
impl From<switch_shader::Error> for Error {
    fn from(error: switch_shader::Error) -> Error {
        match error {
            switch_shader::Error::Fault(message) => Error::Gpu(message),
            switch_shader::Error::Host(host) => match host.downcast::<Error>() {
                Ok(error) => *error,
                Err(other) => Error::Gpu(other.to_string()),
            },
        }
    }
}
