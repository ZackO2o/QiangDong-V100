//! Cross-platform zero-copy read-only file mapping with Linux THP (`MADV_HUGEPAGE`) support.

use qd_core::{QdError, Result};
use std::fs::File;
use std::path::Path;

pub struct MappedFile {
    ptr: *const u8,
    len: usize,
    _file: File,
    #[cfg(not(unix))]
    _owned: Vec<u8>,
}

unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

#[cfg(unix)]
mod unix_ffi {
    extern "C" {
        pub fn mmap(
            addr: *mut std::ffi::c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut std::ffi::c_void;
        pub fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
        pub fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub const MADV_WILLNEED: i32 = 3;
    pub const MADV_HUGEPAGE: i32 = 14;
    pub const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;
}

impl MappedFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Err(QdError::Format("Cannot mmap empty file".into()));
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let fd = file.as_raw_fd();
            let ptr = unsafe {
                unix_ffi::mmap(
                    std::ptr::null_mut(),
                    len,
                    unix_ffi::PROT_READ,
                    unix_ffi::MAP_PRIVATE,
                    fd,
                    0,
                )
            };
            if ptr == unix_ffi::MAP_FAILED {
                return Err(QdError::Io(std::io::Error::last_os_error()));
            }
            unsafe {
                // Advise kernel for THP (2MB pages) without blocking defrag
                unix_ffi::madvise(ptr, len, unix_ffi::MADV_HUGEPAGE);
            }
            Ok(Self {
                ptr: ptr as *const u8,
                len,
                _file: file,
            })
        }

        #[cfg(not(unix))]
        {
            use std::io::Read;
            let mut buf = Vec::with_capacity(len.min(64 * 1024 * 1024));
            let mut f = file.try_clone()?;
            f.read_to_end(&mut buf)?;
            let ptr = buf.as_ptr();
            let real_len = buf.len();
            Ok(Self {
                ptr,
                len: real_len,
                _file: file,
                _owned: buf,
            })
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn slice(&self, offset: usize, size: usize) -> Result<&[u8]> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| QdError::Format("mmap slice overflow".into()))?;
        if end > self.len {
            return Err(QdError::Format(format!(
                "mmap slice [{}..{}] out of bounds (len={})",
                offset, end, self.len
            )));
        }
        Ok(&self.as_slice()[offset..end])
    }

    /// Hint kernel to prefault a range asynchronously (used for PLE N-Gram & cold expert arena).
    pub fn advise_willneed(&self, offset: usize, size: usize) {
        #[cfg(unix)]
        {
            if offset + size <= self.len {
                unsafe {
                    unix_ffi::madvise(
                        self.ptr.add(offset) as *mut std::ffi::c_void,
                        size,
                        unix_ffi::MADV_WILLNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, size);
        }
    }
}

#[cfg(unix)]
impl Drop for MappedFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                unix_ffi::munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}
