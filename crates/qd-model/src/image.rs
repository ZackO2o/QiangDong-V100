//! QiangDong v1.0.0 — 100% Clean-Room Zero-Crate Image Decoder & Qwen3-VL Smart Resizer
//! Supports: PNG (RFC 1950 zlib + RFC 1951 DEFLATE + all 5 scanline filters, RGB/RGBA/Gray),
//! Baseline JPEG (SOF0/DQT/DHT/DRI/SOS + 8x8 IDCT + YCbCr->RGB), BMP (24/32-bit), PPM (P6),
//! Base64 `data:image/...;base64,...` data URIs, and local files.

use qd_core::{QdError, Result};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB bytes `[height * width * 3]`
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref()).map_err(QdError::Io)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_url_or_path(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if let Some(rest) = s.strip_prefix("data:") {
            let Some((_, b64)) = rest.split_once(";base64,") else {
                return Err(QdError::Format("data URI must use ;base64,".into()));
            };
            let raw = decode_base64(b64)?;
            return Self::from_bytes(&raw);
        }
        if let Some(path) = s.strip_prefix("file://") {
            return Self::from_file(path);
        }
        Self::from_file(s)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
            return decode_png(bytes);
        }
        if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
            return decode_jpeg(bytes);
        }
        if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
            return decode_bmp(bytes);
        }
        if bytes.len() >= 2 && &bytes[0..2] == b"P6" {
            return decode_ppm(bytes);
        }
        Err(QdError::Format("Unsupported image format (expected PNG, JPEG, BMP, or PPM P6)".into()))
    }

    /// Qwen3-VL Smart Resize: scales `(W, H)` to multiples of `align` (32 = patch 16 * merge 2),
    /// clamping max pixels to `max_side * max_side` (default `768 * 768` -> <= 2304 patches -> <= 576 tokens).
    pub fn resize_smart(&self, align: usize, max_side: usize) -> RgbImage {
        let max_pixels = (max_side * max_side) as f64;
        let min_pixels = (align * align * 4) as f64;
        let cur_pixels = (self.width * self.height) as f64;
        let mut scale = 1.0f64;
        if cur_pixels > max_pixels {
            scale = (max_pixels / cur_pixels).sqrt();
        } else if cur_pixels < min_pixels {
            scale = (min_pixels / cur_pixels).sqrt();
        }
        let mut tw = (((self.width as f64 * scale) / align as f64).round() as usize).max(1) * align;
        let mut th = (((self.height as f64 * scale) / align as f64).round() as usize).max(1) * align;
        while tw * th > max_side * max_side {
            if tw >= th && tw > align {
                tw -= align;
            } else if th > align {
                th -= align;
            } else {
                break;
            }
        }
        self.resize_bilinear(tw, th)
    }

    pub fn resize_bilinear(&self, dst_w: usize, dst_h: usize) -> RgbImage {
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        let mut out = vec![0u8; dst_w * dst_h * 3];
        let sx = (self.width as f32) / (dst_w as f32);
        let sy = (self.height as f32) / (dst_h as f32);
        for y in 0..dst_h {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.height - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - y0 as f32;
            for x in 0..dst_w {
                let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (self.width - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - x0 as f32;
                let i00 = (y0 * self.width + x0) * 3;
                let i01 = (y0 * self.width + x1) * 3;
                let i10 = (y1 * self.width + x0) * 3;
                let i11 = (y1 * self.width + x1) * 3;
                let o = (y * dst_w + x) * 3;
                for c in 0..3 {
                    let top = self.data[i00 + c] as f32 * (1.0 - wx) + self.data[i01 + c] as f32 * wx;
                    let bot = self.data[i10 + c] as f32 * (1.0 - wx) + self.data[i11 + c] as f32 * wx;
                    let v = top * (1.0 - wy) + bot * wy;
                    out[o + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        RgbImage { width: dst_w, height: dst_h, data: out }
    }

    /// Exact Catmull-Rom Bicubic (`a = -0.5`, matching PIL / PyTorch / SigLIP2 processor)
    /// separable horizontal + vertical 4-tap resize for crisp high-res OCR & document vision.
    pub fn resize_bicubic(&self, dst_w: usize, dst_h: usize) -> RgbImage {
        if self.width == dst_w && self.height == dst_h {
            return self.clone();
        }
        #[inline]
        fn cubic_w(x: f32) -> f32 {
            let ax = x.abs();
            if ax <= 1.0 {
                (1.5 * ax - 2.5) * ax * ax + 1.0
            } else if ax < 2.0 {
                ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
            } else {
                0.0
            }
        }
        let sw = self.width;
        let sh = self.height;
        let sx = (sw as f32) / (dst_w as f32);
        let sy = (sh as f32) / (dst_h as f32);
        // Antialiasing support factor when downscaling (> 1.0) matching PIL BICUBIC
        let supp_x = sx.max(1.0);
        let rad_x = (2.0 * supp_x).ceil() as isize;
        let supp_y = sy.max(1.0);
        let rad_y = (2.0 * supp_y).ceil() as isize;

        // Pass 1: Horizontal -> f32 intermediate [sh, dst_w, 3]
        let mut tmp = vec![0.0f32; sh * dst_w * 3];
        let mut x_taps: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(dst_w);
        for x in 0..dst_w {
            let center = (x as f32 + 0.5) * sx - 0.5;
            let lo = (center.floor() as isize - rad_x).max(0);
            let hi = (center.ceil() as isize + rad_x).min(sw as isize - 1);
            let mut wsum = 0.0f32;
            let mut taps = Vec::with_capacity((hi - lo + 1).max(1) as usize);
            for ix in lo..=hi {
                let w = cubic_w((ix as f32 - center) / supp_x);
                if w.abs() > 1e-7 {
                    taps.push((ix as usize, w));
                    wsum += w;
                }
            }
            if wsum.abs() > 1e-7 {
                let inv = 1.0 / wsum;
                for t in &mut taps { t.1 *= inv; }
            } else {
                let cx = center.round().clamp(0.0, (sw - 1) as f32) as usize;
                taps.push((cx, 1.0));
            }
            x_taps.push((x, taps));
        }
        for y in 0..sh {
            let row_src = &self.data[y * sw * 3..(y + 1) * sw * 3];
            let row_dst = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
            for (x, taps) in &x_taps {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for &(ix, w) in taps {
                    let i = ix * 3;
                    r += row_src[i] as f32 * w;
                    g += row_src[i + 1] as f32 * w;
                    b += row_src[i + 2] as f32 * w;
                }
                let o = x * 3;
                row_dst[o] = r;
                row_dst[o + 1] = g;
                row_dst[o + 2] = b;
            }
        }

        // Pass 2: Vertical -> u8 output [dst_h, dst_w, 3]
        let mut out = vec![0u8; dst_w * dst_h * 3];
        for y in 0..dst_h {
            let center = (y as f32 + 0.5) * sy - 0.5;
            let lo = (center.floor() as isize - rad_y).max(0);
            let hi = (center.ceil() as isize + rad_y).min(sh as isize - 1);
            let mut wsum = 0.0f32;
            let mut taps = Vec::with_capacity((hi - lo + 1).max(1) as usize);
            for iy in lo..=hi {
                let w = cubic_w((iy as f32 - center) / supp_y);
                if w.abs() > 1e-7 {
                    taps.push((iy as usize, w));
                    wsum += w;
                }
            }
            if wsum.abs() > 1e-7 {
                let inv = 1.0 / wsum;
                for t in &mut taps { t.1 *= inv; }
            } else {
                let cy = center.round().clamp(0.0, (sh - 1) as f32) as usize;
                taps.push((cy, 1.0));
            }
            let row_out = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
            for x in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                for &(iy, w) in &taps {
                    let i = (iy * dst_w + x) * 3;
                    r += tmp[i] * w;
                    g += tmp[i + 1] * w;
                    b += tmp[i + 2] * w;
                }
                let o = x * 3;
                row_out[o] = r.round().clamp(0.0, 255.0) as u8;
                row_out[o + 1] = g.round().clamp(0.0, 255.0) as u8;
                row_out[o + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        }
        RgbImage { width: dst_w, height: dst_h, data: out }
    }
}

pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\r' | b'\n' | b'\t' => continue,
            _ => return Err(QdError::Format("Invalid Base64 character".into())),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

// =========================================================================
// 1. PPM (P6) & BMP (24/32-bit) Decoders
// =========================================================================

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut i = 2usize;
    let mut nums = Vec::new();
    while nums.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' { i += 1; }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() { i += 1; }
        let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| QdError::Format("Bad PPM header".into()))?;
        nums.push(s.parse::<usize>().map_err(|_| QdError::Format("Bad PPM integer".into()))?);
    }
    if nums.len() < 3 || i >= bytes.len() {
        return Err(QdError::Format("Truncated PPM header".into()));
    }
    i += 1; // single whitespace byte after maxval
    let (w, h) = (nums[0], nums[1]);
    if bytes.len() < i + w * h * 3 {
        return Err(QdError::Format("Truncated PPM pixel data".into()));
    }
    Ok(RgbImage { width: w, height: h, data: bytes[i..i + w * h * 3].to_vec() })
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 54 { return Err(QdError::Format("Truncated BMP".into())); }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let w = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    if w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) {
        return Err(QdError::Format("Unsupported BMP format (need 24/32-bit uncompressed)".into()));
    }
    let width = w as usize;
    let height = h_raw.unsigned_abs() as usize;
    let top_down = h_raw < 0;
    let bpp_bytes = (bpp / 8) as usize;
    let stride = (width * bpp_bytes + 3) & !3;
    if bytes.len() < data_off + stride * height {
        return Err(QdError::Format("Truncated BMP pixels".into()));
    }
    let mut out = vec![0u8; width * height * 3];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let row = &bytes[data_off + src_y * stride..];
        for x in 0..width {
            let o = (y * width + x) * 3;
            out[o]     = row[x * bpp_bytes + 2];
            out[o + 1] = row[x * bpp_bytes + 1];
            out[o + 2] = row[x * bpp_bytes];
        }
    }
    Ok(RgbImage { width, height, data: out })
}

// =========================================================================
// 2. Clean-Room PNG + RFC 1950/1951 DEFLATE Inflater (8-bit Gray/RGB/RGBA/Palette)
// =========================================================================

struct BitReaderLsb<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReaderLsb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    fn fill(&mut self, n: u32) {
        while self.bit_cnt < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
    }
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 { return Ok(0); }
        self.fill(n);
        if self.bit_cnt < n { return Err(QdError::Format("DEFLATE unexpected EOF".into())); }
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_aligned_u16(&mut self) -> Result<u16> {
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 { return Err(QdError::Format("Huffman length > 15".into())); }
            if l > 0 { counts[l as usize] += 1; }
        }
        let mut offsets = [0u16; 16];
        let mut sum = 0u16;
        for bits in 1..16 {
            offsets[bits] = sum;
            sum += counts[bits];
        }
        let mut symbols = vec![0u16; sum as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReaderLsb<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..16 {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[bits] as i32;
            if code - cnt < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err(QdError::Format("Invalid DEFLATE Huffman code".into()))
    }
}

fn inflate_zlib(zdata: &[u8]) -> Result<Vec<u8>> {
    if zdata.len() < 6 { return Err(QdError::Format("Truncated zlib stream".into())); }
    let cmf = zdata[0];
    let flg = zdata[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err(QdError::Format("Invalid zlib header".into()));
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReaderLsb::new(&zdata[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXT: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXT: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            br.align_byte();
            let len = br.read_aligned_u16()? as usize;
            let _nlen = br.read_aligned_u16()?;
            for _ in 0..len { out.push(br.read_bits(8)? as u8); }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut ll = [0u8; 288];
                for i in 0..144 { ll[i] = 8; }
                for i in 144..256 { ll[i] = 9; }
                for i in 256..280 { ll[i] = 7; }
                for i in 280..288 { ll[i] = 8; }
                (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&[5u8; 32])?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen { cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8; }
                let cl_tbl = HuffTable::from_lengths(&cl_lens)?;
                let mut lens = Vec::with_capacity(hlit + hdist);
                while lens.len() < hlit + hdist {
                    let sym = cl_tbl.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *lens.last().ok_or_else(|| QdError::Format("Bad RLE16".into()))?;
                            for _ in 0..rep { lens.push(prev); }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep { lens.push(0); }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep { lens.push(0); }
                        }
                        _ => return Err(QdError::Format("Bad CL symbol".into())),
                    }
                }
                (HuffTable::from_lengths(&lens[..hlit])?, HuffTable::from_lengths(&lens[hlit..hlit + hdist])?)
            };
            loop {
                let sym = lit_tbl.decode(&mut br)? as usize;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else if sym <= 285 {
                    let li = sym - 257;
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXT[li] as u32)? as usize;
                    let di = dist_tbl.decode(&mut br)? as usize;
                    if di >= 30 { return Err(QdError::Format("Bad DEFLATE dist".into())); }
                    let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXT[di] as u32)? as usize;
                    if dist == 0 || dist > out.len() { return Err(QdError::Format("DEFLATE dist OOB".into())); }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                } else {
                    return Err(QdError::Format("Invalid DEFLATE literal".into()));
                }
            }
        } else {
            return Err(QdError::Format("Invalid DEFLATE block type 3".into()));
        }
        if bfinal != 0 { break; }
    }
    Ok(out)
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ai, bi, ci) = (a as i32, b as i32, c as i32);
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 8usize;
    let (mut width, mut height) = (0usize, 0usize);
    let mut color_type = 0u8;
    let mut idat = Vec::new();
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut palette_alpha: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let cdata_start = pos + 8;
        if cdata_start + len + 4 > bytes.len() { break; }
        let cdata = &bytes[cdata_start..cdata_start + len];
        match ctype {
            b"IHDR" => {
                if len < 13 { return Err(QdError::Format("Bad PNG IHDR".into())); }
                width = u32::from_be_bytes(cdata[0..4].try_into().unwrap()) as usize;
                height = u32::from_be_bytes(cdata[4..8].try_into().unwrap()) as usize;
                let bit_depth = cdata[8];
                color_type = cdata[9];
                if bit_depth != 8 || cdata[12] != 0 {
                    return Err(QdError::Format(format!("Unsupported PNG bit_depth={} interlace={}", bit_depth, cdata[12])));
                }
            }
            b"PLTE" => {
                for ch in cdata.chunks_exact(3) { palette.push([ch[0], ch[1], ch[2]]); }
            }
            b"tRNS" => {
                palette_alpha.extend_from_slice(cdata);
            }
            b"IDAT" => idat.extend_from_slice(cdata),
            b"IEND" => break,
            _ => {}
        }
        pos = cdata_start + len + 4;
    }

    let bpp = match color_type {
        0 => 1usize, // Gray
        2 => 3usize, // RGB
        3 => 1usize, // Indexed
        4 => 2usize, // Gray+Alpha
        6 => 4usize, // RGBA
        _ => return Err(QdError::Format(format!("Unsupported PNG color_type={}", color_type))),
    };
    let raw = inflate_zlib(&idat)?;
    let row_bytes = width * bpp;
    if raw.len() < height * (row_bytes + 1) {
        return Err(QdError::Format("Truncated PNG inflated scanlines".into()));
    }
    let mut prev = vec![0u8; row_bytes];
    let mut cur = vec![0u8; row_bytes];
    let mut rgb = vec![0u8; width * height * 3];

    for y in 0..height {
        let base = y * (row_bytes + 1);
        let filter = raw[base];
        let src = &raw[base + 1..base + 1 + row_bytes];
        for i in 0..row_bytes {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            cur[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((a as u16 + b as u16) >> 1) as u8),
                4 => src[i].wrapping_add(paeth(a, b, c)),
                _ => return Err(QdError::Format(format!("Unknown PNG filter {}", filter))),
            };
        }
        for x in 0..width {
            let o = (y * width + x) * 3;
            match color_type {
                0 => { let g = cur[x]; rgb[o] = g; rgb[o + 1] = g; rgb[o + 2] = g; }
                2 => { rgb[o] = cur[x * 3]; rgb[o + 1] = cur[x * 3 + 1]; rgb[o + 2] = cur[x * 3 + 2]; }
                3 => {
                    let idx = cur[x] as usize;
                    let p = palette.get(idx).copied().unwrap_or([255, 255, 255]);
                    let a = palette_alpha.get(idx).copied().unwrap_or(255) as u16;
                    let inv = 255 - a;
                    rgb[o]     = ((p[0] as u16 * a + 255 * inv + 127) / 255) as u8;
                    rgb[o + 1] = ((p[1] as u16 * a + 255 * inv + 127) / 255) as u8;
                    rgb[o + 2] = ((p[2] as u16 * a + 255 * inv + 127) / 255) as u8;
                }
                4 => {
                    // Composite Gray+Alpha onto white background (fixes black-text transparent PNGs!)
                    let g = cur[x * 2] as u16;
                    let a = cur[x * 2 + 1] as u16;
                    let v = ((g * a + 255 * (255 - a) + 127) / 255) as u8;
                    rgb[o] = v; rgb[o + 1] = v; rgb[o + 2] = v;
                }
                6 => {
                    // Composite RGBA onto white background (matches PIL / OpenAI vision standard!)
                    let a = cur[x * 4 + 3] as u16;
                    let inv = 255 - a;
                    rgb[o]     = ((cur[x * 4]     as u16 * a + 255 * inv + 127) / 255) as u8;
                    rgb[o + 1] = ((cur[x * 4 + 1] as u16 * a + 255 * inv + 127) / 255) as u8;
                    rgb[o + 2] = ((cur[x * 4 + 2] as u16 * a + 255 * inv + 127) / 255) as u8;
                }
                _ => {}
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(RgbImage { width, height, data: rgb })
}

// =========================================================================
// 3. Clean-Room Baseline JPEG Decoder (SOF0, DQT, DHT, DRI, SOS, 8x8 IDCT)
// =========================================================================

const JPEG_ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Default, Clone)]
struct JpegHuff {
    counts: [u8; 16],
    symbols: Vec<u8>,
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    cnt: i32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, pos: 0, buf: 0, cnt: 0 } }
    fn next_bit(&mut self) -> Result<u32> {
        if self.cnt == 0 {
            if self.pos >= self.data.len() { return Ok(0); }
            let mut b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF { self.pos += 1; }
                if self.pos < self.data.len() {
                    let m = self.data[self.pos];
                    self.pos += 1;
                    if m != 0x00 { b = 0; } // marker reached
                }
            }
            self.buf = b as u32;
            self.cnt = 8;
        }
        self.cnt -= 1;
        Ok((self.buf >> self.cnt) & 1)
    }
    fn read_bits(&mut self, n: usize) -> Result<i32> {
        let mut v = 0i32;
        for _ in 0..n { v = (v << 1) | (self.next_bit()? as i32); }
        Ok(v)
    }
    fn receive_extend(&mut self, n: usize) -> Result<i32> {
        if n == 0 { return Ok(0); }
        let v = self.read_bits(n)?;
        let half = 1i32 << (n - 1);
        Ok(if v < half { v - ((1i32 << n) - 1) } else { v })
    }
    fn decode_huff(&mut self, h: &JpegHuff) -> Result<u8> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0usize;
        for bits in 0..16 {
            code = (code << 1) | (self.next_bit()? as i32);
            let c = h.counts[bits] as i32;
            if code - c < first {
                return Ok(h.symbols[idx + (code - first) as usize]);
            }
            idx += c as usize;
            first = (first + c) << 1;
        }
        Err(QdError::Format("Bad JPEG Huffman code".into()))
    }
    fn skip_rst(&mut self) {
        self.cnt = 0;
        if self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
            self.pos += 2;
        }
    }
}

fn idct_8x8(block: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0.0f32; 64];
    let mut out = [0.0f32; 64];
    let mut cos_t = [[0.0f32; 8]; 8];
    for u in 0..8 {
        let cu = if u == 0 { 0.70710678f32 } else { 1.0f32 };
        for x in 0..8 {
            cos_t[u][x] = cu * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 { s += block[y * 8 + u] * cos_t[u][x]; }
            tmp[y * 8 + x] = s * 0.5;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 { s += tmp[v * 8 + x] * cos_t[v][y]; }
            out[y * 8 + x] = s * 0.5 + 128.0;
        }
    }
    out
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 2usize;
    let mut qtables = [[1u16; 64]; 4];
    let mut dc_huff = [JpegHuff::default(), JpegHuff::default(), JpegHuff::default(), JpegHuff::default()];
    let mut ac_huff = [JpegHuff::default(), JpegHuff::default(), JpegHuff::default(), JpegHuff::default()];
    let (mut width, mut height) = (0usize, 0usize);
    let mut comps: Vec<(u8, usize, usize, usize)> = Vec::new(); // (id, h_samp, v_samp, qt_id)
    let mut dri = 0usize;

    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF { pos += 1; continue; }
        while pos < bytes.len() && bytes[pos] == 0xFF { pos += 1; }
        if pos >= bytes.len() { break; }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 { break; }
        if (0xD0..=0xD8).contains(&marker) || marker == 0x01 { continue; }
        if pos + 2 > bytes.len() { break; }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() { break; }
        let seg = &bytes[pos + 2..pos + seg_len];
        match marker {
            0xDB => { // DQT
                let mut i = 0;
                while i < seg.len() {
                    let pq_tq = seg[i]; i += 1;
                    let pq = pq_tq >> 4;
                    let tq = (pq_tq & 0x0F) as usize;
                    if tq < 4 {
                        if pq == 0 && i + 64 <= seg.len() {
                            for k in 0..64 { qtables[tq][k] = seg[i + k] as u16; }
                            i += 64;
                        } else if pq == 1 && i + 128 <= seg.len() {
                            for k in 0..64 { qtables[tq][k] = u16::from_be_bytes([seg[i + 2 * k], seg[i + 2 * k + 1]]); }
                            i += 128;
                        } else { break; }
                    } else { break; }
                }
            }
            0xC0 => { // SOF0 Baseline DCT
                if seg.len() < 6 { return Err(QdError::Format("Bad JPEG SOF0".into())); }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let ncomp = seg[5] as usize;
                comps.clear();
                for c in 0..ncomp {
                    let id = seg[6 + c * 3];
                    let sf = seg[7 + c * 3];
                    let qt = seg[8 + c * 3] as usize;
                    comps.push((id, (sf >> 4) as usize, (sf & 0x0F) as usize, qt));
                }
            }
            0xC2 => return Err(QdError::Format("Progressive JPEG (SOF2) not supported; use Baseline JPEG or PNG".into())),
            0xC4 => { // DHT
                let mut i = 0;
                while i + 17 <= seg.len() {
                    let tc_th = seg[i]; i += 1;
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0F) as usize;
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + total > seg.len() { break; }
                    let syms = seg[i..i + total].to_vec();
                    i += total;
                    if th < 4 {
                        if tc == 0 { dc_huff[th] = JpegHuff { counts, symbols: syms }; }
                        else { ac_huff[th] = JpegHuff { counts, symbols: syms }; }
                    }
                }
            }
            0xDD => { if seg.len() >= 2 { dri = u16::from_be_bytes([seg[0], seg[1]]) as usize; } }
            0xDA => { // SOS -> entropy-coded scan follows immediately!
                let ncomp = seg[0] as usize;
                let mut scan_tbls = Vec::with_capacity(ncomp);
                for c in 0..ncomp {
                    let cid = seg[1 + c * 2];
                    let td_ta = seg[2 + c * 2];
                    let comp_idx = comps.iter().position(|x| x.0 == cid).unwrap_or(c);
                    scan_tbls.push((comp_idx, (td_ta >> 4) as usize, (td_ta & 0x0F) as usize));
                }
                let scan_data = &bytes[pos + seg_len..];
                let max_h = comps.iter().map(|c| c.1).max().unwrap_or(1);
                let max_v = comps.iter().map(|c| c.2).max().unwrap_or(1);
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                let mcus_x = (width + mcu_w - 1) / mcu_w;
                let mcus_y = (height + mcu_h - 1) / mcu_h;
                let mut br = JpegBitReader::new(scan_data);
                let mut dc_pred = vec![0i32; comps.len()];
                let mut rgb = vec![0u8; width * height * 3];
                let mut mcu_idx = 0usize;

                for my in 0..mcus_y {
                    for mx in 0..mcus_x {
                        if dri > 0 && mcu_idx > 0 && (mcu_idx % dri) == 0 {
                            br.skip_rst();
                            dc_pred.fill(0);
                        }
                        mcu_idx += 1;
                        let mut planes = vec![vec![128.0f32; mcu_w * mcu_h]; comps.len()];
                        for &(ci, td, ta) in &scan_tbls {
                            let (_, hs, vs, qt) = comps[ci];
                            for vy in 0..vs {
                                for hx in 0..hs {
                                    let mut coeff = [0.0f32; 64];
                                    let s_dc = br.decode_huff(&dc_huff[td])? as usize;
                                    let diff = br.receive_extend(s_dc)?;
                                    dc_pred[ci] += diff;
                                    coeff[0] = (dc_pred[ci] as f32) * (qtables[qt][0] as f32);
                                    let mut k = 1usize;
                                    while k < 64 {
                                        let rs = br.decode_huff(&ac_huff[ta])?;
                                        let run = (rs >> 4) as usize;
                                        let sz = (rs & 0x0F) as usize;
                                        if sz == 0 {
                                            if run == 15 { k += 16; continue; }
                                            break;
                                        }
                                        k += run;
                                        if k >= 64 { break; }
                                        let ac = br.receive_extend(sz)?;
                                        coeff[JPEG_ZIGZAG[k]] = (ac as f32) * (qtables[qt][k] as f32);
                                        k += 1;
                                    }
                                    let spat = idct_8x8(&coeff);
                                    let sx = max_h / hs;
                                    let sy = max_v / vs;
                                    for py in 0..8 {
                                        for px in 0..8 {
                                            let val = spat[py * 8 + px];
                                            for dy in 0..sy {
                                                for dx in 0..sx {
                                                    let yy = (vy * 8 + py) * sy + dy;
                                                    let xx = (hx * 8 + px) * sx + dx;
                                                    planes[ci][yy * mcu_w + xx] = val;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for yy in 0..mcu_h {
                            let gy = my * mcu_h + yy;
                            if gy >= height { break; }
                            for xx in 0..mcu_w {
                                let gx = mx * mcu_w + xx;
                                if gx >= width { break; }
                                let p = yy * mcu_w + xx;
                                let o = (gy * width + gx) * 3;
                                if comps.len() >= 3 {
                                    let yv = planes[0][p];
                                    let cb = planes[1][p] - 128.0;
                                    let cr = planes[2][p] - 128.0;
                                    rgb[o]     = (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                                    rgb[o + 1] = (yv - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
                                    rgb[o + 2] = (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                                } else {
                                    let g = planes[0][p].round().clamp(0.0, 255.0) as u8;
                                    rgb[o] = g; rgb[o + 1] = g; rgb[o + 2] = g;
                                }
                            }
                        }
                    }
                }
                return Ok(RgbImage { width, height, data: rgb });
            }
            _ => {}
        }
        pos += seg_len;
    }
    Err(QdError::Format("JPEG missing SOS scan".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_and_ppm_resize() {
        let dec = decode_base64("SGVsbG8=").unwrap();
        assert_eq!(dec, b"Hello");
        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        ppm.extend(vec![128u8; 4 * 4 * 3]);
        let img = RgbImage::from_bytes(&ppm).unwrap();
        assert_eq!((img.width, img.height), (4, 4));
        let rs = img.resize_smart(32, 768);
        assert_eq!(rs.width % 32, 0);
        assert_eq!(rs.height % 32, 0);
    }
}
