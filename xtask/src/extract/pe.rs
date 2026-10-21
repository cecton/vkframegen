//! Just enough of the PE format to read numbered `RCDATA` resources out of a
//! Windows DLL: the section table maps relative virtual addresses to file
//! offsets, and the resource directory is walked by type, name and language.

use std::collections::HashMap;

/// `RT_RCDATA`, the resource type the shader blobs are stored under.
const RT_RCDATA: u32 = 10;
/// Index of the resource directory among the optional header's data directories.
const RESOURCE_DIRECTORY: usize = 2;
/// High bit of a directory entry's name (set: a string name) and of its offset
/// (set: a subdirectory, clear: a data entry).
const HIGH_BIT: u32 = 0x8000_0000;

/// Every integer-named `RCDATA` resource of `image`, keyed by its id. Named
/// resources and other types are skipped; when a resource has several
/// languages, the first one wins.
pub fn rcdata(image: &[u8]) -> Result<HashMap<u32, &[u8]>, String> {
    let sections = sections(image)?;
    let root = resource_root(image, &sections)?;

    let mut out = HashMap::new();
    for ty in directory(image, root, root)? {
        if ty.id != Some(RT_RCDATA) {
            continue;
        }
        for name in directory(image, root, subdirectory(&ty)?)? {
            let Some(id) = name.id else { continue };
            for lang in directory(image, root, subdirectory(&name)?)? {
                let data = data_entry(image, &sections, &lang)?;
                out.entry(id).or_insert(data);
            }
        }
    }
    Ok(out)
}

/// A section's address range and where its bytes start in the file.
struct Section {
    rva: u32,
    len: u32,
    file_off: u32,
}

fn sections(image: &[u8]) -> Result<Vec<Section>, String> {
    let e_lfanew = read_u32(image, 0x3c)? as usize;
    if image.get(e_lfanew..e_lfanew + 4) != Some(b"PE\0\0") {
        return Err("not a PE file: bad signature".into());
    }
    let coff = e_lfanew + 4;
    let section_count = read_u16(image, coff + 2)? as usize;
    let opt_size = read_u16(image, coff + 16)? as usize;
    let table = coff + 20 + opt_size;

    (0..section_count)
        .map(|i| {
            let s = table + 40 * i;
            let virtual_size = read_u32(image, s + 8)?;
            let raw_size = read_u32(image, s + 16)?;
            // only the bytes the file backs can be read from it: the loader zero-fills
            // the rest of the virtual size, and a zero virtual size means the raw size
            let len = if virtual_size == 0 {
                raw_size
            } else {
                virtual_size.min(raw_size)
            };
            Ok(Section {
                rva: read_u32(image, s + 12)?,
                len,
                file_off: read_u32(image, s + 20)?,
            })
        })
        .collect()
}

/// File offset of the resource directory, the root every entry offset is
/// relative to.
fn resource_root(image: &[u8], sections: &[Section]) -> Result<usize, String> {
    let e_lfanew = read_u32(image, 0x3c)? as usize;
    let opt = e_lfanew + 4 + 20;
    let dirs = match read_u16(image, opt)? {
        0x10b => opt + 96,  // PE32
        0x20b => opt + 112, // PE32+
        magic => return Err(format!("unknown optional header magic {magic:#x}")),
    };
    // NumberOfRvaAndSizes sits just before the directories; a header that
    // declares no slot for the resource directory has none
    if read_u32(image, dirs - 4)? as usize <= RESOURCE_DIRECTORY {
        return Err("the DLL has no resource directory".into());
    }
    let rva = read_u32(image, dirs + 8 * RESOURCE_DIRECTORY)?;
    if rva == 0 {
        return Err("the DLL has no resource directory".into());
    }
    rva_to_file(sections, rva)
}

fn rva_to_file(sections: &[Section], rva: u32) -> Result<usize, String> {
    let s = sections
        .iter()
        .find(|s| rva >= s.rva && rva - s.rva < s.len)
        .ok_or_else(|| format!("relative address {rva:#x} is outside every section"))?;
    s.file_off
        .checked_add(rva - s.rva)
        .map(|off| off as usize)
        .ok_or_else(|| format!("file offset of relative address {rva:#x} overflows"))
}

/// One entry of a resource directory.
struct Entry {
    /// The integer id, or `None` for a named entry (not used by the DLL's shaders).
    id: Option<u32>,
    /// File offset of the subdirectory or data entry this points at.
    target: usize,
    /// Whether `target` is a subdirectory (the offset's high bit was set) or a data entry.
    is_dir: bool,
}

/// How an error names an entry: its id, or that it is a named entry.
fn describe(id: Option<u32>) -> String {
    match id {
        Some(id) => format!("resource {id}"),
        None => "named resource".into(),
    }
}

/// The file offset of the subdirectory `entry` points at.
fn subdirectory(entry: &Entry) -> Result<usize, String> {
    if entry.is_dir {
        Ok(entry.target)
    } else {
        Err(format!(
            "{} is data where a directory belongs",
            describe(entry.id)
        ))
    }
}

/// The entries of the resource directory at file offset `dir`.
fn directory(image: &[u8], root: usize, dir: usize) -> Result<Vec<Entry>, String> {
    let named = read_u16(image, dir + 12)? as usize;
    let by_id = read_u16(image, dir + 14)? as usize;
    (0..named + by_id)
        .map(|i| {
            let e = dir + 16 + 8 * i;
            let name = read_u32(image, e)?;
            let offset = read_u32(image, e + 4)?;
            let target = root
                .checked_add((offset & !HIGH_BIT) as usize)
                .ok_or_else(|| format!("resource offset {offset:#x} overflows"))?;
            Ok(Entry {
                id: (name & HIGH_BIT == 0).then_some(name),
                target,
                is_dir: offset & HIGH_BIT != 0,
            })
        })
        .collect()
}

/// The bytes of the data entry `entry`.
fn data_entry<'a>(
    image: &'a [u8],
    sections: &[Section],
    entry: &Entry,
) -> Result<&'a [u8], String> {
    if entry.is_dir {
        return Err(format!(
            "{} is a directory where data belongs",
            describe(entry.id)
        ));
    }
    let e = entry.target;
    let file = rva_to_file(sections, read_u32(image, e)?)?;
    let size = read_u32(image, e + 4)? as usize;
    file.checked_add(size)
        .and_then(|end| image.get(file..end))
        .ok_or_else(|| "resource data runs past the end of the file".into())
}

fn read_u16(image: &[u8], off: usize) -> Result<u16, String> {
    image
        .get(off..off + 2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .ok_or_else(|| format!("truncated PE at offset {off:#x}"))
}

fn read_u32(image: &[u8], off: usize) -> Result<u32, String> {
    image
        .get(off..off + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| format!("truncated PE at offset {off:#x}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PE32+ file with one section at RVA 0x1000 (file offset 0x200) holding
    /// a resource tree: a named type with an unrelated leaf, which must be
    /// skipped, and `RCDATA` id 7 in language 1033 with the data `DATA`.
    fn pe_with_rcdata() -> Vec<u8> {
        let mut f = vec![0u8; 0x400];
        fn put16(f: &mut [u8], off: usize, v: u16) {
            f[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        fn put32(f: &mut [u8], off: usize, v: u32) {
            f[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }

        // DOS header, PE signature, COFF header (one section, PE32+ optional header)
        put32(&mut f, 0x3c, 0x40);
        f[0x40..0x44].copy_from_slice(b"PE\0\0");
        put16(&mut f, 0x46, 1);
        put16(&mut f, 0x54, 240);
        // optional header: magic, NumberOfRvaAndSizes, resource directory entry
        put16(&mut f, 0x58, 0x20b);
        put32(&mut f, 0x58 + 108, 16);
        put32(&mut f, 0x58 + 112 + 2 * 8, 0x1000);
        put32(&mut f, 0x58 + 112 + 2 * 8 + 4, 0x200);
        // section header at 0x58 + 240: virtual size, RVA, raw size, file offset
        let s = 0x58 + 240;
        put32(&mut f, s + 8, 0x200);
        put32(&mut f, s + 12, 0x1000);
        put32(&mut f, s + 16, 0x200);
        put32(&mut f, s + 20, 0x200);

        // resource tree, entry offsets relative to 0x200
        let high = |off: usize| HIGH_BIT | off as u32;
        // type level: a named type -> 0x20, RCDATA -> 0x40
        put16(&mut f, 0x200 + 12, 1);
        put16(&mut f, 0x200 + 14, 1);
        put32(&mut f, 0x200 + 16, high(0x100));
        put32(&mut f, 0x200 + 20, high(0x20));
        put32(&mut f, 0x200 + 24, RT_RCDATA);
        put32(&mut f, 0x200 + 28, high(0x40));
        // the named type's name level: one unrelated leaf at 0x80
        put16(&mut f, 0x200 + 0x20 + 14, 1);
        put32(&mut f, 0x200 + 0x20 + 16, 1);
        put32(&mut f, 0x200 + 0x20 + 20, 0x80);
        // RCDATA name level: id 7 -> languages at 0x60
        put16(&mut f, 0x200 + 0x40 + 14, 1);
        put32(&mut f, 0x200 + 0x40 + 16, 7);
        put32(&mut f, 0x200 + 0x40 + 20, high(0x60));
        // language level: 1033 -> data entry at 0x80
        put16(&mut f, 0x200 + 0x60 + 14, 1);
        put32(&mut f, 0x200 + 0x60 + 16, 1033);
        put32(&mut f, 0x200 + 0x60 + 20, 0x80);
        // data entry at 0x80: RVA 0x1100 (file 0x300), size 4
        put32(&mut f, 0x200 + 0x80, 0x1100);
        put32(&mut f, 0x200 + 0x84, 4);
        f[0x300..0x304].copy_from_slice(b"DATA");
        f
    }

    #[test]
    fn reads_integer_rcdata_by_id() {
        let image = pe_with_rcdata();
        let res = rcdata(&image).expect("parses");
        assert_eq!(res.len(), 1);
        assert_eq!(res[&7], b"DATA");
    }

    #[test]
    fn rejects_bad_signature() {
        let mut image = pe_with_rcdata();
        image[0x40] = b'X';
        assert!(rcdata(&image).unwrap_err().contains("bad signature"));
    }

    #[test]
    fn rejects_header_without_resource_directory() {
        // NumberOfRvaAndSizes (PE32+ offset 108) declares only the first two directories
        let mut image = pe_with_rcdata();
        image[0x58 + 108..0x58 + 112].copy_from_slice(&2u32.to_le_bytes());
        assert!(
            rcdata(&image)
                .unwrap_err()
                .contains("no resource directory")
        );
    }

    #[test]
    fn truncated_files_are_errors_not_panics() {
        let image = pe_with_rcdata();
        for len in 0..0x304 {
            assert!(
                rcdata(&image[..len]).is_err(),
                "prefix of {len} bytes parsed"
            );
        }
    }

    #[test]
    fn rejects_data_where_a_directory_belongs() {
        // clear the high bit of the RCDATA type entry's offset: it now points at data
        let mut image = pe_with_rcdata();
        image[0x200 + 28..0x200 + 32].copy_from_slice(&0x40u32.to_le_bytes());
        assert!(
            rcdata(&image)
                .unwrap_err()
                .contains("data where a directory belongs")
        );
    }

    #[test]
    fn rejects_offsets_that_overflow() {
        // a second section at RVA 0x2000 whose file offset is near the top of u32;
        // the data entry at RVA 0x2100 would wrap when added to it
        let mut image = pe_with_rcdata();
        image[0x46..0x48].copy_from_slice(&2u16.to_le_bytes());
        let s2 = 0x148 + 40;
        image[s2 + 8..s2 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        image[s2 + 12..s2 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        image[s2 + 16..s2 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        image[s2 + 20..s2 + 24].copy_from_slice(&0xFFFF_FF00u32.to_le_bytes());
        image[0x200 + 0x80..0x200 + 0x84].copy_from_slice(&0x2100u32.to_le_bytes());
        assert!(rcdata(&image).unwrap_err().contains("overflows"));
    }
}
