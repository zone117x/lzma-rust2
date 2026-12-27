#![cfg(all(feature = "std", feature = "encoder"))]

use std::{
    io::{Read, Write},
    num::NonZeroU64,
};

use lzma_rust2::{
    EncodeMode, Lzma2Options, Lzma2Reader, Lzma2Writer, Lzma2WriterMt, LzmaOptions, LzmaReader,
    LzmaWriter, MfType,
};

/// Lines with numbers and words that come again, with a stretch in between that does not compress.
fn text(len: usize) -> Vec<u8> {
    let words = ["window", "match", "distance", "literal", "tree", "price"];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut data = Vec::with_capacity(len + 5000);
    while data.len() < len {
        let number = next();
        if number % 1000 == 0 {
            data.extend((0..4096).map(|_| next() as u8));
        }
        let word = words[(number >> 32) as usize % words.len()];
        data.extend_from_slice(format!("{word} {}\n", number % 5000).as_bytes());
    }
    data.truncate(len);
    data
}

fn options(dict_size: u32, nice_len: u32, mode: EncodeMode) -> LzmaOptions {
    LzmaOptions {
        dict_size,
        nice_len,
        mode,
        mf: MfType::Bt4,
        ..LzmaOptions::with_preset(6)
    }
}

fn lzma(data: &[u8], options: &LzmaOptions, piece: usize) -> Vec<u8> {
    let mut writer = LzmaWriter::new_no_header(Vec::new(), options, true).unwrap();
    for piece in data.chunks(piece) {
        writer.write_all(piece).unwrap();
    }
    writer.finish().unwrap()
}

fn unlzma(packed: &[u8], options: &LzmaOptions, len: usize) -> Vec<u8> {
    let mut reader = LzmaReader::new(
        packed,
        u64::MAX,
        options.lc,
        options.lp,
        options.pb,
        options.dict_size,
        options.preset_dict.as_deref(),
    )
    .unwrap();
    let mut data = Vec::with_capacity(len);
    reader.read_to_end(&mut data).unwrap();
    data
}

#[test]
fn the_output_does_not_depend_on_the_threads_or_on_the_size_of_the_writes() {
    let data = text(3_000_000);
    for (dict_size, nice_len, mode) in [
        (1 << 16, 32, EncodeMode::Normal),
        (1 << 20, 64, EncodeMode::Normal),
        (8 << 20, 273, EncodeMode::Fast),
    ] {
        let mut options = options(dict_size, nice_len, mode);
        let expected = lzma(&data, &options, data.len());
        assert!(unlzma(&expected, &options, data.len()) == data);
        for (threads, piece) in [
            (0, 1 << 20),
            (1, 777),
            (2, data.len()),
            (3, 65_536),
            (8, 10_001),
        ] {
            options.threads = threads;
            let packed = lzma(&data, &options, piece);
            assert!(packed == expected, "{threads} threads, writes of {piece}");
        }
    }
}

#[test]
fn a_preset_dictionary_gives_the_same_output_with_more_threads() {
    let data = text(2_000_000);
    let (dictionary, data) = data.split_at(300_000);
    for dict_size in [1 << 16, 1 << 20] {
        let mut options = options(dict_size, 32, EncodeMode::Normal);
        options.preset_dict = Some(dictionary.to_vec());
        let expected = lzma(data, &options, data.len());
        assert!(unlzma(&expected, &options, data.len()) == data);
        options.threads = 4;
        assert!(lzma(data, &options, 100_000) == expected);
    }
}

#[test]
fn flushes_and_chunks_give_the_same_output_with_more_threads() {
    let data = text(3_000_000);
    let write = |threads| {
        let mut lzma_options = options(1 << 18, 32, EncodeMode::Normal);
        lzma_options.threads = threads;
        let mut writer = Lzma2Writer::new(
            Vec::new(),
            Lzma2Options {
                lzma_options,
                chunk_size: NonZeroU64::new(1_100_000),
            },
        );
        for (index, piece) in data.chunks(123_457).enumerate() {
            writer.write_all(piece).unwrap();
            if index % 3 == 0 {
                writer.flush().unwrap();
            }
        }
        writer.finish().unwrap()
    };
    let expected = write(1);
    let mut unpacked = Vec::new();
    Lzma2Reader::new(expected.as_slice(), 1 << 18, None)
        .read_to_end(&mut unpacked)
        .unwrap();
    assert!(unpacked == data);
    for threads in [2, 8] {
        assert!(write(threads) == expected, "{threads} threads");
    }
}

#[test]
fn workers_without_a_chunk_help_the_others_and_the_output_stays_the_same() {
    let data = text(5_000_000);
    let write = |workers| {
        let options = Lzma2Options {
            lzma_options: options(1 << 20, 32, EncodeMode::Normal),
            chunk_size: NonZeroU64::new(2_000_000),
        };
        let mut writer = Lzma2WriterMt::new(Vec::new(), options, workers).unwrap();
        writer.write_all(&data).unwrap();
        writer.finish().unwrap()
    };
    let expected = write(1);
    for workers in [2, 3, 5, 12] {
        assert!(write(workers) == expected, "{workers} workers");
    }
}

#[test]
fn one_chunk_on_several_workers_gives_the_output_of_the_writer_for_one_thread() {
    let data = text(1_500_001);
    let options = |chunk_size| Lzma2Options {
        lzma_options: options(1 << 20, 64, EncodeMode::Normal),
        chunk_size,
    };
    let mut writer = Lzma2Writer::new(Vec::new(), options(None));
    writer.write_all(&data).unwrap();
    // The other writer flushes each chunk, which leaves out matches in the last bytes.
    writer.flush().unwrap();
    let expected = writer.finish().unwrap();
    let mut writer = Lzma2WriterMt::new(Vec::new(), options(NonZeroU64::new(4 << 20)), 4).unwrap();
    writer.write_all(&data).unwrap();
    assert!(writer.finish().unwrap() == expected);
}

#[test]
fn a_writer_can_be_dropped_while_other_threads_work_for_it() {
    let data = text(3_000_000);
    let mut options = options(1 << 20, 32, EncodeMode::Normal);
    options.threads = 4;
    for len in [0, 1, 100_000, 1_500_000, data.len()] {
        let mut writer = LzmaWriter::new_no_header(Vec::new(), &options, true).unwrap();
        writer.write_all(&data[..len]).unwrap();
        drop(writer);
    }
}

#[test]
fn an_error_of_the_output_ends_the_writer() {
    struct Full(usize);

    impl Write for Full {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 = (self.0.checked_sub(buf.len())).ok_or(std::io::ErrorKind::StorageFull)?;
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let data = text(3_000_000);
    let mut options = options(1 << 20, 32, EncodeMode::Normal);
    options.threads = 4;
    let mut writer = LzmaWriter::new_no_header(Full(100_000), &options, true).unwrap();
    let error = writer.write_all(&data).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::StorageFull);
}
