use super::{COUNT, Duration, Memory, Stream, bridge, stream};
use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};

const PRODUCER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-indirect-producer.dxil"));
const SENTINEL: u32 = 0xcafe_beef;
const COUNT_WORD: usize = 0x100 / 4;
const OUTPUT_WORD: usize = 0x200 / 4;
const SEED_WORD: usize = 0x300 / 4;
const RECORDS: [[u32; 3]; 4] = [[3, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]];

#[test]
fn gpu_written_arguments_drive_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_arguments_drive_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let previous_errors = m.errors();

    for (count, expected_groups) in [(0, 0), (3, 7), (u32::MAX, 12), (2, 3)] {
        // Publish only the test input. The shader must write the three
        // indirect inputs (records, count and the consumer's counter).
        memory.words().fill(SENTINEL);
        memory.words()[SEED_WORD] = count;
        let mut list = Stream::default();
        list.dispatch(
            producer.handle,
            producer.threads,
            (0, 0),
            &wrapped.gpu.to_le_bytes(),
            [1, 1, 1],
        );
        list.barrier();
        let command = stream::Indirect::Dispatch {
            pipeline: consumer.handle,
            threads: consumer.threads,
            heaps: (0, 0),
            arguments: &output,
        };
        list.indirect(
            command,
            (wrapped.handle, 0),
            16,
            4,
            Some((wrapped.handle, 0x100)),
            1 << 20,
        );
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error");

        let mut expected = vec![SENTINEL; memory.len / 4];
        for (i, record) in RECORDS.iter().enumerate() {
            expected[4 * i..4 * i + 3].copy_from_slice(record);
        }
        expected[SEED_WORD] = count;
        expected[COUNT_WORD] = count;
        expected[OUTPUT_WORD] = expected_groups;
        for (i, (&actual, &want)) in memory.words().iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "count {count}, word {i}");
        }
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

#[test]
fn gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let previous_errors = m.errors();

    for iter in 0..64u32 {
        // Fill the indirect argument buffer with zero before each submission so
        // an unordered indirect fetch would run 0 groups instead of producer's
        // [3,1,1] + [2,2,1] + [5,1,1] = 12 groups.
        memory.words().fill(0);
        memory.words()[SEED_WORD] = 4;
        let mut list = Stream::default();
        for _ in 0..2 {
            list.dispatch(
                producer.handle,
                producer.threads,
                (0, 0),
                &wrapped.gpu.to_le_bytes(),
                [1, 1, 1],
            );
            list.barrier();
            for off in [0u64, 32, 48] {
                let command = stream::Indirect::Dispatch {
                    pipeline: consumer.handle,
                    threads: consumer.threads,
                    heaps: (0, 0),
                    arguments: &output,
                };
                list.indirect(command, (wrapped.handle, off), 16, 1, None, 1 << 20);
            }
            list.barrier();
        }
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish on iter {iter}"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error on iter {iter}");
        assert_eq!(
            memory.words()[OUTPUT_WORD],
            12,
            "iter {iter}: expected 3+4+5=12 groups from GPU-written single-record uncounted indirect dispatches"
        );
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

/// Arguments written through a span over two wraps and read through one of
/// them, at another GPU address, and the other way round: a wait goes before the first dispatch that
/// reads them (`two_addresses::Order`) and each runs the groups just written.
#[test]
fn arguments_written_at_another_address_are_waited_for() {
    use crate::metal::{memory, two_addresses};
    let Some(m) = bridge("arguments_written_at_another_address_are_waited_for") else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container, false).unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    const HALF: usize = 1 << 16;
    let title = Memory::new(2 * HALF);
    let upper = title.at as u64 + HALF as u64;
    memory::wrap(title.at as usize, HALF);
    memory::wrap(upper as usize, HALF);
    let across = memory::translate(upper - 64, 128).expect("a span");
    let wrap = memory::translate(upper, 12).expect("a wrap");
    assert_ne!(across.handle, wrap.handle, "two buffers over the memory");
    let errors = m.errors();
    let mut order = two_addresses::Order::default();

    // Read where it was written: nothing to wait for. Else once, not again
    // for what is read again.
    let (by_span, by_wrap) = (across.gpu + 64, wrap.gpu);
    for (written, from, waits, rounds) in [(by_span, &across, 0, 1), (by_wrap, &wrap, 0, 1), (by_span, &wrap, 1, 64), (by_wrap, &across, 1, 64)] {
        let output = (written + 0x200).to_le_bytes();
        for round in 0..rounds {
            // Groups an old read finds.
            title.words()[HALF / 4..].fill(1);
            let mut list = Stream::default();
            list.written.push(two_addresses::Written { gpu: written, len: 0x400, step: 0 });
            list.dispatch(producer.handle, producer.threads, (0, 0), &written.to_le_bytes(), [1, 1, 1]);
            list.barrier();
            for _ in 0..2 {
                let (pipeline, threads) = (consumer.handle, consumer.threads);
                let what = stream::Indirect::Dispatch { pipeline, threads, heaps: (0, 0), arguments: &output };
                let at = from.offset + if from.handle == across.handle { 64 } else { 0 };
                list.indirect(what, (from.handle, at), 12, 1, None, 1 << 20);
                list.reads_arguments(1, upper, 12);
            }
            let words = list.sealed().to_vec();
            order.begin(|_| true);
            let found = order.waits(&list, &words);
            assert_eq!(found.len(), waits, "waits");
            let mut ordered = Vec::new();
            two_addresses::append(&mut ordered, &words, &found);
            let serial = m.submit_words(&ordered).unwrap_or_else(|word| panic!("stream rejected at word {word}"));
            assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
            assert_eq!(m.errors(), errors, "GPU command error");
            assert_eq!(title.words()[HALF / 4 + OUTPUT_WORD], 6, "round {round}: two dispatches of the 3 groups just written");
            order.sent(1);
        }
    }
    memory::unwrap(title.at as usize, 2 * HALF);
    m.release(producer.handle);
    m.release(consumer.handle);
}
