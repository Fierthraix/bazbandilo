use std::env;
use std::ffi::CString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Mutex;

use util::ber::{ber_bfsk, ber_bpsk, ber_qam, ber_qpsk};

use convert_case::{Case, Casing};
use kdam::{BarExt, par_tqdm};
use num_complex::Complex;
use pyo3::prelude::*;
use pyo3::types::IntoPyDict;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[macro_use]
mod util;

use bazbandilo::{
    awgn,
    cdma::{rx_cdma_bpsk_signal, rx_cdma_qpsk_signal, tx_cdma_bpsk_signal, tx_cdma_qpsk_signal},
    csk::{rx_csk_signal, tx_csk_signal},
    css::{rx_css_signal, tx_css_signal},
    dcsk::{rx_dcsk_signal, rx_qcsk_signal, tx_dcsk_signal, tx_qcsk_signal},
    fh_ofdm_dcsk::{rx_fh_ofdm_dcsk_signal, tx_fh_ofdm_dcsk_signal},
    fsk::{rx_bfsk_signal, tx_bfsk_signal},
    hadamard::HadamardMatrix,
    linspace,
    ofdm::{rx_ofdm_signal, tx_ofdm_signal},
    psk::{rx_bpsk_signal, rx_qpsk_signal, tx_bpsk_signal, tx_qpsk_signal},
    qam::{rx_qam_signal, tx_qam_signal},
    random_bits, undb,
};

#[derive(Serialize, Deserialize, Debug)]
struct BitErrorResults {
    name: String,
    bers: Vec<f64>,
    snrs: Vec<f64>,
}

struct BitErrorTest<'a> {
    name: String,
    snrs: Vec<f64>,
    calc_ber_fn: &'a dyn Fn(&[f64]) -> Vec<f64>,
}

impl BitErrorTest<'_> {
    fn calc_bers(self) -> BitErrorResults {
        let bers: Vec<f64> = (self.calc_ber_fn)(&self.snrs);
        let snrs = self.snrs[..bers.len()].to_vec();
        BitErrorResults {
            name: self.name,
            bers,
            snrs,
        }
    }
}

const NUM_SAMPLES: usize = 65536;
const NUM_BITS: usize = 65536;
const NUM_ERRORS: usize = 100_000;
// const NUM_ERRORS: usize = 1000;
// const BER_CUTOFF: f64 = 1e-4;
const BER_CUTOFF: f64 = 1e-5;

macro_rules! BitErrorTest {
    ($name:expr, $tx_fn:expr, $rx_fn:expr, $snrs:expr) => {{
        BitErrorTest {
            name: String::from($name),
            snrs: $snrs.clone(),
            calc_ber_fn: &|snrs: &[f64]| {
                // Create a progress bar.
                let mut pb = par_tqdm!(total = $snrs.len());
                pb.refresh().unwrap();
                pb.set_description($name);
                let pb = Mutex::new(pb);

                let (energy_signal, num_samples, _) = energy_samples_bits!($tx_fn, NUM_SAMPLES);
                // let eb = eb!($tx_fn, $rx_fn, NUM_BITS);

                let mut bers: Vec<f64> = Vec::with_capacity(snrs.len());
                let n0s = snrs
                    .iter()
                    .map(|snr| (energy_signal / (2f64 * num_samples as f64 * snr)).sqrt());
                // let n0s = snrs.iter().map(|snr| (eb / (2f64 * snr)).sqrt());

                for n0 in n0s {
                    let mut errors = 0;
                    let mut num_total_bits = 0;
                    let mut curr_ber = 0.5;

                    while errors < NUM_ERRORS && curr_ber >= BER_CUTOFF {
                        let parallel = num_cpus::get();
                        errors += (0..parallel)
                            .into_par_iter()
                            .map(|_| {
                                let data = random_bits(NUM_BITS);
                                let tx_signal = $tx_fn(data.iter().cloned());
                                let rx_signal = $rx_fn(awgn(tx_signal, n0));

                                rx_signal
                                    .zip(data.iter())
                                    .map(|(r_i, &d_i)| if d_i == r_i { 0 } else { 1 })
                                    .sum::<usize>()
                            })
                            .sum::<usize>();

                        num_total_bits += parallel * NUM_BITS;
                        curr_ber = errors as f64 / num_total_bits as f64;
                    }

                    let mut pb = pb.lock().unwrap();
                    pb.update(1).unwrap();
                    bers.push(curr_ber);
                    if curr_ber <= BER_CUTOFF {
                        break;
                    }
                }

                println!("Finished with {}.", $name);

                bers
            },
        }
    }};
}

#[test]
fn main() {
    // let snrs_db: Vec<f64> = linspace(-45f64, 12f64, 15).collect();
    // let snrs_db: Vec<f64> = linspace(-45f64, 12f64, 150).collect();
    let snr_min = env::var("BER_SNR_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(-20f64);
    let snr_max = env::var("BER_SNR_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(20f64);
    let snr_count = env::var("BER_SNR_COUNT").ok().and_then(|s| s.parse().ok()).unwrap_or(150usize);
    let snrs_db: Vec<f64> = linspace(snr_min, snr_max, snr_count).collect();

    let snrs: Vec<f64> = snrs_db.iter().cloned().map(undb).collect();

    let h_16 = HadamardMatrix::new(16);
    let h_32 = HadamardMatrix::new(32);
    let h_64 = HadamardMatrix::new(64);
    let key_16 = h_16.key(2);
    let key_32 = h_32.key(2);
    let key_64 = h_64.key(2);

    let harness = [
        // PSK
        BitErrorTest!("BPSK", tx_bpsk_signal, rx_bpsk_signal, snrs),
        BitErrorTest!("QPSK", tx_qpsk_signal, rx_qpsk_signal, snrs),
        // CDMA
        BitErrorTest!(
            "CDMA-BPSK-16",
            |m| tx_cdma_bpsk_signal(m, key_16),
            |s| rx_cdma_bpsk_signal(s, key_16),
            snrs
        ),
        BitErrorTest!(
            "CDMA-QPSK-16",
            |m| tx_cdma_qpsk_signal(m, key_16),
            |s| rx_cdma_qpsk_signal(s, key_16),
            snrs
        ),
        BitErrorTest!(
            "CDMA-QPSK-32",
            |m| tx_cdma_qpsk_signal(m, key_32),
            |s| rx_cdma_qpsk_signal(s, key_32),
            snrs
        ),
        BitErrorTest!(
            "CDMA-QPSK-64",
            |m| tx_cdma_qpsk_signal(m, key_64),
            |s| rx_cdma_qpsk_signal(s, key_64),
            snrs
        ),
        // QAM
        // BitErrorTest!(
        //     "4QAM",
        //     |m| tx_qam_signal(m, 4),
        //     |s| rx_qam_signal(s, 4),
        //     snrs
        // ),
        BitErrorTest!(
            "16QAM",
            |m| tx_qam_signal(m, 16),
            |s| rx_qam_signal(s, 16),
            snrs
        ),
        BitErrorTest!(
            "64QAM",
            |m| tx_qam_signal(m, 64),
            |s| rx_qam_signal(s, 64),
            snrs
        ),
        // BitErrorTest!(
        //     "1024QAM",
        //     |m| tx_qam_signal(m, 1024),
        //     |s| rx_qam_signal(s, 1024),
        //     snrs
        // ),
        // BFSK
        BitErrorTest!(
            "BFSK-16",
            |m| tx_bfsk_signal(m, 16),
            |s| rx_bfsk_signal(s, 16),
            snrs
        ),
        BitErrorTest!(
            "BFSK-32",
            |m| tx_bfsk_signal(m, 32),
            |s| rx_bfsk_signal(s, 32),
            snrs
        ),
        BitErrorTest!(
            "BFSK-64",
            |m| tx_bfsk_signal(m, 64),
            |s| rx_bfsk_signal(s, 64),
            snrs
        ),
        // OFDM
        BitErrorTest!(
            "OFDM-BPSK-16",
            |m| tx_ofdm_signal(tx_bpsk_signal(m), 16, 0),
            |s| rx_bpsk_signal(rx_ofdm_signal(s, 16, 0)),
            snrs
        ),
        BitErrorTest!(
            "OFDM-QPSK-16",
            |m| tx_ofdm_signal(tx_qpsk_signal(m), 16, 0),
            |s| rx_qpsk_signal(rx_ofdm_signal(s, 16, 0)),
            snrs
        ),
        BitErrorTest!(
            "OFDM-BPSK-64",
            |m| tx_ofdm_signal(tx_bpsk_signal(m), 64, 0),
            |s| rx_bpsk_signal(rx_ofdm_signal(s, 64, 0)),
            snrs
        ),
        BitErrorTest!(
            "OFDM-QPSK-64",
            |m| tx_ofdm_signal(tx_qpsk_signal(m), 64, 0),
            |s| rx_qpsk_signal(rx_ofdm_signal(s, 64, 0)),
            snrs
        ),
        // Chirp Spread Spectrum
        BitErrorTest!(
            "CSS-16",
            |m| tx_css_signal(m, 16),
            |s| rx_css_signal(s, 16),
            snrs
        ),
        BitErrorTest!(
            "CSS-64",
            |m| tx_css_signal(m, 64),
            |s| rx_css_signal(s, 64),
            snrs
        ),
        // BitErrorTest!(
        //     "CSS-128",
        //     |m| tx_css_signal(m, 128),
        //     |s| rx_css_signal(s, 128),
        //     snrs
        // ),
        // CSK
        BitErrorTest!("CSK", tx_csk_signal, rx_csk_signal, snrs),
        BitErrorTest!("DCSK", tx_dcsk_signal, rx_dcsk_signal, snrs),
        BitErrorTest!("QCSK", tx_qcsk_signal, rx_qcsk_signal, snrs),
        // FH-OFDM-DCSK
        BitErrorTest!(
            "FH-OFDM-DCSK",
            tx_fh_ofdm_dcsk_signal,
            rx_fh_ofdm_dcsk_signal,
            snrs
        ),
    ];

    let only: Option<Vec<String>> = env::var("BER_ONLY")
        .ok()
        .map(|s| s.split(',').map(|part| part.trim().to_string()).filter(|part| !part.is_empty()).collect());
    let output_path = env::var("BER_OUTPUT").unwrap_or_else(|_| String::from("/tmp/bers.json"));

    let bers: Vec<BitErrorResults> = {
        let mut results = Vec::with_capacity(harness.len());
        for modulation in harness {
            if only.as_ref().is_some_and(|names| !names.iter().any(|name| name == &modulation.name)) {
                continue;
            }
            let result = modulation.calc_bers();
            results.push(result);
            {
                // Save the results to a JSON file.
                let file = File::create(&output_path).unwrap();
                let mut writer = BufWriter::new(file);
                serde_json::to_writer(&mut writer, &results).unwrap();
                writer.flush().unwrap();
                println!("Saved {}", output_path);
            }
        }
        results
    };

    let theory_bers = [
        ("BPSK", bers!(ber_bpsk, snrs)),
        ("QPSK", bers!(ber_qpsk, snrs)),
        ("FSK", bers!(ber_bfsk, snrs)),
        ("16QAM", bers!(|snr| ber_qam(snr, 16), snrs)),
    ];

    Python::attach(|py| {
        let matplotlib = py.import("matplotlib").unwrap();
        let plt = py.import("matplotlib.pyplot").unwrap();
        let locals = [("matplotlib", matplotlib), ("plt", plt)]
            .into_py_dict(py)
            .unwrap();

        locals.set_item("snrs", &snrs).unwrap();
        locals.set_item("snrs_db", &snrs_db).unwrap();

        let (fig, axes): (Bound<'_, PyAny>, Bound<'_, PyAny>) = py
            .eval(
                &CString::new("plt.subplots(1)").unwrap(),
                None,
                Some(&locals),
            )
            .unwrap()
            .extract()
            .unwrap();

        locals.set_item("fig", fig).unwrap();
        locals.set_item("axes", axes).unwrap();

        // Plot the BER.
        for ber_result in bers.iter() {
            let py_name = format!("bers_{}", ber_result.name).to_case(Case::Snake);
            locals.set_item(&py_name, &ber_result.bers).unwrap();
            py.eval(
                &CString::new(format!(
                    "axes.plot(snrs_db[:len({})], {}, label='{}')",
                    py_name, py_name, ber_result.name
                ))
                .unwrap(),
                None,
                Some(&locals),
            )
            .unwrap();
        }
        locals
            .set_item("bpsk_theory", theory_bers[0].1.clone())
            .unwrap();

        for line in [
            // "axes.plot(snrs_db, bpsk_theory, label='BPSK Theoretical')",
            CString::new("axes.legend(loc='best')").unwrap(),
            CString::new("axes.set_yscale('log')").unwrap(),
            CString::new("axes.set_xlabel('SNR (dB)')").unwrap(),
            CString::new("axes.set_ylabel('BER')").unwrap(),
            CString::new("plt.show()").unwrap(),
        ] {
            py.eval(&line, None, Some(&locals)).unwrap();
        }
    });
}
