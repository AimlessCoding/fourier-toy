
use std::f64::consts;
use plotters::prelude::*;
use rand::prelude::*;
use std::time::Instant;
use rustfft::{FftPlanner, num_complex::Complex};

const SIGNALS: [(f64, f64); 3] = [(10.0, 1.0), (200.0, 1.0), (1000.0, 0.3)];
const NOISE: f64 = 0.0;
const SAMPLE_COUNT: usize = 4096;
const FREQ_COUNT: usize = SAMPLE_COUNT / 2;
const SMOOTHING: i32 = 0;

fn main() {
    let samples = generate_signal();
    draw_array(&samples, (0.0, 1.0), "images/time_domain.png");

    do_dft(&samples);
    do_fft(&samples);
    do_fft_lib(&samples);
}

fn generate_signal() -> [f64; SAMPLE_COUNT] {
    let mut rng = rand::thread_rng();
    let samples_raw: [f64; SAMPLE_COUNT] = core::array::from_fn(|i| {
        let t = i as f64 / SAMPLE_COUNT as f64; 
        let mut signal = 0.0;
        for (freq, strength) in SIGNALS {
            signal += sample_sin(t * freq) * strength;
        }
        let noise: f64 = rng.gen();
        signal + (noise - 0.5) * NOISE
    });

    if SMOOTHING <= 0 {
        return samples_raw;
    }

    let average_scale = 1.0 / (SMOOTHING + 1 - (SMOOTHING % 2)) as f64;
    let sample_count_int = SAMPLE_COUNT as i32;
    core::array::from_fn(|i| {
        let mut val = 0.0;
        for j in (-SMOOTHING / 2)..=(SMOOTHING / 2) {
            let k = i as i32 + j;
            let l = if k < 0 { 
                sample_count_int + k 
            } else if k >= sample_count_int {
                k - sample_count_int
            } else { 
                k 
            };
            val += samples_raw[l as usize] * average_scale;
        }
        val
    })
}

fn sample_sin(t: f64) -> f64 {
    (t * consts::PI * 2.0).sin()
}

fn do_dft(samples: &[f64]) {
    let start = Instant::now();
    let mag_spectrum = dft(samples);
    let duration = start.elapsed();
    println!("Took {:?} to calculate DFT", duration);
    draw_array(&mag_spectrum, (0.0, FREQ_COUNT as f64), "images/dft.png");
}

fn dft(samples: &[f64]) -> Vec<f64> {
    let mut dft = [(0.0, 0.0); SAMPLE_COUNT];

    for i in 0..SAMPLE_COUNT {
        for j in 0..SAMPLE_COUNT {
            let angle = 2.0 * consts::PI * i as f64 * j as f64 / SAMPLE_COUNT as f64;
            dft[i].0 += samples[j] * angle.cos();
            dft[i].1 -= samples[j] * angle.sin();
        }
    }

    dft[0..FREQ_COUNT].iter()
        .map(|x| {
            f64::sqrt(x.0.powi(2) + x.1.powi(2)) / FREQ_COUNT as f64
        })
        .collect()
}

fn do_fft_lib(samples: &[f64]) {
    let fft_start = Instant::now();
    let real_buffer = fft_lib(samples);
    let fft_duration = fft_start.elapsed();
    println!("Took {:?} to calculate AVX FFT", fft_duration);
    draw_array(&real_buffer, (0.0, FREQ_COUNT as f64), "images/fft_avx.png");
}

fn fft_lib(samples: &[f64]) -> Vec<f64> {
    let mut fft_planner = FftPlanner::<f64>::new();
    let fft = fft_planner.plan_fft_forward(SAMPLE_COUNT);
    let mut buffer: Vec<Complex<f64>> = samples.iter()
        .map(|&x| Complex::new(x, 0.0))
        .collect();
    fft.process(&mut buffer);

    buffer[0..FREQ_COUNT].iter()
        .map(|x| {
            f64::sqrt(x.re.powi(2) + x.im.powi(2)) / (FREQ_COUNT as f64)
        })
        .collect()
}

fn do_fft(samples: &[f64]) {
    let start = Instant::now();
    let spectrum = fft(samples);
    let real_buffer: Vec<f64> = spectrum.iter()
        .map(|x| {
            f64::sqrt(x.re.powi(2) + x.im.powi(2)) / (SAMPLE_COUNT as f64)
        })
        .collect();
    let duration = start.elapsed();
    println!("Took {:?} to calculate FFT", duration);
    draw_array(&real_buffer, (0.0, FREQ_COUNT as f64), "images/fft.png");

    let start = Instant::now();
    let reversed_signal = inverse_fft(spectrum);
    let duration = start.elapsed();
    println!("Took {:?} to calculate inverse FFT", duration);
    draw_array(&reversed_signal, (0.0, 1.0), "images/inverse_fft.png");
}

fn fft(samples: &[f64]) -> Vec<Complex<f64>> {
    let signal: Vec<Complex<f64>> = samples.iter()
        .map(|&x| Complex::new(x, 0.0))
        .collect();

    fft_recurse(signal)
    // signal[0..SAMPLE_COUNT].iter()
    //     .map(|x| {
    //         f64::sqrt(x.re.powi(2) + x.im.powi(2)) / (SAMPLE_COUNT as f64)
    //     })
    //     .collect()
}

fn fft_recurse(signal: Vec<Complex<f64>>) -> Vec<Complex<f64>> {
    let len = signal.len();
    if len == 1 {
        return signal;
    }
    
    let len2 = len / 2;
    let mut even: Vec<Complex<f64>> = Vec::with_capacity(len2);
    let mut odd: Vec<Complex<f64>> = Vec::with_capacity(len2);
    for i in 0..len2 {
        even.push(signal[i * 2]);
        odd.push(signal[i * 2 + 1]);
    }

    even = fft_recurse(even);
    odd = fft_recurse(odd);

    let mut spectrum: Vec<Complex<f64>> = vec![Complex::new(0.0, 0.0); len];
    for i in 0..len2  {
        let angle = -2.0 * consts::PI * i as f64 / len as f64;
        let angle_cos = angle.cos();
        let angle_sin = angle.sin();
        let t = Complex::new(
            angle_cos * odd[i].re - angle_sin * odd[i].im, 
            angle_cos * odd[i].im + angle_sin * odd[i].re
        );
        
        spectrum[i] = Complex::new(even[i].re + t.re, even[i].im + t.im);
        spectrum[i + len2] = Complex::new(even[i].re - t.re, even[i].im - t.im);
    }

    return spectrum;
}

fn inverse_fft(spectrum: Vec<Complex<f64>>) -> Vec<f64> {
    let spectrum_complex = spectrum.iter()
        .map(|&x| Complex::new(x.re, -x.im))
        // .rev()
        .collect();
    let signal_complex = inverse_fft_recurse(spectrum_complex);
    signal_complex.iter()
        // .map(|x| f64::sqrt(x.re.powi(2) + x.im.powi(2)) / (FREQ_COUNT as f64))
        .map(|x| x.re + x.im)
        .collect()
}

fn inverse_fft_recurse(spectrum: Vec<Complex<f64>>) -> Vec<Complex<f64>> {
    let len = spectrum.len();
    if len == 1 {
        return spectrum;
    }
    
    // let conjugate_spectrum: Vec<Complex<f64>> = spectrum.iter()
    //     .map(|x| Complex::new(x.re, -x.im))
    //     .collect();
    // let mut reverse_spectrum = conjugate_spectrum.clone();
    // reverse_spectrum.reverse();
    // let restored_spectrum = [conjugate_spectrum, reverse_spectrum].concat();
    // let restored_spectrum = spectrum.iter()
    //     .map(|x| Complex::new(x.re, -x.im))
    //     .rev()
    //     .collect();

    let mut signal = fft_recurse(spectrum);
    signal[0] = signal[len - 1];
    signal
}

fn draw_array(array: &[f64], bounds_x: (f64, f64), filename: &str) {
    let len = array.len();
    if len <= 0 {
        return;
    }
    
    let drawing_area = BitMapBackend::new(filename, (2048, 768))
        .into_drawing_area();
    drawing_area.fill(&WHITE).unwrap();

    let mut bounds_y = (array[0], array[0]);
    array.iter().for_each(|f| bounds_y = (f.min(bounds_y.0), f.max(bounds_y.1)));

    let mut chart = ChartBuilder::on(&drawing_area)
        .set_label_area_size(LabelAreaPosition::Left, 40)
        .set_label_area_size(LabelAreaPosition::Bottom, 40)
        .build_cartesian_2d(bounds_x.0..bounds_x.1, bounds_y.0..bounds_y.1)
        .unwrap();

    let x_range = bounds_x.1 - bounds_x.0;
    chart.configure_mesh().draw().unwrap();
    chart.draw_series(LineSeries::new(
        (0..len).map(|x| { let fx = x as f64 / len as f64; (fx * x_range + bounds_x.0, array[x]) }),
        &RED
    )).unwrap();
}
