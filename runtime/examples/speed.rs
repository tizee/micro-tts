//! Median time of every step, on one core except for loading.

use std::{env, error::Error, fs, hint::black_box, path::Path, time::Instant};
use tomorin::{RATE, Voice};

fn median<T>(count: usize, mut f: impl FnMut() -> T) -> f64 {
    let mut times: Vec<f64> = (0..count)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            1000.0 * start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[count / 2]
}

fn main() -> Result<(), Box<dyn Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../runs");
    let file = |name| fs::read(root.join(name));
    let (lexicon, acoustic, vocoder) = (file("lexicon.bin")?, file("acoustic/tomorin-text.bin")?, file("vocoder/tomorin.bin")?);
    let voice = Voice::new(&lexicon, &acoustic, &vocoder)?;
    println!("load {:.2} ms", median(30, || Voice::new(&lexicon, &acoustic, &vocoder)));
    for text in env::args().skip(1) {
        let phones = voice.phones(&text)?;
        let mut frames = voice.frames(&phones, 1.0)?;
        frames.breathe();
        let seconds = voice.sound(&frames).len() as f64 / RATE as f64;
        let steps = [
            median(50, || voice.phones(&text)),
            median(50, || voice.frames(&phones, 1.0)),
            median(50, || voice.sound(&frames)),
            median(50, || voice.speak(&text, 1.0)),
        ];
        println!(
            "{seconds:.2} s of sound: text {:.3}, spectrum {:.2}, samples {:.2}, together {:.2} ms, {:.0} times real time",
            steps[0], steps[1], steps[2], steps[3], 1000.0 * seconds / steps[3]
        );
    }
    Ok(())
}
