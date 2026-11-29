use std::env;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: cargo run --example analyze_cli -- <media_file_path> [out_dir]");
        std::process::exit(1);
    }
    let input = PathBuf::from(&args[1]);
    let out_dir = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| env::temp_dir().join("aerostage_cli_test"));

    let t0 = Instant::now();
    println!("[1/3] Decoding media: {}", input.display());
    let audio = match aerostage_lib::debug_decode_and_analyze(&input, &out_dir) {
        Ok(summary) => summary,
        Err(e) => {
            eprintln!("[ERROR] {e}");
            std::process::exit(1);
        }
    };
    println!("{audio}");
    println!("Total elapsed: {:.2}s", t0.elapsed().as_secs_f32());
}
