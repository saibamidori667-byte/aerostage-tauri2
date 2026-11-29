use std::path::PathBuf;

fn main() {
    let model = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("src-tauri/resources/models/basic_pitch_nmp.onnx"));
    match aerostage_lib::debug_inspect_onnx_model(&model) {
        Ok(info) => println!("{info}"),
        Err(e) => {
            eprintln!("[ERROR] {e}");
            std::process::exit(1);
        }
    }
}
