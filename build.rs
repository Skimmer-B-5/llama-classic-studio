fn main() {
    println!("cargo:rerun-if-changed=assets/app.rc");
    println!("cargo:rerun-if-changed=assets/icon.ico");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

        if target_env == "gnu" {
            let obj_path = std::path::PathBuf::from(&out_dir).join("app_icon_res.o");
            for bin in ["windres", "x86_64-w64-mingw32-windres"] {
                if let Ok(status) = std::process::Command::new(bin)
                    .args(["assets/app.rc", "-O", "coff", "-o"])
                    .arg(&obj_path)
                    .status()
                    && status.success()
                {
                    println!(
                        "cargo:rustc-link-arg-bin=orchord={}",
                        obj_path.display()
                    );
                    break;
                }
            }
        }
    }
}
