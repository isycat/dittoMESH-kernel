use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let zig_dir = if manifest_dir.join("zig").is_dir() {
        manifest_dir.join("zig")
    } else {
        workspace_root.join("zig")
    };
    let zig_root = zig_dir.join("lib.zig");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let mut newest_zig_src = SystemTime::UNIX_EPOCH;
    for entry in std::fs::read_dir(&zig_dir).expect("zig/ directory missing") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("zig") {
            println!("cargo:rerun-if-changed={}", path.display());
            if let Ok(meta) = path.metadata()
                && let Ok(modified) = meta.modified()
                && modified > newest_zig_src
            {
                newest_zig_src = modified;
            }
        }
    }
    println!("cargo:rerun-if-env-changed=ZIG");
    println!("cargo:rerun-if-env-changed=DITTOMESH_ZIG_LIB");
    println!("cargo:rerun-if-env-changed=DITTOMESH_CPU");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let lib_filename = if target_os == "windows" && target_env == "msvc" {
        "dittomesh_zig.lib"
    } else {
        "libdittomesh_zig.a"
    };

    // Fast path: reuse an explicit or up-to-date prebuilt Zig static library if available.
    if let Ok(explicit_lib) = env::var("DITTOMESH_ZIG_LIB") {
        let p = PathBuf::from(explicit_lib);
        assert!(p.is_file(), "DITTOMESH_ZIG_LIB does not exist: {}", p.display());
        println!("cargo:rerun-if-changed={}", p.display());
        println!("cargo:rustc-link-search=native={}", p.parent().unwrap().display());
        println!("cargo:rustc-link-lib=static=dittomesh_zig");
        return;
    }

    let prebuilt = workspace_root.join("zig-out").join(lib_filename);
    if target_arch != "wasm32"
        && prebuilt.is_file()
        && let Ok(meta) = prebuilt.metadata()
        && let Ok(modified) = meta.modified()
        && modified >= newest_zig_src
    {
        println!("cargo:rerun-if-changed={}", prebuilt.display());
        println!(
            "cargo:rustc-link-search=native={}",
            prebuilt.parent().unwrap().display()
        );
        println!("cargo:rustc-link-lib=static=dittomesh_zig");
        return;
    }

    let zig_exe = find_zig().expect(
        "Zig 0.16+ compiler not found. Set ZIG=/path/to/zig or install Zig on PATH.",
    );

    let zig_target = match (target_arch.as_str(), target_os.as_str(), target_env.as_str()) {
        ("x86_64", "windows", "msvc") => "x86_64-windows-msvc",
        ("x86_64", "windows", "gnu") => "x86_64-windows-gnu",
        ("aarch64", "windows", "msvc") => "aarch64-windows-msvc",
        ("x86_64", "linux", "gnu") => "x86_64-linux-gnu.2.28",
        ("x86_64", "linux", "musl") => "x86_64-linux-musl",
        ("aarch64", "linux", "gnu") => "aarch64-linux-gnu.2.28",
        ("aarch64", "macos", _) => "aarch64-macos-none",
        ("x86_64", "macos", _) => "x86_64-macos-none",
        ("aarch64", "ios", "sim") => "aarch64-ios-simulator",
        ("aarch64", "ios", _) => "aarch64-ios",
        ("aarch64", "android", _) => "aarch64-linux-android",
        ("x86_64", "android", _) => "x86_64-linux-android",
        ("wasm32", _, _) => "wasm32-freestanding",
        other => panic!("Unsupported Rust->Zig target triple: {:?}", other),
    };

    let out_lib = out_dir.join(lib_filename);
    let zig_cache = out_dir.join("zig-cache");
    let zig_global_cache = out_dir.join("zig-global-cache");
    let _ = std::fs::create_dir_all(&zig_cache);
    let _ = std::fs::create_dir_all(&zig_global_cache);

    let mut cmd = Command::new(&zig_exe);
    cmd.arg("build-lib")
        .arg(&zig_root)
        .arg("-static")
        .arg("-OReleaseFast")
        .arg("-target")
        .arg(zig_target)
        .arg("--name")
        .arg("dittomesh_zig")
        .arg(format!("-femit-bin={}", out_lib.display()))
        .arg("--cache-dir")
        .arg(&zig_cache)
        .arg("--global-cache-dir")
        .arg(&zig_global_cache);

    if target_os != "windows" && target_arch != "wasm32" {
        cmd.arg("-fPIC");
    }

    if let Ok(mcpu) = env::var("DITTOMESH_CPU") {
        cmd.arg(format!("-mcpu={mcpu}"));
    } else if target_arch == "x86_64" && target_os != "macos" {
        cmd.arg("-mcpu=x86_64_v3");
    }

    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("Failed to launch zig at {}: {e}", zig_exe.display()));
    assert!(status.success(), "zig build-lib failed with status {status}");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dittomesh_zig");
}

fn find_zig() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("ZIG") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }

    let exe_name = if cfg!(windows) { "zig.exe" } else { "zig" };

    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let home_path = Path::new(&home);
        let candidates = [
            home_path.join(".gradle/caches/moonshine/zig/0.16.0/windows-x86_64/zig.exe"),
            home_path.join(".gradle/caches/moonshine/zig/0.16.0/linux-x86_64/zig"),
            home_path.join(".gradle/caches/moonshine/zig/0.16.0/macos-aarch64/zig"),
            home_path.join(".gradle/caches/ktox/zig-toolchain/0.16.0-x86_64-windows/zig.exe"),
        ];
        for c in candidates {
            if c.is_file() {
                return Some(c);
            }
        }
    }

    None
}
