use std::{env, path::PathBuf, process::Command};

fn main() {
    for file in ["kernels/Cargo.toml", "kernels/Cargo.lock", "kernels/src"] {
        println!("cargo:rerun-if-changed={file}");
    }
    for key in ["MGIP_GFX1100_GPU_TOOLCHAIN", "ROCM_LLVM_BIN"] {
        println!("cargo:rerun-if-env-changed={key}");
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lld = env::var_os("ROCM_LLVM_BIN")
        .map(|dir| PathBuf::from(dir).join("ld.lld"))
        .unwrap_or_else(|| {
            ["/opt/rocm/llvm/bin/ld.lld", "/usr/lib/rocm/llvm/bin/ld.lld"]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| p.exists())
                .unwrap_or_else(|| PathBuf::from("ld.lld"))
        });
    let obj = out.join("kernels.o");

    // Compile the no_std kernel crate with nightly so the host crate can stay on stable.
    let status = Command::new("rustup")
        .arg("run")
        .arg(env::var("MGIP_GFX1100_GPU_TOOLCHAIN").unwrap_or_else(|_| "nightly".into()))
        .args([
            "cargo",
            "rustc",
            "--locked",
            "--release",
            "--target",
            "amdgcn-amd-amdhsa",
            "-Zbuild-std=core",
            "--target-dir",
        ])
        .arg(out.join("gpu"))
        .arg("--")
        .arg(format!("--emit=obj={}", obj.display()))
        // Clear host compiler wrappers (e.g. clippy-driver) so build-std uses the nightly sysroot.
        .env_remove("RUSTC")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTDOC")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env("RUSTFLAGS", "-Ctarget-cpu=gfx1100")
        .current_dir("kernels")
        .status()
        .expect("rustup required");
    assert!(
        status.success(),
        "device build failed: install nightly with rust-src"
    );

    assert!(
        Command::new(lld)
            .args(["-shared", "--no-undefined"])
            .arg(obj)
            .arg("-o")
            .arg(out.join("mgip.hsaco"))
            .status()
            .unwrap()
            .success()
    );
}
