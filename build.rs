fn main() {
    // Compile a tiny C stub providing a weak __isPlatformVersionAtLeast so the
    // prebuilt onnxruntime static archive links on toolchains whose SDK tbd
    // files don't list the symbol. At runtime the real libSystem symbol wins
    // (weak symbols are overridden by strong ones).
    let out = std::env::var("OUT_DIR").unwrap();
    let src = format!("{out}/weakstub.c");
    std::fs::write(&src, "__attribute__((weak)) int __isPlatformVersionAtLeast(int a,int b,int c){(void)a;(void)b;(void)c;return 1;}\n").unwrap();
    let obj = format!("{out}/weakstub.o");
    let status = std::process::Command::new("cc")
        .args(["-c", "-arch", "arm64", &src, "-o", &obj])
        .status()
        .expect("cc");
    assert!(status.success());
    println!("cargo:rustc-link-arg={obj}");
    println!("cargo:rerun-if-changed=build.rs");
}
