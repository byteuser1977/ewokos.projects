fn main() {
    println!("cargo:rerun-if-changed=../../platform/ewokos/osjs_bridge.c");
    println!("cargo:rerun-if-changed=../../platform/ewokos/main_entry.c");
    println!("cargo:rerun-if-changed=../../platform/ewokos/musl_shim.c");
    println!("cargo:rerun-if-changed=../../platform/ewokos/ewok_compat.h");
    println!("cargo:rerun-if-changed=../../platform/ewokos/ewok_rust.ld");
}
