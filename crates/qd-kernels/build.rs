fn main() {
    println!("cargo:rerun-if-env-changed=QD_CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");

    if let Ok(dir) = std::env::var("QD_CUDA_LIB_DIR") {
        println!("cargo:rerun-if-changed={}/libqd_cuda.a", dir);
        println!("cargo:rustc-link-search=native={}", dir);
        println!("cargo:rustc-link-lib=static=qd_cuda");
        let cuda_lib = std::env::var("CUDA_LIB_DIR").unwrap_or_else(|_| "/usr/lib/x86_64-linux-gnu".into());
        println!("cargo:rustc-link-search=native={}", cuda_lib);
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=gomp");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-cfg=feature=\"cuda_linked\"");
    }
}
