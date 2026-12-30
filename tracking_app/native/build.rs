fn main() {
    // Needed only on macOS, a no-op elsewhere.
    pyo3_build_config::add_extension_module_link_args();
}
