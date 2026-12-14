# openvino

The [openvino] crate provides high-level, ergonomic, safe Rust bindings to OpenVINO™. See the
repository [README] for more information, including instructions for configuring this crate at build
time.

[openvino]: https://crates.io/crates/openvino
[README]: https://github.com/intel/openvino-rs

Device and compiled-model property setters preserve OpenVINO's C variadic ABI
through typed, single-property bridges in `openvino-sys`. This is required on
Apple ARM64, where trailing variadic arguments use a different calling convention
from fixed arguments. The safe `set_property` / `set_properties` APIs are unchanged.

With a compatible OpenVINO CPU runtime installed, run the native regressions with
`cargo test -p openvino --test properties --features runtime-linking` and
`cargo test -p openvino --test properties` (ordinary dynamic linking).
