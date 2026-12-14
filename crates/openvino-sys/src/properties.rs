//! One-property bridges for C variadic APIs. The public Rust signatures retain
//! the existing key/value interface; native calls must retain the C varargs ABI.

use crate::{ov_compiled_model_t, ov_core_t, ov_status_e};
use std::os::raw::c_char;

#[cfg(feature = "runtime-linking")]
type CoreSetPropertyFn =
    unsafe extern "C" fn(*const ov_core_t, *const c_char, ...) -> ov_status_e;
#[cfg(feature = "runtime-linking")]
type CompiledSetPropertyFn =
    unsafe extern "C" fn(*const ov_compiled_model_t, ...) -> ov_status_e;

#[cfg(feature = "runtime-linking")]
#[derive(Debug, Default)]
pub(crate) struct PropertySetters {
    core: Option<CoreSetPropertyFn>,
    compiled: Option<CompiledSetPropertyFn>,
}

#[cfg(feature = "runtime-linking")]
impl PropertySetters {
    /// The library must implement OpenVINO's C ABI and outlive these pointers.
    pub(crate) unsafe fn load(library: &libloading::Library) -> Self {
        Self {
            // SAFETY: The symbol types match the native variadic declarations.
            core: unsafe { library.get::<CoreSetPropertyFn>(b"ov_core_set_property\0") }
                .ok()
                .map(|symbol| *symbol),
            compiled: unsafe {
                library.get::<CompiledSetPropertyFn>(b"ov_compiled_model_set_property\0")
            }
            .ok()
            .map(|symbol| *symbol),
        }
    }
}

#[cfg(not(feature = "runtime-linking"))]
mod native {
    use super::{c_char, ov_compiled_model_t, ov_core_t, ov_status_e};

    unsafe extern "C" {
        #[link_name = "ov_core_set_property"]
        pub(super) fn core(core: *const ov_core_t, device: *const c_char, ...) -> ov_status_e;
        #[link_name = "ov_compiled_model_set_property"]
        pub(super) fn compiled(model: *const ov_compiled_model_t, ...) -> ov_status_e;
    }
}

/// Set one device property, preserving the native C variadic calling convention.
///
/// # Panics
///
/// When compiled with `runtime-linking`, panics if the `openvino_c` library or the
/// `ov_core_set_property` symbol has not been loaded.
///
/// # Safety
///
/// `core` must be a live OpenVINO core. `device_name`, `property_key` and
/// `property_value` must point to valid NUL-terminated strings for the call.
/// The native library must have been loaded or linked before calling this API.
pub unsafe fn ov_core_set_property(
    core: *const ov_core_t,
    device_name: *const c_char,
    property_key: *const c_char,
    property_value: *const c_char,
) -> ov_status_e {
    #[cfg(feature = "runtime-linking")]
    {
        crate::generated::with_property_setters(|setters| {
            let set = setters
                .core
                .expect("`openvino_c` function not loaded: `ov_core_set_property`");
            // SAFETY: The caller guarantees pointer validity; the helper holds
            // the library read guard for the entire native call.
            unsafe { set(core, device_name, property_key, property_value) }
        })
    }
    #[cfg(not(feature = "runtime-linking"))]
    {
        // SAFETY: The caller supplies the same native pointer guarantees.
        unsafe { native::core(core, device_name, property_key, property_value) }
    }
}

/// Set one compiled-model property using the native C variadic ABI.
///
/// # Panics
///
/// When compiled with `runtime-linking`, panics if the `openvino_c` library or the
/// `ov_compiled_model_set_property` symbol has not been loaded.
///
/// # Safety
///
/// `compiled_model` must be a live compiled model. `property_key` and
/// `property_value` must point to valid NUL-terminated strings for the call.
/// The native library must have been loaded or linked before calling this API.
pub unsafe fn ov_compiled_model_set_property(
    compiled_model: *const ov_compiled_model_t,
    property_key: *const c_char,
    property_value: *const c_char,
) -> ov_status_e {
    #[cfg(feature = "runtime-linking")]
    {
        crate::generated::with_property_setters(|setters| {
            let set = setters.compiled.expect(
                "`openvino_c` function not loaded: `ov_compiled_model_set_property`",
            );
            // SAFETY: The caller guarantees pointer validity; the library stays
            // loaded until the native function returns.
            unsafe { set(compiled_model, property_key, property_value) }
        })
    }
    #[cfg(not(feature = "runtime-linking"))]
    {
        // SAFETY: The caller supplies the same native pointer guarantees.
        unsafe { native::compiled(compiled_model, property_key, property_value) }
    }
}
