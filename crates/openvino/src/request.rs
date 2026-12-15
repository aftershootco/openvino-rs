use crate::tensor::Tensor;
use crate::{cstr, drop_using_function, try_unsafe, util::Result};
use openvino_sys::{
    ov_infer_request_cancel, ov_infer_request_free, ov_infer_request_get_input_tensor,
    ov_infer_request_get_output_tensor, ov_infer_request_get_output_tensor_by_index,
    ov_infer_request_get_tensor, ov_infer_request_infer, ov_infer_request_set_input_tensor,
    ov_infer_request_set_input_tensor_by_index, ov_infer_request_set_output_tensor,
    ov_infer_request_set_output_tensor_by_index, ov_infer_request_set_tensor,
    ov_infer_request_start_async, ov_infer_request_t, ov_infer_request_wait_for,
};
use openvino_sys::{
    ov_infer_request_get_profiling_info, ov_profiling_info_list_free, ov_profiling_info_list_t,
    ov_profiling_info_t_Status,
};

/// Whether a node ran, per [`InferRequest::get_profiling_info`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilingStatus {
    /// The node was not executed.
    NotRun,
    /// The node was optimized out during graph optimization.
    OptimizedOut,
    /// The node was executed.
    Executed,
}

/// Performance counters for one node of the compiled model.
#[derive(Debug, Clone)]
pub struct ProfilingInfo {
    /// Whether the node ran.
    pub status: ProfilingStatus,
    /// Wall-clock time the node took, in microseconds.
    pub real_time_us: i64,
    /// Host CPU time the node took, in microseconds.
    pub cpu_time_us: i64,
    /// Name of the node.
    pub node_name: String,
    /// Kernel that ran it, including its precision (e.g. `jit_avx2_f32`).
    pub exec_type: String,
    /// Operator type, e.g. `Convolution`.
    pub node_type: String,
}

fn c_string(ptr: *const std::os::raw::c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

/// See
/// [`ov_infer_request_t`](https://docs.openvino.ai/2024/api/c_cpp_api/group__ov__infer__request__c__api.html).
pub struct InferRequest {
    ptr: *mut ov_infer_request_t,
}
drop_using_function!(InferRequest, ov_infer_request_free);

unsafe impl Send for InferRequest {}
unsafe impl Sync for InferRequest {}

impl InferRequest {
    /// Per-node performance counters of the last inference. The model must be
    /// compiled with profiling on ([`crate::RwPropertyKey::EnableProfiling`]).
    pub fn get_profiling_info(&self) -> Result<Vec<ProfilingInfo>> {
        let mut list = ov_profiling_info_list_t {
            profiling_infos: std::ptr::null_mut(),
            size: 0,
        };
        try_unsafe!(ov_infer_request_get_profiling_info(
            self.ptr,
            std::ptr::addr_of_mut!(list)
        ))?;
        let infos = if list.profiling_infos.is_null() {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(list.profiling_infos, list.size) }
                .iter()
                .map(|info| ProfilingInfo {
                    status: match info.status {
                        ov_profiling_info_t_Status::NOT_RUN => ProfilingStatus::NotRun,
                        ov_profiling_info_t_Status::OPTIMIZED_OUT => ProfilingStatus::OptimizedOut,
                        ov_profiling_info_t_Status::EXECUTED => ProfilingStatus::Executed,
                    },
                    real_time_us: info.real_time,
                    cpu_time_us: info.cpu_time,
                    node_name: c_string(info.node_name),
                    exec_type: c_string(info.exec_type),
                    node_type: c_string(info.node_type),
                })
                .collect()
        };
        unsafe { ov_profiling_info_list_free(std::ptr::addr_of_mut!(list)) };
        Ok(infos)
    }

    /// Create a new [`InferRequest`] from [`ov_infer_request_t`].
    #[inline]
    pub(crate) fn from_ptr(ptr: *mut ov_infer_request_t) -> Self {
        Self { ptr }
    }

    /// Assign a [`Tensor`] to the input on the model.
    pub fn set_tensor(&mut self, name: &str, tensor: &Tensor) -> Result<()> {
        let name = cstr!(name);
        try_unsafe!(ov_infer_request_set_tensor(
            self.ptr,
            name.as_ptr(),
            tensor.as_ptr()
        ))?;
        Ok(())
    }

    /// Retrieve a [`Tensor`] from the output on the model.
    pub fn get_tensor(&self, name: &str) -> Result<Tensor> {
        let name = cstr!(name);
        let mut tensor = std::ptr::null_mut();
        try_unsafe!(ov_infer_request_get_tensor(
            self.ptr,
            name.as_ptr(),
            std::ptr::addr_of_mut!(tensor)
        ))?;
        Ok(Tensor::from_ptr(tensor))
    }

    /// Get an input tensor from the model with only one input tensor.
    pub fn get_input_tensor(&self) -> Result<Tensor> {
        let mut tensor = std::ptr::null_mut();
        try_unsafe!(ov_infer_request_get_input_tensor(
            self.ptr,
            std::ptr::addr_of_mut!(tensor)
        ))?;
        Ok(Tensor::from_ptr(tensor))
    }

    /// Set an input tensor for infer models with single input.
    pub fn set_input_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        try_unsafe!(ov_infer_request_set_input_tensor(self.ptr, tensor.as_ptr()))
    }

    /// Assing an input [`Tensor`] to the model by its index.
    pub fn set_input_tensor_by_index(&mut self, index: usize, tensor: &Tensor) -> Result<()> {
        try_unsafe!(ov_infer_request_set_input_tensor_by_index(
            self.ptr,
            index,
            tensor.as_ptr()
        ))?;
        Ok(())
    }

    /// Retrieve an output [`Tensor`] from the model by its index.
    pub fn get_output_tensor_by_index(&self, index: usize) -> Result<Tensor> {
        let mut tensor = std::ptr::null_mut();
        try_unsafe!(ov_infer_request_get_output_tensor_by_index(
            self.ptr,
            index,
            std::ptr::addr_of_mut!(tensor)
        ))?;
        Ok(Tensor::from_ptr(tensor))
    }

    /// Get an output tensor from the model with only one output tensor.
    pub fn get_output_tensor(&self) -> Result<Tensor> {
        let mut tensor = std::ptr::null_mut();
        try_unsafe!(ov_infer_request_get_output_tensor(
            self.ptr,
            std::ptr::addr_of_mut!(tensor)
        ))?;
        Ok(Tensor::from_ptr(tensor))
    }

    /// Set an output tensor to infer models with single output.
    pub fn set_output_tensor(&mut self, tensor: &Tensor) -> Result<()> {
        try_unsafe!(ov_infer_request_set_output_tensor(
            self.ptr,
            tensor.as_ptr()
        ))
    }

    /// Set an output tensor to infer by the index of output tensor.
    pub fn set_output_tensor_by_index(&mut self, index: usize, tensor: &Tensor) -> Result<()> {
        try_unsafe!(ov_infer_request_set_output_tensor_by_index(
            self.ptr,
            index,
            tensor.as_ptr()
        ))
    }

    /// Execute the inference request.
    pub fn infer(&mut self) -> Result<()> {
        try_unsafe!(ov_infer_request_infer(self.ptr))
    }

    /// Cancels inference request.
    pub fn cancel(&mut self) -> Result<()> {
        try_unsafe!(ov_infer_request_cancel(self.ptr))
    }

    /// Execute the inference request asynchronously.
    pub fn infer_async(&mut self) -> Result<()> {
        try_unsafe!(ov_infer_request_start_async(self.ptr))
    }

    /// Wait for the result of the inference asynchronous request.
    pub fn wait(&mut self, timeout: i64) -> Result<()> {
        try_unsafe!(ov_infer_request_wait_for(self.ptr, timeout))
    }
}
