#include <pybind11/pybind11.h>
#include "xla/ffi/api/c_api.h"

extern "C" XLA_FFI_Error* kv_f32(XLA_FFI_CallFrame*);
extern "C" XLA_FFI_Error* kv_f64(XLA_FFI_CallFrame*);

namespace py = pybind11;

PYBIND11_MODULE(kv_ffi, m) {
  m.def("kv_f32_cpu", [](){ return py::capsule(reinterpret_cast<void*>(kv_f32)); });
  m.def("kv_f64_cpu", [](){ return py::capsule(reinterpret_cast<void*>(kv_f64)); });
}

