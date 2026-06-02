#ifdef __APPLE__
    #include <boost/math/special_functions/bessel.hpp>
    #define BESSEL_K boost::math::cyl_bessel_k
#else
    #include <cmath>
    #define BESSEL_K std::cyl_bessel_k
#endif
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// float32
static ffi::Error KvF32Impl(float nu,
                            ffi::Buffer<ffi::F32> z,
                            ffi::ResultBuffer<ffi::F32> out) {
  const int64_t n   = z.element_count();           // 전체 원소 수
  const float* in   = z.typed_data();              // 입력 포인터
  float* dst        = out->typed_data();           // 출력 포인터 (ResultBuffer는 ->)
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = static_cast<float>(
        BESSEL_K(static_cast<double>(nu),
                          static_cast<double>(in[i])));
  }
  return ffi::Error::Success();
}

// float64
static ffi::Error KvF64Impl(double nu,
                            ffi::Buffer<ffi::F64> z,
                            ffi::ResultBuffer<ffi::F64> out) {
  const int64_t n    = z.element_count();
  const double* in   = z.typed_data();
  double* dst        = out->typed_data();
  for (int64_t i = 0; i < n; ++i) {
    dst[i] = BESSEL_K(nu, in[i]);
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kv_f32, KvF32Impl,
    ffi::Ffi::Bind()
        .Attr<float>("nu")
        .Arg<ffi::Buffer<ffi::F32>>()   // z
        .Ret<ffi::Buffer<ffi::F32>>()   // out
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kv_f64, KvF64Impl,
    ffi::Ffi::Bind()
        .Attr<double>("nu")
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
);

