// Declarations only. No host code is linked or run. Keep template instantiations
// from actual launch sites when compiling the device image on CPU-only hosts.
#pragma once
#include <cuda_runtime.h>
#include <initializer_list>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <utility>
#include <cmath>
#include <cstdio>
#include <memory>
namespace torch {
enum Type { kByte, kUInt8, kInt, kInt32, kChar, kBFloat16, kFloat, kFloat32, kCUDA };
struct TensorOptions {
 TensorOptions dtype(Type) const;
 TensorOptions device(int) const;
};
struct Tensor {
 int64_t size(int) const;
 int64_t numel() const;
 TensorOptions options() const;
 int device() const;
 int get_device() const;
 Type scalar_type() const;
 bool defined() const;
 bool is_cuda() const;
 bool is_contiguous() const;
 template<class T=void> T* data_ptr() const;
 Tensor cpu() const;
};
Tensor empty(std::initializer_list<int64_t>, TensorOptions);
Tensor zeros(std::initializer_list<int64_t>, TensorOptions);
}
namespace at { namespace cuda { cudaStream_t getCurrentCUDAStream(); } }
struct Module { template<class... Args> void def(Args...); };
#define PYBIND11_MODULE(name, m) void bind_module(Module m)
#define TORCH_CHECK(...) ((void)0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() ((void)0)
