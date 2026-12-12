// The CUDA executor for mcr/gpu_engine.hpp, and the entry points of mcr/cuda.hpp.
// The kernels and the driver are in the engine header; here, device memory and
// launches.
//
// Compiled with -fmad=false (CMakeLists.txt): nvcc then fuses no multiply-add
// on its own, and math::muladd decides, as on the CPU.

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "mcr/cuda.hpp"
#include "mcr/gpu_engine.hpp"

namespace mcr::cuda {

namespace engine {

static_assert(std::is_trivially_copyable_v<OptionTerms>);
static_assert(std::is_trivially_copyable_v<WeightedValue>);
static_assert(std::is_trivially_copyable_v<BelowSums>);

inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("mcr::cuda: ") + what + ": " + cudaGetErrorString(e));
}

// Device memory for n values of T.
template <class T>
class DeviceArray {
 public:
  DeviceArray() = default;
  explicit DeviceArray(std::size_t n) : n_(n) {
    if (n > 0) check(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T)), "cudaMalloc");
  }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  DeviceArray(DeviceArray&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(o.n_) {}
  DeviceArray& operator=(DeviceArray&& o) noexcept {
    std::swap(p_, o.p_);
    std::swap(n_, o.n_);
    return *this;
  }
  ~DeviceArray() {
    if (p_ != nullptr) cudaFree(p_);
  }
  [[nodiscard]] T* get() const noexcept { return p_; }
  [[nodiscard]] std::size_t size() const noexcept { return n_; }

 private:
  T* p_ = nullptr;
  std::size_t n_ = 0;
};

constexpr unsigned kThreads = 128;

template <class F>
__global__ void each_kernel(std::uint64_t n, F f) {
  const std::uint64_t t = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x;
  if (t < n) f(t);
}

struct CudaExec {
  template <class T>
  using Buffer = DeviceArray<T>;

  void select(int device) { check(cudaSetDevice(device), "cudaSetDevice"); }

  template <class T>
  Buffer<T> alloc(std::size_t n) {
    return Buffer<T>(n);
  }
  template <class T>
  Buffer<T> upload(const std::vector<T>& v) {
    Buffer<T> b(v.size());
    upload_to(b, v.data(), v.size());
    return b;
  }
  template <class T>
  void upload_to(Buffer<T>& b, const T* src, std::size_t n) {
    if (n > 0) check(cudaMemcpy(b.get(), src, n * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  template <class T>
  void download(const Buffer<T>& b, T* dst, std::size_t n) {
    if (n > 0) check(cudaMemcpy(dst, b.get(), n * sizeof(T), cudaMemcpyDeviceToHost), "download");
  }
  // f(t) for t in [0, n), one thread each; waits for it and reports errors.
  template <class F>
  void each(std::uint64_t n, F f) {
    if (n == 0) return;
    const std::uint64_t blocks = (n + kThreads - 1) / kThreads;
    if (blocks > 0x7fffffffu) throw std::invalid_argument("mcr::cuda: too many threads in a launch");
    each_kernel<<<static_cast<unsigned>(blocks), kThreads>>>(n, f);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "kernel");
  }
};

}  // namespace engine

bool available() noexcept {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string device_name(int device) {
  cudaDeviceProp p{};
  engine::check(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
  return p.name;
}

namespace detail {

void simulate(const Book& book, const Shifts& shifts, Kind kind, std::uint64_t seed,
              std::uint64_t first, std::uint64_t last, double* pnl, double* weight,
              const GpuOptions& opt, bool fused) {
  engine::CudaExec ex;
  engine::simulate(ex, book, shifts, kind, seed, first, last, pnl, weight, opt, fused);
}

RiskShard run_shard(const Book& book, const Shifts& shifts, const RiskPlan& plan,
                    ChunkRange range, const GpuOptions& opt, bool fused) {
  engine::CudaExec ex;
  return engine::run_shard(ex, book, shifts, plan, range, opt, fused);
}

}  // namespace detail

}  // namespace mcr::cuda
