#include <print>
#include <type_traits>

#include <cuda/std/complex>
#include <cuda/std/variant>

#include "library.h"

template <>
struct detail::LocalElectricField_T<cuda::std::complex> {
    using type = glm::tvec2<cuda::std::complex<double>>;
};

template <>
struct detail::adapt<cuda::std::complex> {
// clang-format off
    __device__ __forceinline__ static auto real(const cuda::std::complex<double> c) { return cuda::std::real(c); }
    __device__ __forceinline__ static auto imag(const cuda::std::complex<double> c) { return cuda::std::imag(c); }
    __device__ __forceinline__ static auto abs(const cuda::std::complex<double> c) { return cuda::std::abs(c); }
    __device__ __forceinline__ static auto arg(const cuda::std::complex<double> c) { return cuda::std::arg(c); }
    __device__ __forceinline__ static auto norm(const cuda::std::complex<double> c) { return cuda::std::norm(c); }
    __device__ __forceinline__ static auto conj(const cuda::std::complex<double> c) { return cuda::std::conj(c); }
    __device__ __forceinline__ static auto proj(const cuda::std::complex<double> c) { return cuda::std::proj(c); }
    __device__ __forceinline__ static auto polar(double magnitude, double angle) { return cuda::std::polar(magnitude, angle); }
    __device__ __forceinline__ static auto exp(const cuda::std::complex<double> c) { return cuda::std::exp(c); }
    __device__ __forceinline__ static auto log(const cuda::std::complex<double> c) { return cuda::std::log(c); }
    __device__ __forceinline__ static auto log10(const cuda::std::complex<double> c) { return cuda::std::log10(c); }
    __device__ __forceinline__ static auto pow(const cuda::std::complex<double> base, const int exp) { return cuda::std::pow(base, exp); }
    __device__ __forceinline__ static auto pow(const cuda::std::complex<double> base, const cuda::std::complex<double> exp) { return cuda::std::pow(base, exp); }
    __device__ __forceinline__ static auto pow(const cuda::std::complex<double> base, const double exp) { return cuda::std::pow(base, exp); }
    __device__ __forceinline__ static auto pow(const double base, const cuda::std::complex<double> exp) { return cuda::std::pow(base, exp); }
    __device__ __forceinline__ static auto sqrt(const cuda::std::complex<double> c) { return cuda::std::sqrt(c); }
    __device__ __forceinline__ static auto sin(const cuda::std::complex<double> c) { return cuda::std::sin(c); }
    __device__ __forceinline__ static auto cos(const cuda::std::complex<double> c) { return cuda::std::sin(c); }
    __device__ __forceinline__ static auto tan(const cuda::std::complex<double> c) { return cuda::std::tan(c); }
    __device__ __forceinline__ static auto asin(const cuda::std::complex<double> c) { return cuda::std::asin(c); }
    __device__ __forceinline__ static auto acos(const cuda::std::complex<double> c) { return cuda::std::acos(c); }
    __device__ __forceinline__ static auto atan(const cuda::std::complex<double> c) { return cuda::std::atan(c); }
    __device__ __forceinline__ static auto sinh(const cuda::std::complex<double> c) { return cuda::std::sinh(c); }
    __device__ __forceinline__ static auto cosh(const cuda::std::complex<double> c) { return cuda::std::cosh(c); }
    __device__ __forceinline__ static auto tanh(const cuda::std::complex<double> c) { return cuda::std::tanh(c); }
    __device__ __forceinline__ static auto asinh(const cuda::std::complex<double> c) { return cuda::std::asinh(c); }
    __device__ __forceinline__ static auto acosh(const cuda::std::complex<double> c) { return cuda::std::acosh(c); }
    __device__ __forceinline__ static auto atanh(const cuda::std::complex<double> c) { return cuda::std::atanh(c); }
// clang-format on
};

template <>
struct detail::adapt<cuda::std::variant> {
// clang-format off
    template <typename Visitor, typename ...Variants> __device__ __forceinline__ static auto
    visit(Visitor&& vis, Variants&&... var) { return cuda::std::visit(std::forward<Visitor>(vis), std::forward<Variants>(var)...); }
    template <typename R, typename Visitor, typename ...Variants> __device__ __forceinline__ static auto
    visit(Visitor&& vis, Variants&&... var) { return cuda::std::visit<R>(std::forward<Visitor>(vis), std::forward<Variants>(var)...); }
// clang-format on
};

__global__ void kernelToStokes(Stokes* stokes, const detail::LocalElectricField_t<cuda::std::complex>* field, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) stokes[gid] = toStokes<cuda::std::complex>(field[gid]);
}

__global__ void kernelToElectricField(detail::LocalElectricField_t<cuda::std::complex>* field, const Stokes* stokes, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) field[gid] = toLocalElectricField<cuda::std::complex>(stokes[gid]);
}

__global__ void kernelVisitSomeVariant(bool* result, const cuda::std::variant<int, float>* var, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) result[gid] = doesVariantHoldInt<cuda::std::variant>(var[gid]);
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    // we dont need to actually run anything, just compile to make sure specialization works
    return 0;
}
