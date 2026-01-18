#pragma once

#define GLM_ENABLE_EXPERIMENTAL
#define GLM_FORCE_UNRESTRICTED_GENTYPE
#define GLM_FORCE_XYZW_ONLY
#include <glm/glm.hpp>

#include "core.h"
#include "adapt.h"

using Stokes = glm::dvec4;
using LocalElectricField = glm::tvec2<std::complex<double>>;

// specialize LocalElectricField_T for std::complex
template <>
struct detail::LocalElectricField_T<std::complex> {
    using type = LocalElectricField;
};

template <template <typename> typename TComplex = std::complex>
ACC
inline detail::LocalElectricField_t<TComplex> toLocalElectricField(const Stokes stokes) {
    const auto x_real  = std::sqrt((stokes.x + stokes.y) / 2.0);
    const auto y_mag   = std::sqrt((stokes.x - stokes.y) / 2.0);
    const auto y_theta = -1.0 * std::atan2(stokes.w, stokes.z);
    const auto y       = detail::adapt<TComplex>::polar(y_mag, y_theta);
    return detail::LocalElectricField_t<TComplex>({x_real, 0}, y);
}

template <template <typename> typename TComplex = std::complex>
ACC
inline Stokes toStokes(const detail::LocalElectricField_t<TComplex> field) {
    const auto mag   = glm::dvec2(detail::adapt<TComplex>::abs(field.x), detail::adapt<TComplex>::abs(field.y));
    const auto theta = glm::dvec2(detail::adapt<TComplex>::arg(field.x), detail::adapt<TComplex>::arg(field.y));

    return Stokes(mag.x * mag.x + mag.y * mag.y, mag.x * mag.x - mag.y * mag.y, 2.0 * mag.x * mag.y * std::cos(theta.x - theta.y),
                  2.0 * mag.x * mag.y * std::sin(theta.x - theta.y));
}

template <template <typename...> typename TVariant = std::variant>
ACC
inline bool doesVariantHoldInt(const TVariant<int, float> var) {
    return detail::adapt<TVariant>::template visit([]<typename T>(T&&) { return std::is_same_v<T, int>; }, var);
}
