#include <print>
#include <type_traits>

#include "library.h"

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    auto field = toLocalElectricField(Stokes {1, 1, 0, 0});
    auto stokes = toStokes(LocalElectricField{{1, 0}, {0, 0}});
    auto isInt = doesVariantHoldInt(std::variant<int, float>(42));

    std::println("field: {}+{}i, {}+{}i", field.x.real(), field.x.imag(), field.y.real(), field.y.imag());
    std::println("stokes: {}, {}, {}, {}", stokes.x, stokes.y, stokes.z, stokes.w);
    std::println("isInt: {}", isInt);

    return 0;
}
