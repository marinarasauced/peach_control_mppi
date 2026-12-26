
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/controller.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/status.cuh"


namespace mock {

struct Complete {
    peach::control::mppi::Status optimize(const ::cuda::std::array<float, 2>&) { return {}; }
    peach::control::mppi::Status set_params(const peach::control::mppi::Parameters<1, 1>&) { return {}; }
    peach::control::mppi::Status set_field(const float*, std::size_t) { return {}; }
    peach::control::mppi::Status set_knots(const float*, std::size_t) { return {}; }
    peach::control::mppi::Status reanchor(double, std::size_t) { return {}; }
    peach::control::mppi::Status hold(const ::cuda::std::array<float, 1>&, double) { return {}; }
    const float* knots() const { return nullptr; }
    std::size_t knots_length() const { return 0; }
    std::uint32_t phase() const { return 0; }
    std::size_t samples() const { return 0; }
    peach::control::mppi::Status costs(float*, std::size_t) const { return {}; }
    float effective_sample_size() const { return 0.0f; }
    peach::control::mppi::sampling::Key noise_key() const { return {}; }
    const peach::control::mppi::Parameters<1, 1>& params() const { static peach::control::mppi::Parameters<1, 1> p{}; return p; }
    double anchor() const { return 0.0; }
    ::cuda::std::array<::cuda::std::array<float, 1>, 3> sample(double) const { return {}; }
};


struct WrongReturn : Complete {
    int optimize(const ::cuda::std::array<float, 2>&) { return 0; }
};


struct NotConst : Complete {
    std::size_t samples() { return 0; }
};


struct MissingHold {
    peach::control::mppi::Status optimize(const ::cuda::std::array<float, 2>&) { return {}; }
};

} // namespace mock


static_assert(peach::control::mppi::Controller<mock::Complete, 2, 1, 1>);
static_assert(!peach::control::mppi::Controller<mock::WrongReturn, 2, 1, 1>, "optimize returns a status");
static_assert(!peach::control::mppi::Controller<mock::NotConst, 2, 1, 1>, "the getters are const");
static_assert(!peach::control::mppi::Controller<mock::MissingHold, 2, 1, 1>, "a controller has the whole interface");
static_assert(!peach::control::mppi::Controller<mock::Complete, 3, 1, 1>, "the state size must match");
static_assert(!peach::control::mppi::Controller<mock::Complete, 2, 2, 1>, "the control size must match");
