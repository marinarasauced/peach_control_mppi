
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/fixtures.cuh"


namespace {

namespace spline = peach::control::mppi::trajectory::spline;

using peach::control::mppi::trajectory::Knot;
using peach::control::mppi::trajectory::Spline;


template <std::size_t ND>
auto finite_difference(
    int e,
    float s
)
{
    const float h = 2e-3f;
    const auto lo = spline::basis_derivative<ND>(support::smooth_spline(ND), s - h, e - 1);
    const auto hi = spline::basis_derivative<ND>(support::smooth_spline(ND), s + h, e - 1);
    ::cuda::std::array<::cuda::std::array<float, ND>, 2> w{};

    for (int k = 0; k < 2; ++k) {
        for (int d = 0; d < ND; ++d) {
            w[k][d] = (hi[k][d] - lo[k][d]) / (2.0f * h);
        }
    }

    return w;
}


template <std::size_t ND>
std::pair<Knot<1, ND>, Knot<1, ND>> power_knots(
    int n,
    float h
)
{
    Knot<1, ND> a{};
    Knot<1, ND> b{};
    float c = 1.0f;

    for (int d = 0; d < ND; ++d) {
        b[d][0] = c / std::pow(h, static_cast<float>(d));
        c *= static_cast<float>(n - d);
    }

    return {a, b};
}


template <std::size_t NU, std::size_t ND>
Knot<NU, ND> knot_of(
    std::initializer_list<std::initializer_list<float>> rows
)
{
    Knot<NU, ND> k{};
    int d = 0;

    for (const auto& row : rows) {
        int u = 0;
        for (const float v : row) {
            k[d][u++] = v;
        }
        ++d;
    }

    return k;
}


template <typename N>
class SplineByOrder : public ::testing::Test {};

TYPED_TEST_SUITE(SplineByOrder, support::Orders);

} // namespace


TYPED_TEST(SplineByOrder, BasisMeetsTheHermiteConditions)
{
    constexpr std::size_t ND = TypeParam::value;
    const float points[2] = {0.0f, 1.0f};

    for (int k = 0; k < 2; ++k) {
        for (int e = 0; e < ND; ++e) {
            const auto w = spline::basis_derivative<ND>(support::smooth_spline(ND), points[k], e);

            for (int knot = 0; knot < 2; ++knot) {
                for (int d = 0; d < ND; ++d) {
                    const float want = knot == k && d == e ? 1.0f : 0.0f;
                    EXPECT_NEAR(w[knot][d], want, 1e-6f) << "ND " << ND << ", derivative " << e << " of knot " << knot << " order " << d << " at s = " << points[k];
                }
            }
        }
    }
}

TYPED_TEST(SplineByOrder, BasisDerivativesMatchFiniteDifferences)
{
    constexpr std::size_t ND = TypeParam::value;

    for (int i = 1; i < 20; ++i) {
        const float s = static_cast<float>(i) / 20.0f;

        for (int e = 1; e < 3; ++e) {
            const auto w = spline::basis_derivative<ND>(support::smooth_spline(ND), s, e);
            const auto fd = finite_difference<ND>(e, s);

            for (int k = 0; k < 2; ++k) {
                for (int d = 0; d < ND; ++d) {
                    EXPECT_NEAR(w[k][d], fd[k][d], 2e-3f) << "ND " << ND << ", derivative " << e << " of knot " << k << " order " << d << " at s = " << s;
                }
            }
        }
    }
}

TYPED_TEST(SplineByOrder, BasisOfOrderZeroSumsToOne)
{
    constexpr std::size_t ND = TypeParam::value;
    const Spline kind = support::smooth_spline(ND);

    for (int i = 0; i <= 100; ++i) {
        const float s = static_cast<float>(i) / 100.0f;
        const auto w = spline::basis_derivative<ND>(kind, s, 0);
        EXPECT_NEAR(w[0][0] + w[1][0], 1.0f, 1e-6f) << "s " << s;
    }
}

TEST(Spline, EvaluateAtAStepReproducesPolynomialsOfTheSplineDegree)
{
    const std::uint32_t m = 10;

    for (const float h : {1.0f, 0.06f, 2.5f}) {
        const auto [a1, b1] = power_knots<1>(1, h);
        const auto [a3, b3] = power_knots<2>(3, h);
        const auto [a5, b5] = power_knots<3>(5, h);

        for (std::uint32_t r = 0; r < m; ++r) {
            const float s = static_cast<float>(r) / static_cast<float>(m);
            EXPECT_NEAR((spline::evaluate<1, 1>(Spline::Linear, a1, b1, r, m, h)[0][0]), s, 1e-5f) << "h " << h << ", linear at " << s;
            EXPECT_NEAR((spline::evaluate<1, 2>(Spline::Hermite3, a3, b3, r, m, h)[0][0]), std::pow(s, 3.0f), 1e-5f) << "h " << h << ", cubic at " << s;
            EXPECT_NEAR((spline::evaluate<1, 3>(Spline::Hermite5, a5, b5, r, m, h)[0][0]), std::pow(s, 5.0f), 1e-5f) << "h " << h << ", quintic at " << s;
        }
    }
}

TEST(Spline, EvaluateGivesTheTimeDerivativesOfPolynomials)
{
    const float h = 0.06f;
    const auto [a, b] = power_knots<3>(5, h);

    for (int i = 0; i <= 10; ++i) {
        const float s = static_cast<float>(i) / 10.0f;
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3> v = spline::evaluate<1, 3>(Spline::Hermite5, a, b, s, h);
        const float want[3] = {std::pow(s, 5.0f), 5.0f * std::pow(s, 4.0f) / h, 20.0f * std::pow(s, 3.0f) / (h * h)};

        for (int e = 0; e < 3; ++e) {
            const float tolerance = 1e-5f * (std::abs(want[e]) + 1.0f / std::pow(h, static_cast<float>(e)));
            EXPECT_NEAR(v[e][0], want[e], tolerance) << "s " << s << ", order " << e;
        }
    }
}

TEST(Spline, LinearHasConstantRateAndZeroAcceleration)
{
    const float h = 0.5f;
    const float from = 1.0f;
    const float to = 3.0f;

    for (const float s : {0.0f, 0.3f, 1.0f}) {
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3> v = spline::evaluate<1, 1>(Spline::Linear, knot_of<1, 1>({{from}}), knot_of<1, 1>({{to}}), s, h);
        EXPECT_NEAR(v[0][0], from + (to - from) * s, 1e-6f);
        EXPECT_NEAR(v[1][0], (to - from) / h, 1e-6f);
        EXPECT_EQ(v[2][0], 0.0f);
    }
}

TEST(Spline, EvaluateOnTheLeftKnotIsTheKnotValue)
{
    const auto a = knot_of<2, 2>({{1.0f, 2.0f}, {3.0f, 4.0f}});
    const auto b = knot_of<2, 2>({{-5.0f, 6.0f}, {7.0f, -8.0f}});

    EXPECT_EQ((spline::evaluate<2, 2>(Spline::Hermite3, a, b, 0, 5, 0.1f)[0]), (::cuda::std::array<float, 2>{{a[0][0], a[0][1]}}));
}

TEST(Spline, EvaluateAtTheKnotsGivesTheKnotOrders)
{
    const auto a = knot_of<1, 3>({{1.0f}, {2.0f}, {3.0f}});
    const auto b = knot_of<1, 3>({{4.0f}, {5.0f}, {6.0f}});
    const float h = 0.06f;
    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> start = spline::evaluate<1, 3>(Spline::Hermite5, a, b, 0.0f, h);
    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> end = spline::evaluate<1, 3>(Spline::Hermite5, a, b, 1.0f, h);

    for (int d = 0; d < 3; ++d) {
        EXPECT_NEAR(start[d][0], a[d][0], support::relative(a[d][0], 1e-3f)) << "start order " << d;
        EXPECT_NEAR(end[d][0], b[d][0], support::relative(b[d][0], 1e-3f)) << "end order " << d;
    }
}

TEST(Spline, SampleFollowsTheSegmentsAndHoldsTheLastKnot)
{
    const float h = 0.5f;
    const float knots[6] = {0.0f, 1.0f, 1.0f, 0.0f, 2.0f, -1.0f};

    EXPECT_EQ((spline::sample<1, 2>(Spline::Hermite3, knots, 6, -1.0f, h)[0][0]), knots[0]) << "before the first knot";
    EXPECT_EQ((spline::sample<1, 2>(Spline::Hermite3, knots, 6, 0.0f, h)[1][0]), knots[1]) << "the rate at the first knot";

    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> mid = spline::sample<1, 2>(Spline::Hermite3, knots, 6, 0.75f, h);
    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> want = spline::evaluate<1, 2>(Spline::Hermite3, knot_of<1, 2>({{knots[2]}, {knots[3]}}), knot_of<1, 2>({{knots[4]}, {knots[5]}}), 0.5f, h);
    EXPECT_EQ(mid, want) << "half way along the second segment";

    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> end = spline::sample<1, 2>(Spline::Hermite3, knots, 6, 3.0f, h);
    EXPECT_EQ(end[0][0], knots[4]) << "after the last knot";
    EXPECT_EQ(end[1][0], knots[5]);
    EXPECT_EQ(end[2][0], 0.0f);
}

TEST(Spline, SampleHoldsTheLastKnotForTheZeroOrderHold)
{
    const float h = 0.5f;
    const float knots[3] = {1.0f, 2.0f, 3.0f};

    EXPECT_EQ((spline::sample<1, 1>(Spline::Zero, knots, 3, 0.6f * h, h)[0][0]), knots[0]) << "inside the first segment";
    EXPECT_EQ((spline::sample<1, 1>(Spline::Zero, knots, 3, 1.5f * h, h)[0][0]), knots[1]) << "inside the second segment";
    EXPECT_EQ((spline::sample<1, 1>(Spline::Zero, knots, 3, 50.0f * h, h)[0][0]), knots[2]) << "past the last knot";
}

TEST(Spline, ReanchorKeepsTheValueAndTheDerivativesAtTheAnchor)
{
    const float h = 0.06f;
    const std::size_t count = 6;
    std::vector<float> knots(count * 3);

    for (std::size_t e = 0; e < knots.size(); ++e) {
        knots[e] = std::sin(0.7f * static_cast<float>(e));
    }

    std::vector<float> out(knots.size(), 0.0f);
    const float shift = 0.02f;
    spline::reanchor<1, 3>(Spline::Hermite5, knots.data(), knots.size(), shift, h, 2, out.data());

    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> before = spline::sample<1, 3>(Spline::Hermite5, knots.data(), knots.size(), shift, h);
    const ::cuda::std::array<::cuda::std::array<float, 1>, 3> after = spline::sample<1, 3>(Spline::Hermite5, out.data(), out.size(), 0.0f, h);

    for (int e = 0; e < 3; ++e) {
        EXPECT_NEAR(before[e][0], after[e][0], support::relative(before[e][0])) << "order " << e;
    }

    for (std::size_t k = 1; k < count - 1; ++k) {
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3> v = spline::sample<1, 3>(Spline::Hermite5, knots.data(), knots.size(), shift + static_cast<float>(k) * h, h);
        EXPECT_EQ(out[k * 3], v[0][0]) << "value of knot " << k;
        EXPECT_EQ(out[k * 3 + 1], v[1][0]) << "rate of knot " << k;
        EXPECT_EQ(out[k * 3 + 2], 0.0f) << "acceleration of knot " << k << " is dropped by keeping two orders";
    }

    for (std::size_t e = (count - 1) * 3; e < out.size(); ++e) {
        EXPECT_EQ(out[e], 0.0f) << "the last knot is past the old plan";
    }
}

TEST(Spline, ReanchorZeroOrderHoldShiftsDiscreteKnots)
{
    const float h = 0.4f;
    const std::size_t count = 4;
    const float knots[count] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> out(count, 9.0f);

    spline::reanchor<1, 1>(Spline::Zero, knots, count, 0.1f, h, 1, out.data());
    EXPECT_EQ(out, (std::vector<float>{1.0f, 2.0f, 3.0f, 0.0f}));

    spline::reanchor<1, 1>(Spline::Zero, knots, count, 0.5f, h, 1, out.data());
    EXPECT_EQ(out, (std::vector<float>{2.0f, 3.0f, 0.0f, 0.0f}));
}

TEST(Spline, ReanchorByWholeKnotsIsAShift)
{
    const float h = 0.1f;
    const std::size_t count = 5;
    std::vector<float> knots(count * 2);

    for (std::size_t e = 0; e < knots.size(); ++e) {
        knots[e] = static_cast<float>(e);
    }

    std::vector<float> out(knots.size(), 0.0f);
    spline::reanchor<1, 2>(Spline::Hermite3, knots.data(), knots.size(), 2.0f * h, h, 2, out.data());

    for (std::size_t k = 0; k < count; ++k) {
        const bool inside = k + 2 < count;
        EXPECT_NEAR(out[2 * k], inside ? knots[2 * (k + 2)] : 0.0f, 1e-4f) << "value of knot " << k;
        EXPECT_NEAR(out[2 * k + 1], inside ? knots[2 * (k + 2) + 1] : 0.0f, 1e-3f) << "rate of knot " << k;
    }
}

TEST(Spline, DerivativeCountMatchesTheKnotOrders)
{
    EXPECT_EQ(spline::derivative_count(Spline::Zero), spline::derivative_count(Spline::Linear)) << "the hold and the linear spline use only the value";
    EXPECT_GT(spline::derivative_count(Spline::Hermite3), spline::derivative_count(Spline::Linear)) << "a Hermite spline adds the rate";
    EXPECT_GT(spline::derivative_count(Spline::Hermite5), spline::derivative_count(Spline::Hermite3)) << "the quintic adds the acceleration";

    for (int n = 1; n <= 3; ++n) {
        EXPECT_EQ(spline::derivative_count(support::smooth_spline(n)), n);
    }
}

TEST(Spline, EvaluateAtAStepEqualsEvaluateAtTheNormalizedTime)
{
    const auto a = knot_of<2, 2>({{0.5f, -1.0f}, {2.0f, 0.25f}});
    const auto b = knot_of<2, 2>({{1.5f, 0.0f}, {-1.0f, 0.5f}});
    const Spline kind = Spline::Hermite3;

    EXPECT_EQ((spline::evaluate<2, 2>(kind, a, b, 2, 5, 0.2f)), (spline::evaluate<2, 2>(kind, a, b, 0.4f, 0.2f)));
}

TEST(Spline, ZeroOrderHoldBasisWeighsOnlyTheLeftValue)
{
    for (const float s : {0.0f, 0.4f, 1.0f}) {
        for (int e = 0; e < 3; ++e) {
            const ::cuda::std::array<::cuda::std::array<float, 1>, 2> w = spline::basis_derivative<1>(Spline::Zero, s, e);
            EXPECT_EQ(w[0][0], e == 0 ? 1.0f : 0.0f) << "derivative " << e << " at s = " << s;
            EXPECT_EQ(w[1][0], 0.0f) << "derivative " << e << " at s = " << s;
        }
    }
}

TEST(Spline, ZeroOrderHoldHasTheLeftKnotValueAndNoDerivatives)
{
    const auto a = knot_of<1, 1>({{1.5f}});
    const auto b = knot_of<1, 1>({{-2.0f}});

    for (std::uint32_t r = 0; r < 4; ++r) {
        const ::cuda::std::array<::cuda::std::array<float, 1>, 3> v = spline::evaluate<1, 1>(Spline::Zero, a, b, r, 4, 0.1f);
        EXPECT_EQ(v[0][0], a[0][0]);
        EXPECT_EQ(v[1][0], 0.0f);
        EXPECT_EQ(v[2][0], 0.0f);
    }
}
