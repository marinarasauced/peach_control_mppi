#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "support/device.cuh"


namespace support {

    /// Rollout and knot of one noise draw.
    struct Request {

        std::uint32_t k;    ///< Rollout.
        std::uint32_t i;    ///< Knot.
    };


    namespace impl {

        template <std::size_t NU, std::size_t ND>
        __global__ void sample_noise_kernel(
            peach::control::mppi::Parameters<NU, ND> p,
            peach::control::mppi::sampling::Key key,
            float* buffer,
            std::uint32_t samples,
            std::uint32_t knot_count
        )
        {
            const std::uint32_t k = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k < samples) {
                peach::control::mppi::sampling::sample_noise<NU, ND>(p, key, {}, buffer, samples, knot_count, k);
            }
        }


        template <std::size_t NU, std::size_t ND>
        __global__ void noise_kernel(
            peach::control::mppi::Parameters<NU, ND> p,
            const float* buffer,
            std::uint32_t samples,
            const Request* requests,
            std::size_t n,
            peach::control::mppi::trajectory::Knot<NU, ND>* out
        )
        {
            const std::size_t t = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t < n) {
                out[t] = peach::control::mppi::sampling::noise(p, buffer, samples, requests[t].k, requests[t].i);
            }
        }

    } // namespace impl


    /**
     * @brief Builds requests for knot `i` of each rollout `[0, samples)`.
     * 
     * @param samples Number of rollouts.
     * @param i Knot index.
     * 
     * @return Requests for knot `i`.
     */
    inline std::vector<Request> one_knot_of_each_rollout(
        std::uint32_t samples,
        std::uint32_t i
    )
    {
        std::vector<Request> requests(samples);
        for (std::uint32_t k = 0; k < samples; ++k) {
            requests[k] = Request{k, i};
        }

        return requests;
    }


    /**
     * @brief Draws the noise buffer of `samples` rollouts and `knot_count` knots on the device.
     * 
     * @tparam NU Number of control channels.
     * @tparam ND Number of derivative orders.
     * 
     * @param device Device that runs the draws.
     * @param p Parameters of the noise.
     * @param key Key of the iteration.
     * @param samples Number of rollouts.
     * @param knot_count Number of knots.
     * 
     * @return Device buffer holding the flat noise array.
     */
    template <std::size_t NU, std::size_t ND>
    peach::control::mppi::cuda::DeviceBuffer<float> sample_noise_buffer(
        Device& device,
        const peach::control::mppi::Parameters<NU, ND>& p,
        peach::control::mppi::sampling::Key key,
        std::uint32_t samples,
        std::uint32_t knot_count
    )
    {
        auto buffer = device.zeroed<float>(static_cast<std::size_t>(knot_count) * ND * NU * samples);
        impl::sample_noise_kernel<NU, ND><<<grid(samples), BLOCK, 0, device.stream()>>>(p, key, buffer.data(), samples, knot_count);

        return buffer;
    }


    /**
     * @brief Draws the noise buffer of `samples` rollouts and `knot_count` knots on the device.
     * 
     * @tparam NU Number of control channels.
     * @tparam ND Number of derivative orders.
     * 
     * @param device Device that runs the draws.
     * @param p Parameters of the noise.
     * @param key Key of the iteration.
     * @param samples Number of rollouts.
     * @param knot_count Number of knots.
     * 
     * @return Flat noise buffer copied to the host.
     */
    template <std::size_t NU, std::size_t ND>
    std::vector<float> noise_buffer(
        Device& device,
        const peach::control::mppi::Parameters<NU, ND>& p,
        peach::control::mppi::sampling::Key key,
        std::uint32_t samples,
        std::uint32_t knot_count
    )
    {
        return device.download(sample_noise_buffer<NU, ND>(device, p, key, samples, knot_count));
    }


    /**
     * @brief Draws the noise of each request on the device.
     * 
     * @tparam NU Number of control channels.
     * @tparam ND Number of derivative orders.
     * 
     * @param device Device that runs the draws.
     * @param p Parameters of the noise.
     * @param key Key of the iteration.
     * @param requests Rollout and knot of each draw.
     * 
     * @return Noise knot of each request.
     */
    template <std::size_t NU, std::size_t ND>
    std::vector<peach::control::mppi::trajectory::Knot<NU, ND>> noise(
        Device& device,
        const peach::control::mppi::Parameters<NU, ND>& p,
        peach::control::mppi::sampling::Key key,
        const std::vector<Request>& requests
    )
    {
        if (requests.empty()) {
            return {};
        }

        std::uint32_t samples = 0;
        std::uint32_t knot_count = 0;
        for (const Request& r : requests) {
            samples = std::max(samples, r.k + 1u);
            knot_count = std::max(knot_count, r.i + 1u);
        }

        const auto buffer = sample_noise_buffer<NU, ND>(device, p, key, samples, knot_count);
        const auto in = device.upload(requests);
        auto out = device.zeroed<peach::control::mppi::trajectory::Knot<NU, ND>>(requests.size());
        impl::noise_kernel<NU, ND><<<grid(requests.size()), BLOCK, 0, device.stream()>>>(p, buffer.data(), samples, in.data(), requests.size(), out.data());

        return device.download(out);
    }

} // namespace support
