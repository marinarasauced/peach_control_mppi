#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <cuda/devices>
#include <cuda/stream>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/cuda/launch.cuh"
#include "peach_control_mppi/cuda/memory.cuh"
#include "peach_control_mppi/status.cuh"


namespace support {

    /// Threads per block of a test kernel.
    inline constexpr std::uint32_t BLOCK = 256;


    namespace impl {

        template <typename F>
        __global__ void run_kernel(
            F f,
            float* out
        )
        {
            if (threadIdx.x == 0 && blockIdx.x == 0) {
                f(out);
            }
        }

        template <typename F, typename In, typename Out>
        __global__ void map_kernel(
            F f,
            const In* in,
            std::size_t n,
            Out* out
        )
        {
            const std::size_t t = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t < n) {
                out[t] = f(in[t]);
            }
        }


    } // namespace impl


    /**
     * @brief Returns the number of blocks that cover `n` threads.
     * 
     * @param n Number of threads.
     * @param block Threads per block.
     * 
     * @return Smallest number of blocks of `block` threads that has `n` threads.
     */
    inline std::uint32_t grid(
        std::size_t n,
        std::uint32_t block = BLOCK
    )
    {
        return peach::control::mppi::cuda::blocks(n, block);
    }


    /**
     * @brief Stream and status of the device work of one test.
     * 
     * @details
     * Each copy and each launch check keeps the first error, so that a test checks `status()` once.
     * Declare the `Device` before the buffers that use its stream, so that the buffers are freed first.
     */
    class Device {
    public:

        /**
         * @brief Returns the stream that orders the work.
         * 
         * @return Stream of the test.
         */
        cudaStream_t stream(
        ) const
        {
            return stream_.get();
        }


        /**
         * @brief Returns the first error of the copies and the launches.
         * 
         * @return Success if there is no error.
         */
        peach::control::mppi::Status status(
        ) const
        {
            return status_;
        }


        /**
         * @brief Allocates zeroed device memory on the stream.
         * 
         * @tparam T Type of the elements.
         * 
         * @param n Number of elements.
         * 
         * @return Device buffer of `n` elements.
         */
        template <typename T>
        peach::control::mppi::cuda::DeviceBuffer<T> zeroed(
            std::size_t n
        )
        {
            return peach::control::mppi::cuda::make_zeroed<T>(stream_, n);
        }


        /**
         * @brief Copies host values to new device memory.
         * 
         * @tparam T Type of the elements.
         * 
         * @param host Values to copy.
         * 
         * @return Device buffer with the values of `host`.
         */
        template <typename T>
        peach::control::mppi::cuda::DeviceBuffer<T> upload(
            const std::vector<T>& host
        )
        {
            auto buffer = zeroed<T>(host.size());
            keep(peach::control::mppi::cuda::copy(stream(), buffer.data(), host.data(), host.size(), cudaMemcpyHostToDevice));

            return buffer;
        }


        /**
         * @brief Checks the last launch and copies device memory to the host.
         * 
         * @tparam B Type of the device buffer.
         * 
         * @param buffer Device buffer to copy.
         * 
         * @return Values of `buffer`.
         */
        template <typename B>
        auto download(
            const B& buffer
        )
        {
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(buffer.data())>>;

            std::vector<T> host(buffer.size());
            keep(peach::control::mppi::Status::from(cudaGetLastError()));
            keep(peach::control::mppi::cuda::copy(stream(), host.data(), buffer.data(), host.size(), cudaMemcpyDeviceToHost));

            return host;
        }


        /**
         * @brief Runs a callable in one device thread and returns what it writes.
         * 
         * @tparam F Type with `__device__ void operator()(float* out) const`.
         * 
         * @param f Callable to run.
         * @param n Number of floats that `f` writes.
         * 
         * @return The `n` floats, zero where `f` writes nothing.
         */
        template <typename F>
        std::vector<float> run(
            const F& f,
            std::size_t n
        )
        {
            auto out = zeroed<float>(n);
            impl::run_kernel<<<1, 1, 0, stream()>>>(f, out.data());

            return download(out);
        }


        /**
         * @brief Applies a callable to each element on the device.
         * 
         * @tparam F Callable type with `__device__ Out operator()(const In&) const`.
         * @tparam In Input element type.
         * 
         * @param f Callable to run per element.
         * @param inputs Host input vector.
         * 
         * @return Output vector with one value per input.
         */
        template <typename F, typename In>
        auto map(
            const F& f,
            const std::vector<In>& inputs
        )
        {
            using Out = std::invoke_result_t<F, const In&>;

            if (inputs.empty()) {
                return std::vector<Out>{};
            }

            const auto in = upload(inputs);
            auto out = zeroed<Out>(inputs.size());
            impl::map_kernel<<<grid(inputs.size()), BLOCK, 0, stream()>>>(f, in.data(), inputs.size(), out.data());

            return download(out);
        }

    private:

        void keep(
            peach::control::mppi::Status s
        )
        {
            if (status_.ok()) {
                status_ = s;
            }
        }


        ::cuda::stream stream_{::cuda::device_ref{0}};
        peach::control::mppi::Status status_{};
    };

} // namespace support


#define ASSERT_DEVICE_OK(device) ASSERT_TRUE((device).status().ok()) << (device).status().message()
