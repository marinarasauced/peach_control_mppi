// =================================================================================================
// memory.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains device and pinned host buffers, asynchronous copies, and the conversion of
// CUDA exceptions into a status.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <utility>

#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/status.cuh"


namespace peach::control::mppi::cuda {

    /// Memory resource for pinned host memory.
    using PinnedResource = ::cuda::mr::legacy_pinned_memory_resource;


    /**
     * @brief Allocates zeroed device memory.
     * 
     * @details
     * The memory is allocated and freed in the order of `stream` from the default memory pool of the device.
     * 
     * @tparam T Type of the elements.
     * 
     * @param stream Stream that orders the allocation.
     * @param n Number of elements.
     * @param device Device that owns the memory.
     * 
     * @return Device buffer of `n` elements.
     */
    template <typename T>
    auto make_zeroed(
        ::cuda::stream_ref stream,
        std::size_t n,
        ::cuda::device_ref device = ::cuda::device_ref{0}
    )
    {
        return ::cuda::make_buffer<T>(stream, ::cuda::device_default_memory_pool(device), n, T{});
    }


    /**
     * @brief Allocates zeroed pinned host memory.
     * 
     * @details
     * Copies to and from pinned memory are asynchronous and can be part of a CUDA graph.
     * 
     * @tparam T Type of the elements.
     * 
     * @param stream Stream that orders the allocation.
     * @param n Number of elements.
     * 
     * @return Pinned buffer of `n` elements.
     */
    template <typename T>
    auto make_pinned(
        ::cuda::stream_ref stream,
        std::size_t n
    )
    {
        PinnedResource resource;

        return ::cuda::make_buffer<T>(stream, resource, n, T{});
    }


    /// Device buffer returned by `make_zeroed`.
    template <typename T>
    using DeviceBuffer = decltype(make_zeroed<T>(std::declval<::cuda::stream_ref>(), std::size_t{}));

    /// Pinned host buffer returned by `make_pinned`.
    template <typename T>
    using PinnedBuffer = decltype(make_pinned<T>(std::declval<::cuda::stream_ref>(), std::size_t{}));


    /**
     * @brief Returns the status of an exception.
     * 
     * @param e Exception thrown by a call.
     * 
     * @return `Cuda` status with the CUDA error code of `e`.
     */
    inline Status status(
        const ::cuda::cuda_error& e
    )
    {
        return Status::from(static_cast<cudaError_t>(e.status()));
    }


    /**
     * @brief Runs a callable and returns the status of a CUDA exception that it throws.
     * 
     * @tparam F Type of the callable that returns a `Status`.
     * 
     * @param f Callable to run.
     * 
     * @return Status that `f` returns, or the status of the exception.
     */
    template <typename F>
    Status guarded(
        F&& f
    )
    {
        try {
            return f();
        } catch (const ::cuda::cuda_error& error) {
            return status(error);
        }
    }


    /**
     * @brief Copies elements asynchronously.
     * 
     * @details
     * The copy is queued on `stream`.
     * 
     * @tparam T Type of the elements.
     * 
     * @param stream Stream that orders the copy.
     * @param dst Destination pointer.
     * @param src Source pointer.
     * @param n Number of elements.
     * @param kind Direction of the copy.
     * 
     * @return Status of the call that queues the copy.
     */
    template <typename T>
    Status copy_async(
        cudaStream_t stream,
        T* dst,
        const T* src,
        std::size_t n,
        cudaMemcpyKind kind
    )
    {
        return Status::from(cudaMemcpyAsync(dst, src, n * sizeof(T), kind, stream));
    }


    /**
     * @brief Copies the elements and waits for the copy to end.
     * 
     * @tparam T Type of the elements.
     * 
     * @param stream Stream that orders the copy.
     * @param dst Destination pointer.
     * @param src Source pointer.
     * @param n Number of elements.
     * @param kind Direction of the copy.
     * 
     * @return Status of the copy or of the wait for `stream`.
     */
    template <typename T>
    Status copy(
        cudaStream_t stream,
        T* dst,
        const T* src,
        std::size_t n,
        cudaMemcpyKind kind
    )
    {
        if (const Status s = copy_async(stream, dst, src, n, kind); !s.ok()) {
            return s;
        }

        return Status::from(cudaStreamSynchronize(stream));
    }

} // namespace peach::control::mppi::cuda
