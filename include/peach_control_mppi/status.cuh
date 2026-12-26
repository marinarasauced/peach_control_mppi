// =================================================================================================
// status.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the error handling for the mppi controller(s).
//
// =================================================================================================

#pragma once

#include <cstdint>

#include <cuda/std/expected>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/config.cuh"


namespace peach::control::mppi {

    /**
     * @brief MPPI optimizer errors.
     * 
     * @details
     * The value is `None` if there are no errors.
     */
    enum class Error : std::uint8_t {
        None,
        Config,
        Cuda
    };


    /**
     * @brief Result of an MPPI optimization or an operation that can fail.
     * 
     * @details
     * Holds the code of a parameter error and the code of a CUDA error.
     * At most one of the two codes is not a success.
     * The default value means success.
     */
    struct Status {

        ParametersError config = ParametersError::None;
        cudaError_t cuda = cudaSuccess;


        /**
         * @brief Returns the kind of error.
         * 
         * @return `Config` or `Cuda` for the code that is not a success, otherwise `None`.
         */
        Error kind(
        ) const
        {
            if (config != ParametersError::None) {
                return Error::Config;
            }

            return cuda != cudaSuccess ? Error::Cuda : Error::None;
        }


        /**
         * @brief Tells if the status is a success.
         * 
         * @return True if there is no error.
         */
        bool ok(
        ) const
        {
            return kind() == Error::None;
        }


        /**
         * @brief Makes a status from a parameter error.
         * 
         * @param e Parameter error.
         * 
         * @return Success if `e` is `None`, otherwise a `Config` status.
         */
        static Status from(
            ParametersError e
        )
        {
            return {e, cudaSuccess};
        }


        /**
         * @brief Makes a status from a CUDA error.
         * 
         * @param e CUDA error.
         * 
         * @return Success if `e` is `cudaSuccess`, otherwise a `Cuda` status.
         */
        static Status from(
            cudaError_t e
        )
        {
            return {ParametersError::None, e};
        }


        /**
         * @brief Returns the message of the error.
         * 
         * @return Null-terminated text that explains the error.
         */
        const char* message(
        ) const
        {
            switch (kind()) {
                case Error::None: { return "ok"; }
                case Error::Config: { return peach::control::mppi::message(config); }
                case Error::Cuda: { return cudaGetErrorString(cuda); }
            }

            return "unknown";
        }
    };


    /**
     * @brief A value or the status of the error that prevented it.
     * 
     * @tparam T Type of the value.
     */
    template <typename T>
    using Result = ::cuda::std::expected<T, Status>;

} // namespace peach::control::mppi
