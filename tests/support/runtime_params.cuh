#pragma once

#include "peach_control_mppi/runtime/parameters.cuh"


namespace support::runtime {

    /// Control period in seconds.
    inline constexpr float DT = 0.1f;

    /// Command period in seconds.
    inline constexpr double COMMAND_PERIOD = 0.01;


    /**
     * @brief Returns the runtime parameters of the tests.
     * 
     * @details
     * A plan every `DT`, a command every 10 ms, and a delay of at most 50 ms.
     * 
     * @return Runtime parameters.
     */
    inline peach::control::mppi::runtime::RuntimeParameters runtime_params(
    )
    {
        return {
            .data_timeout = 0.25,
            .keep_orders = 1,
            .iterations = 1,
            .command_period = COMMAND_PERIOD,
            .plan_period = static_cast<double>(DT),
            .plan_timeout = 0.5,
            .delay = {.min = 0.0, .max = 0.05, .margin = 0.0, .window = 5},
        };
    }

} // namespace support::runtime
