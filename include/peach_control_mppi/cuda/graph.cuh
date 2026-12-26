// =================================================================================================
// graph.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains a CUDA graph that captures and replays the work of one plan.
//
// =================================================================================================

#pragma once

#include <utility>

#include <cuda_runtime_api.h>

#include "peach_control_mppi/status.cuh"


namespace peach::control::mppi::cuda {

    /**
     * @brief CUDA graph of the work of one plan.
     * 
     * @details
     * The graph is captured once from the launches of a callable.
     * It is then launched with one call per cycle.
     * The object owns the graph.
     * It can be moved but cannot be copied.
     */
    class Graph {
    public:

        Graph() = default;
        Graph(const Graph&) = delete;
        Graph& operator=(const Graph&) = delete;

        Graph(Graph&& o) noexcept
            : graph_(std::exchange(o.graph_, nullptr)),
            exec_(std::exchange(o.exec_, nullptr))
        {
        }

        Graph& operator=(Graph&& o) noexcept
        {
            if (this != &o) {
                reset();
                graph_ = std::exchange(o.graph_, nullptr);
                exec_ = std::exchange(o.exec_, nullptr);
            }
            return *this;
        }

        ~Graph() { reset(); }

        bool captured() const { return exec_ != nullptr; }

        template <typename F>
        Status capture(
            cudaStream_t stream,
            F&& enqueue
        )
        {
            reset();
            if (const Status s = Status::from(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); !s.ok()) {
                return s;
            }
            const Status work = enqueue();
            const Status end = Status::from(cudaStreamEndCapture(stream, &graph_));
            if (!work.ok() || !end.ok()) {
                reset();
                return work.ok() ? end : work;
            }
            if (const Status s = Status::from(cudaGraphInstantiate(&exec_, graph_, 0)); !s.ok()) {
                reset();
                return s;
            }
            return {};
        }

        Status launch(cudaStream_t stream) const { return Status::from(cudaGraphLaunch(exec_, stream)); }

    private:
        void reset(
        )
        {
            if (exec_ != nullptr) {
                cudaGraphExecDestroy(exec_);
                exec_ = nullptr;
            }
            if (graph_ != nullptr) {
                cudaGraphDestroy(graph_);
                graph_ = nullptr;
            }
        }

        cudaGraph_t graph_ = nullptr;
        cudaGraphExec_t exec_ = nullptr;
    };

} // namespace peach::control::mppi::cuda
