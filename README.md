# peach_control_mppi

![Ubuntu](https://img.shields.io/badge/Ubuntu-26.04-E95420?logo=ubuntu&logoColor=white)
![C++](https://img.shields.io/badge/C++-20-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Header-only C++20 / CUDA library for Model Predictive Path Integral (MPPI) control
(`peach::control::mppi`), built on `peach_random`.
Provides GPU rollout optimization over smooth spline plans (`Zero`, `Linear`, `Hermite3`,
`Hermite5`), AR(1) correlated sampling with optional diagonal CMA adaptation, CUDA graph capture,
and a delay-compensated seqlock runtime.

| Header            | Contents                                                                                                                      |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `config.cuh`      | Optimizer `Parameters` and validation errors                                                                                  |
| `status.cuh`      | Error codes, `Status`, and `Result` wrappers                                                                                  |
| `dynamics.cuh`    | `Dynamics` concept, `Field` span, and step result types                                                                       |
| `cost.cuh`        | `Cost` concept for running and terminal costs                                                                                 |
| `rollout.cuh`     | Knot walker and per-rollout cost-to-go integration                                                                            |
| `trajectory/`     | Knot layout (`knots.cuh`), spline bases (`spline.cuh`), and plan reanchoring (`plan.cuh`)                                     |
| `sampling/`       | AR(1) correlated noise (`noise.cuh`), keys (`noise_key.cuh`), control cost (`control_cost.cuh`), and diagonal CMA (`covariance.cuh`) |
| `update/`         | Spread-scaled path-integral weighting (`weighting.cuh`) and mean knot update (`update.cuh`)                                   |
| `cuda/`           | Device/pinned memory (`memory.cuh`), CUDA graphs (`graph.cuh`), launch helpers (`launch.cuh`), and block/warp reductions (`reductions.cuh`) |
| `controllers.cuh` | `Controller` concept and `BaselineMPPI` (`controllers/`, `Engine`, `RolloutMPPI`)                                             |
| `runtime.cuh`     | Delay-compensated `Planner`, `Commander`, `Delay`, `AnchoredBuffer`, `Seqlock`, and `Task` (`runtime/`)                       |

## License

This library is released under an [MIT license](LICENSE).

Authors : [Marina Nelson](https://github.com/marinarasauced) 
Maintainer : Marina Nelson, marinarasauced@outlook.com

Parts of this library were developed with the assistance of AI coding models.
All AI contributions were reviewed, tested, and applied by the author.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [References](#references)

## Requirements

| Component                    | Version tested  |
| ---------------------------- | --------------- |
| CMake                        | >= 3.28         |
| C++                          | C++20           |
| CUDA                         | 13              |
| `peach_random`               | matching prefix |
| GoogleTest (optional, tests) | GTest           |

GoogleTest is only required when `BUILD_TESTING=ON`.

## Installation

Clone, configure, and install with CMake (ensure `peach_random` is installed in the same prefix or
listed in `CMAKE_PREFIX_PATH`):

```zsh
git clone https://github.com/marinarasauced/peach_control_mppi.git
cd peach_control_mppi
cmake -B build -G Ninja -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH=~/.local
cmake --install build --prefix ~/.local
```

To build and run the host/device test suite:

```zsh
cmake -B build -G Ninja -DBUILD_TESTING=ON -DCMAKE_PREFIX_PATH=~/.local
cmake --build build
ctest --test-dir build --output-on-failure
```

## Usage

Link against the exported CMake target (`peach_random` is resolved transitively via
`find_dependency`):

```cmake
find_package(peach_control_mppi REQUIRED)
target_link_libraries(my_target PRIVATE peach_control_mppi::peach_control_mppi)
```

Include the controllers and runtime umbrella headers:

```cpp
#include <peach_control_mppi/controllers.cuh>
#include <peach_control_mppi/runtime.cuh>
```

## References

- Williams et al., *Information-Theoretic Model Predictive Control: Theory and Applications to
Autonomous Driving*, IEEE Transactions on Robotics 34(6):1603–1622, 2018.
[doi:10.1109/TRO.2018.2865891](https://doi.org/10.1109/TRO.2018.2865891) /
[arXiv:1707.02342](https://arxiv.org/abs/1707.02342) — MPPI controller and path-integral weighting
(`controllers/baseline/mppi.cuh`, `update/weighting.cuh`).
- Hansen, *The CMA Evolution Strategy: A Tutorial*, 2016.
[arXiv:1604.00772](https://arxiv.org/abs/1604.00772) — covariance adaptation and evolution paths
(`sampling/covariance.cuh`).
- Ros and Hansen, *A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity*,
PPSN X, 2008. [doi:10.1007/978-3-540-87700-4_30](https://doi.org/10.1007/978-3-540-87700-4_30) —
separable diagonal covariance adaptation (`sampling/covariance.cuh`).
