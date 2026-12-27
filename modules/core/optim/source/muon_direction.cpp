/**************************************************************************/
/* muon_direction.cpp                                                     */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file muon_direction.cpp
 * @brief Implements the orthogonalised momentum direction Muon gives one matrix parameter.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/muon_direction.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

#include "scalar_view.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the tasks of a direction read. */
            namespace Scalar = DeviceKernels::MuonScalar;

            static_assert(K_MUON_SCALAR_COUNT == Scalar::K_COUNT,
                          "a direction reserves exactly the tuple its tasks read");

            /** @brief The momentum task's name; proved below to be the OpID's own string. */
            constexpr const char* K_MOMENTUM_TASK = "sushiai.optim.muon_momentum";

            /** @brief The normalisation task's name; proved below to be the OpID's own string. */
            constexpr const char* K_NORMALISE_TASK = "sushiai.optim.muon_normalise";

            /** @brief The applying task's name; proved below to be the OpID's own string. */
            constexpr const char* K_APPLY_TASK = "sushiai.optim.muon_apply";

            static_assert(Ops::K_MUON_APPLY.name == std::string_view(K_APPLY_TASK),
                          "the applying task's name must be the string its OpID hashes");
            static_assert(Ops::K_MUON_MOMENTUM.name == std::string_view(K_MOMENTUM_TASK),
                          "the momentum task's name must be the string its OpID hashes");
            static_assert(Ops::K_MUON_NORMALISE.name == std::string_view(K_NORMALISE_TASK),
                          "the normalisation task's name must be the string its OpID hashes");

            /**
             * @brief Returns the ratio whose root scales a direction, from a layer shape.
             * @param extent Callable giving the extent at an index below @p rank.
             * @return Rows over columns at rank 2; above it, the ratio of the last two extents
             *         once the last one stands second, which is the kernel height over the
             *         kernel width of a rank-4 convolution weight.
             */
            template<typename Extent>
            double aspect_ratio(int32_t rank, const Extent& extent) noexcept
            {
                if (rank == 2)
                    return static_cast<double>(extent(0)) / static_cast<double>(extent(1));
                if (rank == 3)
                    return static_cast<double>(extent(2)) / static_cast<double>(extent(1));
                return static_cast<double>(extent(rank - 3))
                     / static_cast<double>(extent(rank - 2));
            }
        } // namespace

        std::optional<MatrixExtents> muon_matrix_extents(const ParameterSlot& slot) noexcept
        {
            const bool stated = slot.original_shape.rank() != 0;
            const int32_t rank = stated ? slot.original_shape.rank()
                                        : static_cast<int32_t>(slot.parameter.rank);
            const auto extent = [&](int32_t index) -> int64_t
            {
                return stated ? slot.original_shape[index]
                              : slot.parameter.shape[static_cast<std::size_t>(index)];
            };
            if (rank < 2)
                return std::nullopt;
            const int64_t rows = extent(0);
            int64_t columns = 1;
            for (int32_t index = 1; index < rank; ++index)
                columns *= extent(index);
            if (rows < 2 || columns < 2)
                return std::nullopt;
            const double ratio = aspect_ratio(rank, extent);
            return MatrixExtents{rows, columns, std::sqrt(std::max(1.0, ratio))};
        }

        Result<MuonDirection> MuonDirection::make(SushiBLAS::Engine& engine,
                                                  const ParameterSlot& slot) noexcept
        {
            return make(engine, slot, MuonDirectionOptions());
        }

        Result<MuonDirection> MuonDirection::make(SushiBLAS::Engine& engine,
                                                  const ParameterSlot& slot,
                                                  MuonDirectionOptions options) noexcept
        {
            const std::optional<MatrixExtents> extents = muon_matrix_extents(slot);
            SA_FAIL_IF(!extents.has_value(), StatusCode::InvalidDescription,
                       "A Muon direction orthogonalises a matrix of at least two rows and two "
                       "columns; '{}' is none",
                       slot.name);
            const int64_t held = static_cast<int64_t>(slot.parameter.num_elements);
            SA_FAIL_IF(held != extents->rows * extents->columns, StatusCode::InvalidDescription,
                       "'{}' states a shape of {} elements, but its tensor holds {}", slot.name,
                       extents->rows * extents->columns, held);
            const DType dtype = slot.parameter.dtype;
            SA_FAIL_IF(dtype != DType::Float32 && dtype != DType::Float64,
                       StatusCode::InvalidDescription,
                       "A Muon direction orthogonalises a float32 or float64 parameter; '{}' "
                       "is {}",
                       slot.name, dtype_name(dtype));

            const double scale = options.scale.value_or(extents->scale);
            SA_FAIL_IF(!(std::isfinite(scale) && scale > 0.0), StatusCode::InvalidDescription,
                       "A Muon direction is scaled by a positive finite factor; '{}' was given "
                       "{}",
                       slot.name, scale);
            SA_TRY_ASSIGN(SushiBLAS::Tensor momentum, allocate_like(engine, slot.parameter));
            SA_TRY_ASSIGN(SushiBLAS::Tensor staged, allocate_like(engine, slot.parameter));
            SA_TRY_ASSIGN(SushiBLAS::Tensor norm, allocate_tensor(engine, Shape{1}, dtype));
            SA_TRY_ASSIGN(SushiBLAS::Tensor matrix,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return staged.reshape({extents->rows, extents->columns});
            }));
            SA_TRY_ASSIGN(NewtonSchulz iteration,
                          options.schedule.empty()
                              ? NewtonSchulz::make(engine, matrix)
                              : NewtonSchulz::make(engine, matrix, std::move(options.schedule)));
            SA_TRY_ASSIGN(SushiBLAS::Tensor direction,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                const SushiBLAS::Tensor& like = slot.parameter;
                const std::vector<int64_t> extents_of_parameter(
                    like.shape.begin(), like.shape.begin() + like.rank);
                return iteration.result().reshape(extents_of_parameter);
            }));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return MuonDirection(std::move(momentum), std::move(staged), std::move(matrix),
                                     std::move(norm), std::move(iteration),
                                     std::move(direction), scale);
            });
        }

        MuonDirection::MuonDirection(SushiBLAS::Tensor momentum, SushiBLAS::Tensor staged,
                                     SushiBLAS::Tensor matrix, SushiBLAS::Tensor norm,
                                     NewtonSchulz iteration, SushiBLAS::Tensor direction,
                                     double scale) noexcept
            : momentum_(std::move(momentum)), staged_(std::move(staged)),
              matrix_(std::move(matrix)), norm_(std::move(norm)),
              iteration_(std::move(iteration)), direction_(std::move(direction)), scale_(scale)
        {
        }

        void MuonDirection::record_reset(SushiBLAS::TaskRecorder& recorder,
                                         SushiBLAS::Engine& engine)
        {
            SushiBLAS::RandomOps random(recorder, engine.rng());
            random.constant(momentum_, 0.0);
            random.constant(staged_, 0.0);
        }

        void MuonDirection::write_scalars(StepScalars& scalars, std::size_t offset,
                                          const MuonStep& step) const noexcept
        {
            std::array<double, Scalar::K_COUNT> values{};
            values[Scalar::K_MOMENTUM] = step.momentum;
            values[Scalar::K_ONE_MINUS_MOMENTUM] = 1.0 - step.momentum;
            values[Scalar::K_NESTEROV] = step.nesterov ? 1.0 : 0.0;
            values[Scalar::K_INVERSE_LOSS_SCALE] = step.inverse_loss_scale;
            values[Scalar::K_EPSILON] = K_MUON_EPSILON;
            values[Scalar::K_NEG_RATE] = -(step.rate * scale_);
            values[Scalar::K_DECAY_FACTOR] = step.decay_factor;
            scalars.write_at(offset,
                             SushiRuntime::span<const double>(values.data(), values.size()));
        }

        std::size_t MuonDirection::record(SushiBLAS::TaskRecorder& recorder,
                                          SushiBLAS::Tensor& gradient,
                                          const StepScalars& scalars, std::size_t offset,
                                          const SushiBLAS::Tensor* overflow,
                                          const SushiBLAS::Tensor* clip)
        {
            const DeviceKernels::StepScalarView tuple = view_of(scalars, offset);
            DeviceKernels::record_muon_momentum(recorder, gradient, momentum_, staged_, tuple,
                                                overflow, clip, K_MOMENTUM_TASK,
                                                Ops::K_MUON_MOMENTUM.id);
            SushiBLAS::ReductionOps reductions(recorder);
            reductions.nrm2(staged_, norm_);
            DeviceKernels::record_muon_normalise(recorder, staged_, norm_, tuple,
                                                 K_NORMALISE_TASK, Ops::K_MUON_NORMALISE.id);
            iteration_.record(recorder, matrix_);

            return task_count();
        }

        std::size_t MuonDirection::record_apply(SushiBLAS::TaskRecorder& recorder,
                                                SushiBLAS::Tensor& parameter,
                                                const StepScalars& scalars, std::size_t offset,
                                                const SushiBLAS::Tensor* overflow)
        {
            DeviceKernels::record_muon_apply(recorder, parameter, direction_,
                                             view_of(scalars, offset), overflow, K_APPLY_TASK,
                                             Ops::K_MUON_APPLY.id);
            return 1;
        }

    } // namespace Optim
} // namespace SushiAI
