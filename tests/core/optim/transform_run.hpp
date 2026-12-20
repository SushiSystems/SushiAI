/**************************************************************************/
/* transform_run.hpp                                                      */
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
 * @file transform_run.hpp
 * @brief Declares the fixture and the double-precision references the transform tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

namespace SushiAI
{
    /** @brief Holds what the tests of the gradient transforms share. */
    namespace TransformTest
    {
        /**
         * @class TransformRun
         * @brief Provides the host backend, slots over stated values and the run of a transform.
         */
        class TransformRun : public ::testing::Test
        {
            protected:
                /** @brief Returns a tensor of @p shape and @p dtype that holds @p values. */
                SushiBLAS::Tensor tensor_of(const std::vector<double>& values, const Shape& shape,
                                            DType dtype = DType::Float32)
                {
                    SushiBLAS::Tensor made = SushiAI::Test::require_value(
                        allocate_tensor(backend.engine(), shape, dtype));
                    SushiAI::Test::write_tensor(made, values);
                    return made;
                }

                /** @brief Returns a rank-1 slot of @p dtype over @p parameter and @p gradient. */
                Optim::ParameterSlot slot_of(const std::vector<double>& parameter,
                                             const std::vector<double>& gradient,
                                             DType dtype = DType::Float32)
                {
                    const Shape shape{static_cast<std::int64_t>(gradient.size())};
                    return Optim::ParameterSlot{"slot", tensor_of(parameter, shape, dtype),
                                                tensor_of(gradient, shape, dtype)};
                }

                /** @brief Returns a float32 slot of @p shape whose units lie along @p unit_axis. */
                Optim::ParameterSlot layer_slot(const Shape& shape, std::int32_t unit_axis,
                                                const std::vector<double>& parameter,
                                                const std::vector<double>& gradient)
                {
                    Optim::ParameterSlot slot{"layer", tensor_of(parameter, shape),
                                              tensor_of(gradient, shape)};
                    slot.unit_axis = unit_axis;
                    return slot;
                }

                /** @brief Returns the slots @p slots as the span a transform is made over. */
                static SushiRuntime::span<const Optim::ParameterSlot> span_of(
                    const std::vector<Optim::ParameterSlot>& slots)
                {
                    return SushiRuntime::span<const Optim::ParameterSlot>(slots.data(),
                                                                          slots.size());
                }

                /** @brief Parses @p text as the keys of one entry of a transform list. */
                static Config::Value attributes(std::string_view text)
                {
                    return SushiAI::Test::require_value(Config::parse_json(text, "<test>"));
                }

                /**
                 * @brief Records and runs @p transform once behind before_replay().
                 * @return The number of tasks record() reported.
                 */
                std::size_t run(Optim::GradientTransform& transform,
                                float inverse_loss_scale = 1.0f)
                {
                    std::size_t recorded = 0;
                    transform.before_replay(inverse_loss_scale);
                    SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                        backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                    {
                        SA_TRY_ASSIGN(recorded, transform.record(recorder));
                        return Status();
                    }));
                    return recorded;
                }

                /** @brief Holds the host adapter the transforms allocate from and run on. */
                HostExecutionBackend backend;
        };

        /**
         * @struct HostSlot
         * @brief One slot in double precision, with the place of its units.
         */
        struct HostSlot
        {
            std::vector<double> parameter; /**< @brief Holds the weight. */
            std::vector<double> gradient;  /**< @brief Holds the gradient. */
            std::size_t units = 1;         /**< @brief Holds the extent of the unit axis. */
            std::size_t inner = 1;         /**< @brief Holds the elements behind that axis. */
            bool has_fan_axes = false;     /**< @brief Tells a layer shape of rank two or more. */
        };

        /** @brief Returns the indices of the elements of unit @p unit of @p slot. */
        inline std::vector<std::size_t> unit_indices(const HostSlot& slot, std::size_t unit)
        {
            std::vector<std::size_t> indices;
            const std::size_t outer = slot.gradient.size() / (slot.units * slot.inner);
            for (std::size_t block = 0; block < outer; ++block)
                for (std::size_t k = 0; k < slot.inner; ++k)
                    indices.push_back((block * slot.units + unit) * slot.inner + k);
            return indices;
        }

        /** @brief Returns the Euclidean norm of the elements of @p values at @p indices. */
        inline double norm_over(const std::vector<double>& values,
                                const std::vector<std::size_t>& indices)
        {
            double sum = 0.0;
            for (const std::size_t index : indices)
                sum += values[index] * values[index];
            return std::sqrt(sum);
        }

        /** @brief Writes zero over each element of the gradient that is not finite. */
        inline void zero_non_finite(HostSlot& slot)
        {
            for (double& value : slot.gradient)
                if (!std::isfinite(value)) value = 0.0;
        }

        /** @brief Holds each element of the gradient inside [-limit, limit]. */
        inline void clip_by_value(HostSlot& slot, double limit)
        {
            for (double& value : slot.gradient)
                value = value > limit ? limit : (value < -limit ? -limit : value);
        }

        /** @brief Scales a gradient whose root mean square is over @p threshold down to it. */
        inline void clip_by_block_rms(HostSlot& slot, double threshold)
        {
            double sum = 0.0;
            for (const double value : slot.gradient)
                sum += value * value;

            const double rms = std::sqrt(sum / static_cast<double>(slot.gradient.size()));
            if (rms > threshold)
                for (double& value : slot.gradient)
                    value *= threshold / rms;
        }

        /** @brief Scales each unit whose gradient norm is over its weight's share down to it. */
        inline void adaptive_clip(HostSlot& slot, double clipping, double eps)
        {
            for (std::size_t unit = 0; unit < slot.units; ++unit)
            {
                const std::vector<std::size_t> indices = unit_indices(slot, unit);
                const double weight = norm_over(slot.parameter, indices);
                const double limit = clipping * (weight > eps ? weight : eps);
                const double norm = norm_over(slot.gradient, indices);
                if (norm > limit)
                    for (const std::size_t index : indices)
                        slot.gradient[index] *= limit / norm;
            }
        }

        /** @brief Takes the mean of its unit off each gradient element of a slot with a fan. */
        inline void centralize(HostSlot& slot)
        {
            if (!slot.has_fan_axes)
                return;

            for (std::size_t unit = 0; unit < slot.units; ++unit)
            {
                const std::vector<std::size_t> indices = unit_indices(slot, unit);
                double sum = 0.0;
                for (const std::size_t index : indices)
                    sum += slot.gradient[index];

                const double mean = sum / static_cast<double>(indices.size());
                for (const std::size_t index : indices)
                    slot.gradient[index] -= mean;
            }
        }

        /** @brief Returns the factor that holds the norm over every gradient to @p max_norm. */
        inline double global_norm_factor(const std::vector<HostSlot>& slots, double max_norm)
        {
            double sum = 0.0;
            for (const HostSlot& slot : slots)
                for (const double value : slot.gradient)
                    sum += value * value;

            const double norm = std::sqrt(sum);
            return norm > max_norm ? max_norm / norm : 1.0;
        }
    } // namespace TransformTest
} // namespace SushiAI
