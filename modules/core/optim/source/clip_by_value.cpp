/**************************************************************************/
/* clip_by_value.cpp                                                      */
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
 * @file clip_by_value.cpp
 * @brief Implements ClipByValue: its bound in the gradients' scale, its tasks and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/clip_by_value.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"
#include "transform_slots.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the task; proved below to be the OpID's own string. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.gradient_clamp";
            static_assert(Ops::K_GRADIENT_CLAMP.name == std::string_view(K_TASK_NAME),
                          "the task's name must be the string its OpID hashes");

            /** @brief Names the key that states the limit. */
            constexpr std::string_view K_LIMIT_KEY = "limit";

            /** @brief Every key a "clip_by_value" entry accepts. */
            constexpr std::string_view K_KEYS[] = {K_LIMIT_KEY};
        } // namespace

        Status check_clip_bound(double bound, std::string_view what) noexcept
        {
            // The comparison is false for a NaN, which is refused with the other values.
            SA_FAIL_IF(!(bound > 0.0 && std::isfinite(bound)), StatusCode::InvalidDescription,
                       "{} must be positive and finite, but it is {}", what, bound);
            return Status();
        }

        Result<std::unique_ptr<ClipByValue>> ClipByValue::make(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            double limit) noexcept
        {
            SA_TRY(check_transform_slots(slots, K_CLIP_BY_VALUE_TYPE));
            SA_TRY(check_clip_bound(limit, "The limit of a clip by value"));
            SA_TRY_ASSIGN(std::vector<SushiBLAS::Tensor> gradients, copy_gradients(slots));
            SA_TRY_ASSIGN(StepScalars scalars, StepScalars::make(engine, 1));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ClipByValue>(
                    new ClipByValue(std::move(gradients), std::move(scalars), limit));
            });
        }

        ClipByValue::ClipByValue(std::vector<SushiBLAS::Tensor> gradients, StepScalars scalars,
                                 double limit) noexcept
            : gradients_(std::move(gradients)), scalars_(std::move(scalars)), limit_(limit)
        {
            before_replay(1.0f);
        }

        Result<std::size_t> ClipByValue::record(SushiBLAS::TaskRecorder& recorder) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                const float* const bound = scalars_.device_pointer();
                for (SushiBLAS::Tensor& gradient : gradients_)
                    DeviceKernels::record_gradient_clamp(recorder, gradient, bound, K_TASK_NAME,
                                                         Ops::K_GRADIENT_CLAMP.id);
                return gradients_.size();
            });
        }

        void ClipByValue::before_replay(float inverse_loss_scale) noexcept
        {
            const std::array<float, 1> values{
                static_cast<float>(limit_ / static_cast<double>(inverse_loss_scale))};
            scalars_.write(SushiRuntime::span<const float>(values.data(), values.size()));
        }

        Result<std::unique_ptr<GradientTransform>> make_clip_by_value(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, as_span(K_KEYS)));
            SA_TRY_ASSIGN(const double limit, read_stated_real(attributes, K_LIMIT_KEY, context));
            Result<std::unique_ptr<ClipByValue>> made = ClipByValue::make(engine, slots, limit);
            SA_TRY(SA_ANNOTATE(made.status(), "{}", context));

            std::unique_ptr<GradientTransform> base = std::move(made).value();
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
