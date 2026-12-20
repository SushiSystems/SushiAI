/**************************************************************************/
/* zero_non_finite.cpp                                                    */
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
 * @file zero_non_finite.cpp
 * @brief Implements ZeroNonFinite, one task per gradient, and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/zero_non_finite.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>

#include "transform_slots.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the task; proved below to be the OpID's own string. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.gradient_zero";
            static_assert(Ops::K_GRADIENT_ZERO.name == std::string_view(K_TASK_NAME),
                          "the task's name must be the string its OpID hashes");
        } // namespace

        Result<std::unique_ptr<ZeroNonFinite>> ZeroNonFinite::make(
            SushiRuntime::span<const ParameterSlot> slots) noexcept
        {
            SA_TRY(check_transform_slots(slots, K_ZERO_NON_FINITE_TYPE));
            SA_TRY_ASSIGN(std::vector<SushiBLAS::Tensor> gradients, copy_gradients(slots));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ZeroNonFinite>(new ZeroNonFinite(std::move(gradients)));
            });
        }

        ZeroNonFinite::ZeroNonFinite(std::vector<SushiBLAS::Tensor> gradients) noexcept
            : gradients_(std::move(gradients))
        {

        }

        Result<std::size_t> ZeroNonFinite::record(SushiBLAS::TaskRecorder& recorder) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                for (SushiBLAS::Tensor& gradient : gradients_)
                    DeviceKernels::record_gradient_zero(recorder, gradient, K_TASK_NAME,
                                                        Ops::K_GRADIENT_ZERO.id);
                return gradients_.size();
            });
        }

        void ZeroNonFinite::before_replay(float inverse_loss_scale) noexcept
        {
            static_cast<void>(inverse_loss_scale);
        }

        Result<std::unique_ptr<GradientTransform>> make_zero_non_finite(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            static_cast<void>(engine);
            SA_TRY(attributes.reject_unknown_keys(
                context, SushiRuntime::span<const std::string_view>()));
            SA_TRY_ASSIGN(std::unique_ptr<ZeroNonFinite> made, ZeroNonFinite::make(slots));

            std::unique_ptr<GradientTransform> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
