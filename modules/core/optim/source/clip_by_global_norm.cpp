/**************************************************************************/
/* clip_by_global_norm.cpp                                                */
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
 * @file clip_by_global_norm.cpp
 * @brief Implements ClipByGlobalNorm over a GradientClip, and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/clip_by_global_norm.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"
#include "transform_slots.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the key that states the norm. */
            constexpr std::string_view K_MAX_NORM_KEY = "max_norm";

            /** @brief Every key a "clip_by_global_norm" entry accepts. */
            constexpr std::string_view K_KEYS[] = {K_MAX_NORM_KEY};
        } // namespace

        Result<std::unique_ptr<ClipByGlobalNorm>> ClipByGlobalNorm::make(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            double max_norm) noexcept
        {
            SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                       "A clip norm needs at least one parameter to take a gradient norm over");

            const DType dtype = slots[0].gradient.dtype;
            for (const ParameterSlot& slot : slots)
            {
                SA_FAIL_IF(slot.gradient.dtype != dtype, StatusCode::InvalidDescription,
                           "A clip norm folds the gradients' norms in one element type; "
                           "'{}' is {} and '{}' is {}",
                           slots[0].name, dtype_name(dtype), slot.name,
                           dtype_name(slot.gradient.dtype));
            }

            SA_TRY_ASSIGN(std::unique_ptr<GradientClip> clip,
                          GradientClip::make(engine, dtype, slots.size(), max_norm));
            SA_TRY_ASSIGN(std::vector<SushiBLAS::Tensor> gradients, copy_gradients(slots));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ClipByGlobalNorm>(
                    new ClipByGlobalNorm(std::move(clip), std::move(gradients)));
            });
        }

        ClipByGlobalNorm::ClipByGlobalNorm(std::unique_ptr<GradientClip> clip,
                                           std::vector<SushiBLAS::Tensor> gradients) noexcept
            : clip_(std::move(clip)), gradients_(std::move(gradients))
        {

        }

        Result<std::size_t> ClipByGlobalNorm::record(SushiBLAS::TaskRecorder& recorder) noexcept
        {
            SA_TRY_ASSIGN(const std::vector<SushiBLAS::Tensor*> pointers,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<SushiBLAS::Tensor*> listed;
                listed.reserve(gradients_.size());
                for (SushiBLAS::Tensor& gradient : gradients_)
                    listed.push_back(&gradient);
                return listed;
            }));

            return clip_->record(recorder, pointers);
        }

        void ClipByGlobalNorm::before_replay(float inverse_loss_scale) noexcept
        {
            clip_->before_replay(inverse_loss_scale);
        }

        Result<std::unique_ptr<GradientTransform>> make_clip_by_global_norm(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, as_span(K_KEYS)));
            SA_TRY_ASSIGN(const double max_norm,
                          read_stated_real(attributes, K_MAX_NORM_KEY, context));

            Result<std::unique_ptr<ClipByGlobalNorm>> made =
                ClipByGlobalNorm::make(engine, slots, max_norm);
            SA_TRY(SA_ANNOTATE(made.status(), "{}", context));

            std::unique_ptr<GradientTransform> base = std::move(made).value();
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
