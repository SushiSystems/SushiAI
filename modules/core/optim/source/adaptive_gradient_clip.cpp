/**************************************************************************/
/* adaptive_gradient_clip.cpp                                             */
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
 * @file adaptive_gradient_clip.cpp
 * @brief Implements AdaptiveGradientClip: two unit norms and a scaling per slot, and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/adaptive_gradient_clip.hpp>

#include <array>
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
#include <SushiAI/optim/clip_by_value.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"
#include "scratch_arena.hpp"
#include "transform_slots.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            namespace Scalar = DeviceKernels::UnitClipScalar;

            /** @brief Names the task that takes the norm of each unit. */
            constexpr const char* K_NORM_TASK = "sushiai.optim.gradient_unit_norm";

            /** @brief Names the task that scales the units over their bound. */
            constexpr const char* K_CLIP_TASK = "sushiai.optim.gradient_unit_clip";

            /** @brief Names the key that states the clipping. */
            constexpr std::string_view K_CLIPPING_KEY = "clipping";

            /** @brief Names the key that states the least weight norm. */
            constexpr std::string_view K_EPS_KEY = "eps";

            /** @brief Every key an "adaptive_grad_clip" entry accepts. */
            constexpr std::string_view K_KEYS[] = {K_CLIPPING_KEY, K_EPS_KEY};

            /** @brief Holds the number of tasks recorded per slot: two norms and a scaling. */
            constexpr std::size_t K_TASKS_PER_SLOT = 3;

            /** @brief Returns the unit layout of each slot, in slot order. */
            [[nodiscard]] Result<std::vector<UnitLayout>> layouts_of(
                SushiRuntime::span<const ParameterSlot> slots) noexcept
            {
                std::vector<UnitLayout> layouts;
                SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
                {
                    layouts.reserve(slots.size());
                    return Status();
                }));

                for (const ParameterSlot& slot : slots)
                {
                    SA_TRY_ASSIGN(const UnitLayout layout, unit_layout_of(slot));
                    layouts.push_back(layout);
                }

                return layouts;
            }
        } // namespace

        Status check_adaptive_gradient_clip_options(
            const AdaptiveGradientClipOptions& options) noexcept
        {
            SA_TRY(check_clip_bound(options.clipping,
                                    "The clipping of an adaptive gradient clip"));
            return check_clip_bound(options.eps, "The eps of an adaptive gradient clip");
        }

        Result<std::unique_ptr<AdaptiveGradientClip>> AdaptiveGradientClip::make(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const AdaptiveGradientClipOptions& options) noexcept
        {
            SA_TRY(check_transform_slots(slots, K_ADAPTIVE_GRADIENT_CLIP_TYPE));
            SA_TRY(check_adaptive_gradient_clip_options(options));
            SA_TRY_ASSIGN(const std::vector<UnitLayout> layouts, layouts_of(slots));

            SA_TRY_ASSIGN(const std::vector<ScratchRequest> requests,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<ScratchRequest> listed;
                listed.reserve(slots.size() * 2);
                for (std::size_t i = 0; i < slots.size(); ++i)
                {
                    listed.push_back(ScratchRequest{layouts[i].units, slots[i].gradient.dtype});
                    listed.push_back(ScratchRequest{layouts[i].units, slots[i].gradient.dtype});
                }

                return listed;
            }));

            SA_TRY_ASSIGN(ScratchArena scratch, carve_scratch(engine, requests));
            SA_TRY_ASSIGN(StepScalars scalars, StepScalars::make(engine, Scalar::K_COUNT));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<Entry> entries;
                entries.reserve(slots.size());
                for (std::size_t i = 0; i < slots.size(); ++i)
                    entries.push_back(Entry{slots[i].parameter, slots[i].gradient,
                                            scratch.tensors[2 * i], scratch.tensors[2 * i + 1],
                                            layouts[i]});

                return std::unique_ptr<AdaptiveGradientClip>(
                    new AdaptiveGradientClip(std::move(scratch.storage), std::move(entries),
                                             std::move(scalars), options));
            });
        }

        AdaptiveGradientClip::AdaptiveGradientClip(
            SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena, std::vector<Entry> entries,
            StepScalars scalars, const AdaptiveGradientClipOptions& options) noexcept
            : arena_(std::move(arena)), entries_(std::move(entries)),
              scalars_(std::move(scalars)), options_(options)
        {
            before_replay(1.0f);
        }

        Result<std::size_t> AdaptiveGradientClip::record(
            SushiBLAS::TaskRecorder& recorder) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                const float* const scalars = scalars_.device_pointer();
                for (Entry& entry : entries_)
                {
                    const std::size_t units = entry.layout.units;
                    const std::size_t inner = entry.layout.inner;
                    DeviceKernels::record_unit_norms(recorder, entry.gradient,
                                                     entry.gradient_norms, units, inner,
                                                     K_NORM_TASK);
                    DeviceKernels::record_unit_norms(recorder, entry.parameter,
                                                     entry.parameter_norms, units, inner,
                                                     K_NORM_TASK);
                    DeviceKernels::record_unit_clip(recorder, entry.gradient,
                                                    entry.gradient_norms, entry.parameter_norms,
                                                    units, inner, scalars, K_CLIP_TASK);
                }

                return entries_.size() * K_TASKS_PER_SLOT;
            });
        }

        void AdaptiveGradientClip::before_replay(float inverse_loss_scale) noexcept
        {
            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_CLIPPING] = static_cast<float>(options_.clipping);
            values[Scalar::K_FLOOR] = static_cast<float>(options_.eps);
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale;
            scalars_.write(SushiRuntime::span<const float>(values.data(), values.size()));
        }

        Result<std::unique_ptr<GradientTransform>> make_adaptive_gradient_clip(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, as_span(K_KEYS)));

            AdaptiveGradientClipOptions options;
            SA_TRY_ASSIGN(options.clipping,
                          read_stated_real(attributes, K_CLIPPING_KEY, context));
            SA_TRY_ASSIGN(options.eps,
                          read_real_or(attributes, K_EPS_KEY, context, options.eps));

            Result<std::unique_ptr<AdaptiveGradientClip>> made =
                AdaptiveGradientClip::make(engine, slots, options);
            SA_TRY(SA_ANNOTATE(made.status(), "{}", context));

            std::unique_ptr<GradientTransform> base = std::move(made).value();
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
