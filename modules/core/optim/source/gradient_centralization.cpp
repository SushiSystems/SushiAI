/**************************************************************************/
/* gradient_centralization.cpp                                            */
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
 * @file gradient_centralization.cpp
 * @brief Implements GradientCentralization: a mean and a subtraction per slot, and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/gradient_centralization.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

#include "scratch_arena.hpp"
#include "transform_slots.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the task that takes the mean of each unit. */
            constexpr const char* K_MEAN_TASK = "sushiai.optim.gradient_unit_mean";

            /** @brief Names the task that takes each mean off its unit. */
            constexpr const char* K_CENTRE_TASK = "sushiai.optim.gradient_unit_centre";

            /** @brief Holds the number of tasks recorded per centred slot. */
            constexpr std::size_t K_TASKS_PER_SLOT = 2;

            /** @brief Holds a slot to centre: its index and its units. */
            struct Centred
            {
                std::size_t slot;  /**< @brief The index of the slot. */
                UnitLayout layout; /**< @brief The units of the slot. */
            };

            /** @brief Lists the slots with a fan of more than one element, in slot order. */
            [[nodiscard]] Result<std::vector<Centred>> list_centred(
                SushiRuntime::span<const ParameterSlot> slots) noexcept
            {
                std::vector<Centred> centred;
                SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
                {
                    centred.reserve(slots.size());
                    return Status();
                }));

                for (std::size_t i = 0; i < slots.size(); ++i)
                {
                    if (!has_fan_axes(slots[i]))
                        continue;

                    SA_TRY_ASSIGN(const UnitLayout layout, unit_layout_of(slots[i]));

                    // A unit of one element is its own mean; centring it would zero it.
                    if (layout.fan > 1)
                        centred.push_back(Centred{i, layout});
                }

                return centred;
            }
        } // namespace

        Result<std::unique_ptr<GradientCentralization>> GradientCentralization::make(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots) noexcept
        {
            SA_TRY(check_transform_slots(slots, K_GRADIENT_CENTRALIZATION_TYPE));
            SA_TRY_ASSIGN(const std::vector<Centred> centred, list_centred(slots));

            SA_TRY_ASSIGN(const std::vector<ScratchRequest> requests,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<ScratchRequest> listed;
                listed.reserve(centred.size());
                for (const Centred& one : centred)
                    listed.push_back(
                        ScratchRequest{one.layout.units, slots[one.slot].gradient.dtype});
                return listed;
            }));

            SA_TRY_ASSIGN(ScratchArena scratch, carve_scratch(engine, requests));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<Entry> entries;
                entries.reserve(centred.size());
                for (std::size_t i = 0; i < centred.size(); ++i)
                    entries.push_back(Entry{slots[centred[i].slot].gradient, scratch.tensors[i],
                                            centred[i].layout});

                return std::unique_ptr<GradientCentralization>(
                    new GradientCentralization(std::move(scratch.storage), std::move(entries)));
            });
        }

        GradientCentralization::GradientCentralization(
            SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
            std::vector<Entry> entries) noexcept
            : arena_(std::move(arena)), entries_(std::move(entries))
        {

        }

        Result<std::size_t> GradientCentralization::record(
            SushiBLAS::TaskRecorder& recorder) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                for (Entry& entry : entries_)
                {
                    DeviceKernels::record_unit_means(recorder, entry.gradient, entry.means,
                                                     entry.layout.units, entry.layout.inner,
                                                     K_MEAN_TASK);
                    DeviceKernels::record_unit_centre(recorder, entry.gradient, entry.means,
                                                      entry.layout.units, entry.layout.inner,
                                                      K_CENTRE_TASK);
                }

                return entries_.size() * K_TASKS_PER_SLOT;
            });
        }

        void GradientCentralization::before_replay(float inverse_loss_scale) noexcept
        {
            static_cast<void>(inverse_loss_scale);
        }

        Result<std::unique_ptr<GradientTransform>> make_gradient_centralization(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(
                context, SushiRuntime::span<const std::string_view>()));

            Result<std::unique_ptr<GradientCentralization>> made =
                GradientCentralization::make(engine, slots);
            SA_TRY(SA_ANNOTATE(made.status(), "{}", context));

            std::unique_ptr<GradientTransform> base = std::move(made).value();
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
