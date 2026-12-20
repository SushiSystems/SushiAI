/**************************************************************************/
/* clip_by_block_rms.cpp                                                  */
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
 * @file clip_by_block_rms.cpp
 * @brief Implements ClipByBlockRMS: one norm and one scaling per gradient, and its reader.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/clip_by_block_rms.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/ops/ops.hpp>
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
            /** @brief Names the scaling task; proved below to be the OpID's own string. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.gradient_block_rms";
            static_assert(Ops::K_GRADIENT_BLOCK_RMS.name == std::string_view(K_TASK_NAME),
                          "the task's name must be the string its OpID hashes");

            /** @brief Names the key that states the threshold. */
            constexpr std::string_view K_THRESHOLD_KEY = "threshold";

            /** @brief Every key a "clip_by_block_rms" entry accepts. */
            constexpr std::string_view K_KEYS[] = {K_THRESHOLD_KEY};

            /** @brief Holds the number of tasks recorded per gradient: a norm and a scaling. */
            constexpr std::size_t K_TASKS_PER_GRADIENT = 2;
        } // namespace

        Result<std::unique_ptr<ClipByBlockRMS>> ClipByBlockRMS::make(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            double threshold) noexcept
        {
            SA_TRY(check_transform_slots(slots, K_CLIP_BY_BLOCK_RMS_TYPE));
            SA_TRY(check_clip_bound(threshold, "The threshold of a clip by block RMS"));
            SA_TRY_ASSIGN(std::vector<SushiBLAS::Tensor> gradients, copy_gradients(slots));

            SA_TRY_ASSIGN(const std::vector<ScratchRequest> requests,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<ScratchRequest> listed;
                listed.reserve(slots.size());
                for (const ParameterSlot& slot : slots)
                    listed.push_back(ScratchRequest{1, slot.gradient.dtype});
                return listed;
            }));

            SA_TRY_ASSIGN(ScratchArena scratch, carve_scratch(engine, requests));
            SA_TRY_ASSIGN(StepScalars scalars, StepScalars::make(engine, 2));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ClipByBlockRMS>(
                    new ClipByBlockRMS(std::move(gradients), std::move(scratch.storage),
                                       std::move(scratch.tensors), std::move(scalars),
                                       threshold));
            });
        }

        ClipByBlockRMS::ClipByBlockRMS(std::vector<SushiBLAS::Tensor> gradients,
                                       SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                                       std::vector<SushiBLAS::Tensor> norms,
                                       StepScalars scalars, double threshold) noexcept
            : gradients_(std::move(gradients)), arena_(std::move(arena)),
              norms_(std::move(norms)), scalars_(std::move(scalars)), threshold_(threshold)
        {
            before_replay(1.0f);
        }

        Result<std::size_t> ClipByBlockRMS::record(SushiBLAS::TaskRecorder& recorder) noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                SushiBLAS::ReductionOps reductions(recorder);
                const float* const scalars = scalars_.device_pointer();
                for (std::size_t i = 0; i < gradients_.size(); ++i)
                {
                    reductions.nrm2(gradients_[i], norms_[i]);
                    DeviceKernels::record_gradient_block_rms(
                        recorder, gradients_[i], norms_[i], scalars, K_TASK_NAME,
                        Ops::K_GRADIENT_BLOCK_RMS.id);
                }

                return gradients_.size() * K_TASKS_PER_GRADIENT;
            });
        }

        void ClipByBlockRMS::before_replay(float inverse_loss_scale) noexcept
        {
            const std::array<float, 2> values{static_cast<float>(threshold_),
                                              inverse_loss_scale};
            scalars_.write(SushiRuntime::span<const float>(values.data(), values.size()));
        }

        Result<std::unique_ptr<GradientTransform>> make_clip_by_block_rms(
            SushiBLAS::Engine& engine, SushiRuntime::span<const ParameterSlot> slots,
            const Config::Value& attributes, std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, as_span(K_KEYS)));
            SA_TRY_ASSIGN(const double threshold,
                          read_stated_real(attributes, K_THRESHOLD_KEY, context));

            Result<std::unique_ptr<ClipByBlockRMS>> made =
                ClipByBlockRMS::make(engine, slots, threshold);
            SA_TRY(SA_ANNOTATE(made.status(), "{}", context));

            std::unique_ptr<GradientTransform> base = std::move(made).value();
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
