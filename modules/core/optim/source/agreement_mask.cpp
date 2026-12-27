/**************************************************************************/
/* agreement_mask.cpp                                                     */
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
 * @file agreement_mask.cpp
 * @brief Implements AgreementMask: its tensors and the three tasks that fill one mask.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/agreement_mask.hpp>

#include <cstddef>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiLog/text/text_format.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/failure/check.hpp>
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
            /** @brief Names the task that writes the mask. */
            constexpr const char* K_MASK_TASK = "sushiai.optim.agreement_mask";
            static_assert(Ops::K_AGREEMENT_MASK.name == std::string_view(K_MASK_TASK),
                          "the mask task's name must be the string its OpID hashes");

            /** @brief Names the task that divides the mask by its mean. */
            constexpr const char* K_SCALE_TASK = "sushiai.optim.agreement_scale";
            static_assert(Ops::K_AGREEMENT_SCALE.name == std::string_view(K_SCALE_TASK),
                          "the scale task's name must be the string its OpID hashes");
        } // namespace

        Result<std::unique_ptr<AgreementMask>> AgreementMask::make(
            SushiBLAS::Engine& engine, const std::vector<ParameterSlot>& parameters) noexcept
        {
            std::vector<Entry> entries;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                entries.reserve(parameters.size());
                for (const ParameterSlot& slot : parameters)
                {
                    Entry entry;
                    SA_TRY_ASSIGN(entry.mask, allocate_like(engine, slot.parameter));
                    SA_TRY_ASSIGN(entry.mean,
                                  allocate_tensor(engine, Shape{1}, slot.parameter.dtype));
                    entries.push_back(std::move(entry));
                }
                return Status();
            }));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<AgreementMask>(new AgreementMask(std::move(entries)));
            });
        }

        AgreementMask::AgreementMask(std::vector<Entry> entries) noexcept
            : entries_(std::move(entries))
        {

        }

        SushiBLAS::Tensor& AgreementMask::record(SushiBLAS::TaskRecorder& recorder,
                                                 std::size_t index,
                                                 const AgreementOperands& operands)
        {
            SA_FATAL_IF(index >= entries_.size(),
                        "This agreement mask covers {} slots; there is no slot {}",
                        entries_.size(), index);
            SA_FATAL_IF(operands.gradient == nullptr || operands.momentum == nullptr
                            || operands.scalars == nullptr,
                        "The agreement mask of slot {} needs a gradient, a momentum and the "
                        "scalars of the step", index);

            Entry& entry = entries_[index];
            DeviceKernels::record_agreement_mask(
                recorder, entry.mask, *operands.gradient, *operands.momentum,
                view_of(*operands.scalars, operands.beta),
                view_of(*operands.scalars, operands.inverse_loss_scale), operands.clip,
                K_MASK_TASK, Ops::K_AGREEMENT_MASK.id);

            SushiBLAS::ReductionOps reductions(recorder);
            reductions.mean(entry.mask, entry.mean);

            DeviceKernels::record_agreement_scale(recorder, entry.mask, entry.mean,
                                                  K_AGREEMENT_FLOOR, K_SCALE_TASK,
                                                  Ops::K_AGREEMENT_SCALE.id);
            return entry.mask;
        }
    } // namespace Optim
} // namespace SushiAI
