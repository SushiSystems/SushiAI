/**************************************************************************/
/* transform_chain.cpp                                                    */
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
 * @file transform_chain.cpp
 * @brief Implements the gates and the random streams of a transform chain.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/transform_chain.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/random.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Tells whether the epoch of a draw lies in the window of a gate. */
        [[nodiscard]] bool is_open(const StageGate& gate, const SampleDraw& draw) noexcept
        {
            if (draw.epoch < gate.start_epoch || draw.epoch >= gate.end_epoch)
                return false;

            return gate.close_epochs == 0 || draw.run_epochs == 0 ||
                   draw.epoch < draw.run_epochs - gate.close_epochs;
        }
    } // namespace

    Status TransformChain::add(AnyTransform transform, const StageGate& gate) noexcept
    {
        SA_FAIL_IF(!(gate.probability >= 0.0f && gate.probability <= 1.0f),
                   StatusCode::InvalidDescription,
                   "TransformChain: a stage probability of {} is outside [0, 1]",
                   gate.probability);
        SA_FAIL_IF(gate.start_epoch < 0 || gate.close_epochs < 0, StatusCode::InvalidDescription,
                   "TransformChain: a stage opens at epoch {} and closes the last {}; neither is "
                   "below 0",
                   gate.start_epoch, gate.close_epochs);
        const bool is_null = std::visit([](const auto& held) { return held == nullptr; },
                                        transform);
        SA_FAIL_IF(is_null, StatusCode::InvalidDescription,
                   "TransformChain: stage {} has no transform", stages_.size());

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            stages_.push_back(Stage{std::move(transform), gate});
            return Status();
        });
    }

    bool TransformChain::needs_partners() const noexcept
    {
        for (const Stage& stage : stages_)
        {
            if (std::holds_alternative<std::unique_ptr<PartnerTransform>>(stage.transform))
                return true;
        }

        return false;
    }

    Status TransformChain::check_content(const SampleContent& content) const noexcept
    {
        for (const Stage& stage : stages_)
        {
            if (const auto* const spatial =
                    std::get_if<std::unique_ptr<SpatialTransform>>(&stage.transform))
                SA_TRY((*spatial)->check_content(content));
            else if (const auto* const partner =
                         std::get_if<std::unique_ptr<PartnerTransform>>(&stage.transform))
                SA_TRY((*partner)->check_content(content));
        }

        return Status();
    }

    Status TransformChain::apply(SampleCanvas& canvas, const PartnerContext* partners,
                                 const SampleDraw& draw) noexcept
    {
        SA_FAIL_IF(partners == nullptr && needs_partners(), StatusCode::InvalidDescription,
                   "TransformChain: a partner stage was given no partner context");

        const Random base = make_sample_random(draw.seed, draw.epoch, draw.index);
        Random shared = base;

        for (std::size_t k = 0; k < stages_.size(); ++k)
        {
            Stage& stage = stages_[k];
            if (!is_open(stage.gate, draw))
                continue;

            Random own = base.derive(static_cast<std::uint64_t>(k));
            Random& random = streams_ == StreamPolicy::Shared ? shared : own;
            if (stage.gate.probability < 1.0f && !random.bernoulli(stage.gate.probability))
                continue;

            if (auto* pixel = std::get_if<std::unique_ptr<PixelTransform>>(&stage.transform))
                SA_TRY((*pixel)->apply(canvas.image, random));
            else if (auto* spatial =
                         std::get_if<std::unique_ptr<SpatialTransform>>(&stage.transform))
                SA_TRY((*spatial)->apply(canvas, random));
            else
                SA_TRY(std::get<std::unique_ptr<PartnerTransform>>(stage.transform)
                           ->apply(canvas, *partners, random));
        }

        return Status();
    }
} // namespace SushiAI::Vision::Imaging
