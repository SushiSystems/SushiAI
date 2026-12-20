/**************************************************************************/
/* graph_controls.cpp                                                     */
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
 * @file graph_controls.cpp
 * @brief Implements GraphControls over the section readers of core/graph and core/optim.
 * @author Mustafa Garip
 */

#include "graph_controls.hpp"

#include <string_view>
#include <utility>
#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/rematerialise_section.hpp>
#include <SushiAI/optim/loss_scale_section.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Holds the digits that print a power of two of a double in full. */
            constexpr int K_SCALE_DIGITS = 17;
        } // namespace

        Result<std::unique_ptr<GraphControls>> GraphControls::read(const Config::TrainSpec& spec)
        {
            std::unique_ptr<GraphControls> read(new GraphControls());

            SA_TRY_ASSIGN(read->section_, Graph::read_precision_section(spec.precision));
            SA_TRY_ASSIGN(read->policy_, Graph::make_precision_policy(read->section_));
            SA_TRY_ASSIGN(read->fusion_, Graph::read_fusion_section(spec.fusion));
            SA_TRY_ASSIGN(read->rematerialise_,
                          Graph::read_rematerialise_section(spec.rematerialise));
            SA_TRY_ASSIGN(read->loss_scaling_,
                          Optim::read_loss_scaling(read->section_.loss_scaling,
                                                   read->section_.low.has_value()));

            // A cluster's replicas hold no scaler, and the master applies their gradients.
            SA_FAIL_IF(read->loss_scaling_.has_value() && !spec.cluster.is_null(),
                       StatusCode::Unsupported,
                       "the training file scales the loss and has a 'cluster' section; a "
                       "cluster run states \"loss_scaling\": false in its 'precision'");

            return Result<std::unique_ptr<GraphControls>>(std::move(read));
        }

        void GraphControls::apply(Train::GraphOptions& options) const noexcept
        {
            options.precision = policy_.get();
            options.fusion = fusion_.options();
            options.rematerialise = rematerialise_;
            options.loss_scaling = loss_scaling_.has_value();
        }

        const Graph::PrecisionPolicy* GraphControls::precision() const noexcept
        {
            return policy_.get();
        }

        const std::optional<Optim::LossScaleOptions>& GraphControls::loss_scaling() const noexcept
        {
            return loss_scaling_;
        }

        std::string GraphControls::describe() const
        {
            const std::string_view name = Graph::precision_name(section_);
            if (!loss_scaling_)
                return std::string(name);

            return SushiLog::format_text("{}, loss scale from {}", name,
                                         SushiLog::general(loss_scaling_->initial,
                                                           K_SCALE_DIGITS));
        }

    } // namespace Apps
} // namespace SushiAI
