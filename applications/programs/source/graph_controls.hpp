/**************************************************************************/
/* graph_controls.hpp                                                     */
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
 * @file graph_controls.hpp
 * @brief Declares GraphControls, what a training file asks of the graph of its run.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/fusion_section.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/precision_section.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @class GraphControls
         * @brief Holds what the "precision", "fusion" and "rematerialise" keys of a training
         *        file ask of the graph of a run, and the policy and lists a trace reads them from.
         */
        class GraphControls final
        {
            public:
                /**
                 * @brief Reads the three keys of @p spec.
                 * @return The controls; the refusal of a section reader; or Unsupported for a
                 *         file that scales the loss and has a "cluster" section.
                 */
                [[nodiscard]] static Result<std::unique_ptr<GraphControls>> read(
                    const Config::TrainSpec& spec);

                GraphControls(const GraphControls&) = delete;
                GraphControls& operator=(const GraphControls&) = delete;
                GraphControls(GraphControls&&) = delete;
                GraphControls& operator=(GraphControls&&) = delete;
                ~GraphControls() = default;

                /**
                 * @brief Writes the controls into the options of a trace.
                 * @param options Read while this object lives: it views the policy and the lists.
                 */
                void apply(Train::GraphOptions& options) const noexcept;

                /** @brief Returns the precision policy of the run; null narrows nothing. */
                [[nodiscard]] const Graph::PrecisionPolicy* precision() const noexcept;

                /** @brief Returns the options of the loss scaler; unset scales no loss. */
                [[nodiscard]] const std::optional<Optim::LossScaleOptions>& loss_scaling()
                    const noexcept;

                /** @brief Returns the line the header of a run prints for the precision. */
                [[nodiscard]] std::string describe() const;

            private:
                GraphControls() = default;

                /// @brief What the "precision" value states.
                Graph::PrecisionSection section_;

                /// @brief The policy of the section; null narrows nothing.
                std::unique_ptr<Graph::PrecisionPolicy> policy_;

                /// @brief What the "fusion" value states.
                Graph::FusionSection fusion_;

                /// @brief Whether stored im2col results are recomputed at their later readers.
                bool rematerialise_ = true;

                /// @brief The options of the loss scaler; unset scales no loss.
                std::optional<Optim::LossScaleOptions> loss_scaling_;
        };

    } // namespace Apps
} // namespace SushiAI
