/**************************************************************************/
/* logit_scale.hpp                                                        */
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
 * @file logit_scale.hpp
 * @brief Declares the node that publishes a trainable logit scale and bias, one row per sample.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Names the port that holds exp(log_scale) in each row. */
        inline constexpr std::string_view K_LOGIT_SCALE_PORT = "scale";

        /** @brief Names the port that holds the bias in each row. */
        inline constexpr std::string_view K_LOGIT_BIAS_PORT = "bias";

        /**
         * @brief Publishes exp(log_scale) and a bias, each [N, 1], for a contrastive loss.
         *
         * The parameters are "log_scale" [1] and "bias" [1]. The input is read for its batch
         * size alone.
         */
        class LogitScale final : public Node
        {
            public:
                /**
                 * @brief Builds the node.
                 * @param initial_scale The starting exp(log_scale), above zero.
                 * @param initial_bias The starting bias.
                 */
                LogitScale(double initial_scale, double initial_bias) noexcept;

                /** @brief Emits the two columns and appends them in the order of ports(). */
                [[nodiscard]] Status forward(const Trace& trace, ValueSpan inputs,
                                             std::vector<Graph::ValueID>& outputs) override;

                /** @brief Returns one. */
                [[nodiscard]] std::size_t input_count() const noexcept override;

                /** @brief Visits "log_scale" and "bias" once a trace declared them. */
                void walk_state(std::string_view prefix, const StateVisitor& visitor) override;

                /** @brief Lists the ports K_LOGIT_SCALE_PORT and K_LOGIT_BIAS_PORT. */
                [[nodiscard]] SushiRuntime::span<const Port> ports() const noexcept override;

            private:
                double initial_scale_;

                double initial_bias_;

                Parameter log_scale_{};

                Parameter bias_{};

                Port ports_[2];
        };

        /**
         * @brief Builds the node of a "logit_scale" row.
         * @param attributes "init_scale", above zero and 1 / 0.07 unless stated, and
         *        "init_bias", 0 unless stated.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_logit_scale_node(
            ShapeSpan inputs, const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
