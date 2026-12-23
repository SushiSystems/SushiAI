/**************************************************************************/
/* channel_group.hpp                                                      */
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
 * @file channel_group.hpp
 * @brief Declares the channels a pruned model can drop together, found along its chains.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/model_state.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief The output channels of a "linear" or "conv2d" row, the rows between that keep
         *        them and the next "linear" or "conv2d" row that reads them.
         */
        struct ChannelGroup
        {
            std::size_t producer = 0;            /**< The row whose outputs are dropped. */
            std::vector<std::size_t> norms;      /**< Its "batchnorm2d" rows between. */
            std::size_t consumer = 0;            /**< The row whose inputs follow them. */
            std::int64_t channels = 0;           /**< The producer's output channels. */
            std::int64_t positions = 1;          /**< Consumer inputs per channel, after flatten. */
        };

        /**
         * @brief Finds the groups of @p spec whose every row has a single reader.
         *
         * A row that publishes, feeds two rows or is read through a channel mixing row keeps
         * its width; so does a grouped convolution.
         * @return The groups in producer order, or InvalidDescription for a @p state that does
         *         not hold the rows' weights.
         */
        [[nodiscard]] Result<std::vector<ChannelGroup>> find_channel_groups(
            const Config::ModelSpec& spec, const NN::ModelState& state) noexcept;

    } // namespace Train
} // namespace SushiAI
