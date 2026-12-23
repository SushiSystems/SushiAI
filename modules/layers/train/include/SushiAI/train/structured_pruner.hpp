/**************************************************************************/
/* structured_pruner.hpp                                                  */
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
 * @file structured_pruner.hpp
 * @brief Declares which channels a pruning keeps and the model file it makes.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/channel_group.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds, for each group, the channels it keeps, in ascending order. */
        using KeptChannels = std::vector<std::vector<std::int64_t>>;

        /**
         * @brief Keeps the highest scoring channels of each group.
         * @param scores One score per channel of each group of @p groups.
         * @param sparsity The share of each group's channels dropped; at least one is kept.
         * @return The kept channels, or InvalidDescription for a sparsity outside [0, 1) or
         *         scores that do not match the groups.
         */
        [[nodiscard]] Result<KeptChannels> keep_channels(
            const std::vector<ChannelGroup>& groups,
            const std::vector<std::vector<double>>& scores, double sparsity) noexcept;

        /**
         * @brief Returns @p spec with each producer's "units" or "filters" set to what it keeps.
         */
        [[nodiscard]] Result<Config::ModelSpec> narrow_model(
            const Config::ModelSpec& spec, const std::vector<ChannelGroup>& groups,
            const KeptChannels& kept) noexcept;

    } // namespace Train
} // namespace SushiAI
