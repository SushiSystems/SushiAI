/**************************************************************************/
/* pruned_state.hpp                                                       */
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
 * @file pruned_state.hpp
 * @brief Declares the copy of the kept slices of a model's state into the narrowed model.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/train/channel_group.hpp>
#include <SushiAI/train/structured_pruner.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Copies every entry of @p from into @p to, keeping the slices of the channels
         *        @p kept names.
         * @param spec The model @p from belongs to; @p to is the state of its narrowed form.
         * @return Success, or InvalidDescription for an entry of @p to that @p from cannot fill.
         */
        [[nodiscard]] Status copy_kept_state(NN::ModelState& from, NN::ModelState& to,
                                             const Config::ModelSpec& spec,
                                             const std::vector<ChannelGroup>& groups,
                                             const KeptChannels& kept) noexcept;

    } // namespace Train
} // namespace SushiAI
