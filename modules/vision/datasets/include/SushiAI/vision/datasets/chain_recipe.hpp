/**************************************************************************/
/* chain_recipe.hpp                                                       */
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
 * @file chain_recipe.hpp
 * @brief Declares the strategy that builds one training transform chain.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

namespace SushiAI::Vision::Datasets
{
    /**
     * @brief Builds the stages of a pipeline; AugmentPipeline builds one chain per worker.
     *
     * build() is called from any thread and keeps no state, so two chains it returns share
     * nothing.
     */
    class ChainRecipe
    {
        public:
            /** @brief Destroys the recipe through the interface. */
            virtual ~ChainRecipe() = default;

            /** @brief Returns the pipeline name the recipe builds, as a data section says it. */
            [[nodiscard]] virtual std::string_view name() const noexcept = 0;

            /**
             * @brief Builds a chain whose output a sample of @p size is fitted to.
             * @return A chain no other caller holds; the failure of a stage it cannot build.
             */
            [[nodiscard]] virtual Result<Imaging::TransformChain> build(
                Imaging::ImageSize size) const noexcept = 0;
    };
} // namespace SushiAI::Vision::Datasets
