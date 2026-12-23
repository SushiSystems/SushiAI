/**************************************************************************/
/* dataset_wrappers.hpp                                                   */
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
 * @file dataset_wrappers.hpp
 * @brief Declares the batch transform and the loader a data section may wrap a dataset in.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/batch_transform.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/threaded_loader.hpp>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Names the key of the count of threads that read batches ahead. */
        inline constexpr std::string_view K_WORKERS_KEY = "workers";

        /** @brief Names the key of the count of batches read ahead. */
        inline constexpr std::string_view K_PREFETCH_KEY = "prefetch";

        /** @brief Holds what a data section wraps its dataset in. */
        struct DatasetWrappers
        {
            std::unique_ptr<BatchTransform> transform; /**< Null for none. */
            std::optional<LoaderOptions> loader;       /**< Empty for no workers. */
            std::uint64_t seed = 0;                    /**< Seeds the transform. */
        };

        /**
         * @brief Reads "batch_transforms", "workers", "prefetch" and "seed".
         *
         * It runs before the dataset is built, so a refused key costs no build.
         * "prefetch" defaults to the worker count.
         * @return The wrappers, or InvalidDescription naming the key refused.
         */
        [[nodiscard]] Result<DatasetWrappers> read_wrappers(const Config::Value& section,
                                                            std::string_view context) noexcept;

        /**
         * @brief Wraps @p dataset in the transform, then the loader, so workers transform.
         * @return The wrapped dataset, or what the transform refuses of the dataset.
         */
        [[nodiscard]] Result<std::unique_ptr<Dataset>> apply_wrappers(
            DatasetWrappers wrappers, std::unique_ptr<Dataset> dataset,
            SushiBLAS::Engine& engine) noexcept;
    } // namespace Data
} // namespace SushiAI
