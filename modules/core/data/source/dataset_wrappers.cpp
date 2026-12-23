/**************************************************************************/
/* dataset_wrappers.cpp                                                   */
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
 * @file dataset_wrappers.cpp
 * @brief Implements the reading of the wrapper keys and the order of the wrappers.
 * @author Mustafa Garip
 */

#include <SushiAI/data/dataset_wrappers.hpp>

#include <limits>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/data/batch_transform_config.hpp>
#include <SushiAI/data/transformed_dataset.hpp>

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Reads @p key as a count of at least @p lowest, else @p fallback. */
            [[nodiscard]] Result<std::int32_t> read_count(const Config::Value& section,
                                                          std::string_view key,
                                                          std::int32_t fallback,
                                                          std::int64_t lowest,
                                                          std::string_view context) noexcept
            {
                if (!section.has(key))
                    return fallback;

                constexpr std::int64_t K_HIGHEST = std::numeric_limits<std::int32_t>::max();
                const std::string where = Config::member_of(context, key);
                SA_TRY_ASSIGN(const Config::Value& stated, section.at(key, where));
                SA_TRY_ASSIGN(const std::int64_t read, stated.as_int(where));
                SA_FAIL_IF(read < lowest || read > K_HIGHEST, StatusCode::InvalidDescription,
                           "{} is {}; it must be between {} and {}", where, read, lowest,
                           K_HIGHEST);
                return static_cast<std::int32_t>(read);
            }

            /** @brief Reads "workers" and "prefetch"; empty for 0 or no workers. */
            [[nodiscard]] Result<std::optional<LoaderOptions>> read_loader(
                const Config::Value& section, std::string_view context) noexcept
            {
                SA_TRY_ASSIGN(const std::int32_t workers,
                              read_count(section, K_WORKERS_KEY, 0, 0, context));
                SA_FAIL_IF(workers == 0 && section.has(K_PREFETCH_KEY),
                           StatusCode::InvalidDescription,
                           "{} is stated and {} is 0; batches are read ahead by worker threads",
                           Config::member_of(context, K_PREFETCH_KEY),
                           Config::member_of(context, K_WORKERS_KEY));
                if (workers == 0)
                    return std::optional<LoaderOptions>();

                LoaderOptions options;
                options.workers = workers;
                SA_TRY_ASSIGN(options.prefetch,
                              read_count(section, K_PREFETCH_KEY, workers, 1, context));
                return std::optional<LoaderOptions>(options);
            }
        } // namespace

        Result<DatasetWrappers> read_wrappers(const Config::Value& section,
                                              std::string_view context) noexcept
        {
            DatasetWrappers wrappers;
            SA_TRY_ASSIGN(wrappers.loader, read_loader(section, context));
            if (!section.has(K_BATCH_TRANSFORMS_KEY))
                return Result<DatasetWrappers>(std::move(wrappers));

            SA_TRY_ASSIGN(const Config::Value& stated,
                          section.at(K_BATCH_TRANSFORMS_KEY, context));
            SA_TRY_ASSIGN(wrappers.transform,
                          make_batch_transform(
                              stated, Config::member_of(context, K_BATCH_TRANSFORMS_KEY)));

            const Config::Value absent = Config::Value::integer(0);
            SA_TRY_ASSIGN(const std::int64_t seed,
                          section.at_or("seed", absent)
                              .as_int(Config::member_of(context, "seed")));
            wrappers.seed = static_cast<std::uint64_t>(seed);
            return Result<DatasetWrappers>(std::move(wrappers));
        }

        Result<std::unique_ptr<Dataset>> apply_wrappers(DatasetWrappers wrappers,
                                                        std::unique_ptr<Dataset> dataset,
                                                        SushiBLAS::Engine& engine) noexcept
        {
            if (wrappers.transform != nullptr)
            {
                SA_TRY_ASSIGN(std::unique_ptr<TransformedDataset> wrapped,
                              TransformedDataset::make(std::move(dataset),
                                                       std::move(wrappers.transform), engine,
                                                       wrappers.seed));
                dataset = std::move(wrapped);
            }
            if (!wrappers.loader.has_value())
                return Result<std::unique_ptr<Dataset>>(std::move(dataset));

            SA_TRY_ASSIGN(std::unique_ptr<ThreadedLoader> threaded,
                          ThreadedLoader::make(std::move(dataset), *wrappers.loader));
            return std::unique_ptr<Dataset>(std::move(threaded));
        }
    } // namespace Data
} // namespace SushiAI
