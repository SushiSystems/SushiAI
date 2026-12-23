/**************************************************************************/
/* dataset_registry.cpp                                                   */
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
 * @file dataset_registry.cpp
 * @brief Implements the dataset registry, its "rings" row and make_dataset over a registry.
 * @author Mustafa Garip
 */

#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/mixture_dataset.hpp>

#include <memory>
#include <string>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Joins the types of @p rows into "'a', 'b'" for a diagnostic. */
            [[nodiscard]] std::string list_types(SushiRuntime::span<const DatasetEntry> rows)
            {
                std::string listed;
                for (const DatasetEntry& row : rows)
                {
                    if (!listed.empty())
                        listed.append(", ");

                    listed.append("'").append(row.type).append("'");
                }

                return listed;
            }

        } // namespace

        Status DatasetRegistry::add(const DatasetEntry& row) noexcept
        {
            SA_FATAL_IF(row.type.empty(), "A dataset row needs a non-empty type");
            SA_FATAL_IF(row.make == nullptr && row.compose == nullptr,
                        "The dataset row '{}' has no factory", row.type);

            SA_FAIL_IF(find(row.type) != nullptr, StatusCode::InvalidDescription,
                       "dataset type '{}' is already registered", row.type);

            return Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                rows_.push_back(row);
                return Status();
            });
        }

        const DatasetEntry* DatasetRegistry::find(std::string_view type) const noexcept
        {
            for (const DatasetEntry& row : rows_)
            {
                if (row.type == type)
                    return &row;
            }

            return nullptr;
        }

        SushiRuntime::span<const DatasetEntry> DatasetRegistry::rows() const noexcept
        {
            return SushiRuntime::span<const DatasetEntry>(rows_.data(), rows_.size());
        }

        Status register_datasets(DatasetRegistry& registry) noexcept
        {
            SA_TRY(registry.add(DatasetEntry{"rings", &make_rings}));
            return registry.add(DatasetEntry{K_MIXTURE_TYPE, nullptr, nullptr, &make_mixture,
                                             &list_mixture_sources});
        }

        Result<const DatasetEntry*> find_dataset_row(const DatasetRegistry& registry,
                                                     std::string_view type) noexcept
        {
            const DatasetEntry* const row = registry.find(type);
            SA_FAIL_IF(row == nullptr, StatusCode::InvalidDescription,
                       "unknown dataset type '{}'; this build has: {}", type,
                       list_types(registry.rows()));

            return row;
        }

        Result<std::unique_ptr<Dataset>> make_dataset(const DatasetRegistry& registry,
                                                      SushiBLAS::Engine& engine,
                                                      std::string_view type,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(const DatasetEntry* const row, find_dataset_row(registry, type));

            if (row->compose != nullptr)
                return row->compose(registry, engine, attributes, context);
            return row->make(engine, attributes, context);
        }

    } // namespace Data
} // namespace SushiAI
