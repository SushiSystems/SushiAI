/**************************************************************************/
/* dataset_registry.hpp                                                   */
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
 * @file dataset_registry.hpp
 * @brief Declares the dataset registry, its rows and the builder of a dataset from a type.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Builds one dataset from its configuration attributes.
         * @param engine The engine that allocates and fills the tensors.
         * @param attributes The dataset's own keys; the factory rejects any it does not know.
         * @param context What to call this dataset in a diagnostic.
         * @return The dataset, never null, or the failure that kept it from being built.
         */
        using DatasetFactory = Result<std::unique_ptr<Dataset>> (*)(SushiBLAS::Engine& engine,
                                                                    const Config::Value& attributes,
                                                                    std::string_view context);

        struct FileAudit;

        /**
         * @brief Audits the files one dataset's attributes name, before any batch is read.
         * @return What it found, or the failure that kept it from looking.
         */
        using DatasetFileAuditor = Result<FileAudit> (*)(const Config::Value& attributes,
                                                         std::string_view context);

        class DatasetRegistry;

        /** @brief Holds one section of a dataset that is built of other datasets. */
        struct DatasetSource
        {
            std::string type;      /**< The row that builds it. */
            Config::Value section; /**< Its own keys, with the shared ones filled in. */
            std::string context;   /**< What a diagnostic calls it. */
        };

        /**
         * @brief Lists the sections of the datasets a composed dataset is built of.
         * @return The sections in the order they are built, or why they cannot be read.
         */
        using DatasetSourceLister = Result<std::vector<DatasetSource>> (*)(
            const Config::Value& attributes, std::string_view context);

        /** @brief Builds a dataset out of other datasets of the same registry. */
        using DatasetComposer = Result<std::unique_ptr<Dataset>> (*)(
            const DatasetRegistry& registry, SushiBLAS::Engine& engine,
            const Config::Value& attributes, std::string_view context);

        /**
         * @struct DatasetEntry
         * @brief One row of a DatasetRegistry.
         */
        struct DatasetEntry
        {
            /** @brief The "type" a configuration file spells. */
            std::string_view type;

            /** @brief What builds it. */
            DatasetFactory make;

            /** @brief What audits its files; null for a dataset that reads none. */
            DatasetFileAuditor audit_files = nullptr;

            /** @brief What builds a dataset of datasets; used instead of make when set. */
            DatasetComposer compose = nullptr;

            /** @brief What lists the sections compose builds from; null beside no compose. */
            DatasetSourceLister list_sources = nullptr;
        };

        /** @brief Holds the dataset rows a configuration file may name, by type. */
        class DatasetRegistry final
        {
            public:
                /**
                 * @brief Appends a dataset row.
                 * @param row Its type text must outlive the registry; an empty type or neither
                 *            factory is fatal.
                 * @return InvalidDescription when a row holds the type.
                 */
                [[nodiscard]] Status add(const DatasetEntry& row) noexcept;

                /** @brief Returns the row of @p type, or null when none holds it. */
                [[nodiscard]] const DatasetEntry* find(std::string_view type) const noexcept;

                /**
                 * @brief Returns the rows in the order they were added.
                 * @return A view the next add() invalidates.
                 */
                [[nodiscard]] SushiRuntime::span<const DatasetEntry> rows() const noexcept;

            private:
                /** @brief Holds the rows in insertion order. */
                std::vector<DatasetEntry> rows_;
        };

        /**
         * @brief Adds the "rings" row to @p registry.
         * @param registry The registry the row joins.
         * @return Success, or InvalidDescription when "rings" is already held.
         */
        [[nodiscard]] Status register_datasets(DatasetRegistry& registry) noexcept;

        /**
         * @brief Looks the row of @p type up in @p registry.
         *
         * It needs no engine, so the refusal of an unknown type can be read without one.
         * @return The row, never null; InvalidDescription, naming every type the registry
         *         holds, when @p type is no row.
         */
        [[nodiscard]] Result<const DatasetEntry*> find_dataset_row(const DatasetRegistry& registry,
                                                                   std::string_view type) noexcept;

        /**
         * @brief Builds the dataset named @p type from the rows of @p registry.
         * @param engine The engine that allocates and fills the tensors.
         * @param context What to call the dataset in a diagnostic.
         * @return The dataset, never null; InvalidDescription, naming every type the registry
         *         holds, when @p type is no row; or the failure the type's factory returns.
         */
        [[nodiscard]] Result<std::unique_ptr<Dataset>> make_dataset(
            const DatasetRegistry& registry,
            SushiBLAS::Engine& engine,
            std::string_view type,
            const Config::Value& attributes,
            std::string_view context) noexcept;

    } // namespace Data
} // namespace SushiAI
