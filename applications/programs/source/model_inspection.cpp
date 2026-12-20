/**************************************************************************/
/* model_inspection.cpp                                                   */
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
 * @file model_inspection.cpp
 * @brief Lists and totals the parameters and buffers of a model and prints them as a table.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "model_inspection.hpp"

#include <algorithm>
#include <ostream>
#include <string>
#include <string_view>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>

#include <SushiAI/dtype/dtype.hpp>

#include "byte_text.hpp"
#include "model_state_entries.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Heads the column of the record names. */
            constexpr std::string_view K_NAME_HEADING = "name";

            /** @brief Holds the width of the kind column. */
            constexpr int K_KIND_WIDTH = 9;

            /** @brief Holds the width of the shape column. */
            constexpr int K_SHAPE_WIDTH = 20;

            /** @brief Holds the width of the element type column. */
            constexpr int K_TYPE_WIDTH = 8;

            /** @brief Holds the width of the scalar count column. */
            constexpr int K_SCALARS_WIDTH = 12;

            /** @brief Returns one line of the table: the heading or the row of a record. */
            template <typename Scalars>
            [[nodiscard]] std::string table_line(std::string_view name, int name_width,
                                                 std::string_view kind, std::string_view shape,
                                                 std::string_view type, const Scalars& scalars)
            {
                return SushiLog::format_text("  {}  {}  {}  {}  {}\n",
                                             SushiLog::left(name, name_width),
                                             SushiLog::left(kind, K_KIND_WIDTH),
                                             SushiLog::left(shape, K_SHAPE_WIDTH),
                                             SushiLog::left(type, K_TYPE_WIDTH),
                                             SushiLog::right(scalars, K_SCALARS_WIDTH));
            }

            /** @brief Returns what the table prints for @p kind. */
            [[nodiscard]] std::string_view kind_text(NN::StateKind kind) noexcept
            {
                return kind == NN::StateKind::Parameter ? "parameter" : "buffer";
            }

            /** @brief Returns the width of the name column: the longest name or the heading. */
            [[nodiscard]] int name_width(const std::vector<NN::StateEntry>& entries) noexcept
            {
                std::size_t width = K_NAME_HEADING.size();
                for (const NN::StateEntry& entry : entries)
                    width = std::max(width, entry.name.size());
                return static_cast<int>(width);
            }

            /** @brief Returns the line of the totals of one kind. */
            [[nodiscard]] std::string totals_line(std::string_view label, const StateTotals& totals)
            {
                return SushiLog::format_text("{} : {} tensors, {} scalars, {}\n", label,
                                             totals.tensors, totals.scalars,
                                             byte_text(totals.bytes));
            }
        } // namespace

        std::uint64_t entry_bytes(const NN::StateEntry& entry) noexcept
        {
            const std::int64_t elements = entry.shape.num_elements();
            if (elements <= 0)
                return 0;
            return static_cast<std::uint64_t>(elements) * dtype_size(entry.dtype);
        }

        ModelInspection total_state(SushiRuntime::span<const NN::StateEntry> entries)
        {
            ModelInspection inspection;
            inspection.entries.assign(entries.begin(), entries.end());

            for (const NN::StateEntry& entry : inspection.entries)
            {
                StateTotals& totals = entry.kind == NN::StateKind::Parameter
                                          ? inspection.parameters
                                          : inspection.buffers;
                ++totals.tensors;
                totals.scalars += entry.shape.num_elements();
                totals.bytes += entry_bytes(entry);
            }

            return inspection;
        }

        Result<ModelInspection> inspect_model(const NN::NodeRegistry& registry,
                                              const Config::ModelSpec& model_spec)
        {
            SA_TRY_ASSIGN(const std::vector<NN::StateEntry> entries,
                          model_state_entries(registry, model_spec));
            return total_state(
                SushiRuntime::span<const NN::StateEntry>(entries.data(), entries.size()));
        }

        void print_model_inspection(std::ostream& out, const ModelInspection& inspection)
        {
            const int width = name_width(inspection.entries);
            out << table_line(K_NAME_HEADING, width, "kind", "shape", "type", "scalars");

            for (const NN::StateEntry& entry : inspection.entries)
            {
                out << table_line(entry.name, width, kind_text(entry.kind),
                                  entry.shape.to_string(), dtype_name(entry.dtype),
                                  entry.shape.num_elements());
            }

            out << "\n"
                << totals_line("parameters", inspection.parameters)
                << totals_line("buffers   ", inspection.buffers);
        }
    } // namespace Apps
} // namespace SushiAI
