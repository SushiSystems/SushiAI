/**************************************************************************/
/* footprint_remedies.cpp                                                 */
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
 * @file footprint_remedies.cpp
 * @brief Holds one function a remedy and the table that lists them.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "footprint_remedies.hpp"

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

#include "byte_text.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Names the value of "rematerialise" that keeps every stored result. */
            constexpr std::string_view K_REMATERIALISE_OFF = "off";

            /** @brief Returns the sentence of one remedy, or nothing when it does not apply. */
            using Remedy = std::optional<std::string> (*)(const RunFootprint& footprint,
                                                          const Config::TrainSpec& spec);

            /** @brief Suggests fewer rows a batch when the step's arenas hold bytes. */
            [[nodiscard]] std::optional<std::string> smaller_batch(const RunFootprint& footprint,
                                                                   const Config::TrainSpec&)
            {
                const std::uint64_t arenas = arena_bytes(footprint);
                if (arenas == 0)
                    return std::nullopt;
                return SushiLog::format_text(
                    "a smaller batch in the data block, with \"grad_accum_steps\" raised by the "
                    "same factor, shrinks the arenas of {} and keeps the rows of an update",
                    byte_text(arenas));
            }

            /** @brief Suggests half precision when the file names no precision. */
            [[nodiscard]] std::optional<std::string> half_precision(const RunFootprint& footprint,
                                                                    const Config::TrainSpec& spec)
            {
                if (arena_bytes(footprint) == 0 || !spec.precision.is_null())
                    return std::nullopt;
                return std::string("\"precision\": \"fp16\" halves the results of the "
                                   "compute-bound operations in the arenas");
            }

            /** @brief Suggests recomputing column matrices when the file switched that off. */
            [[nodiscard]] std::optional<std::string> rematerialised_columns(
                const RunFootprint&, const Config::TrainSpec& spec)
            {
                if (spec.rematerialise.is_null())
                    return std::nullopt;
                const Result<const std::string&> stated =
                    spec.rematerialise.as_string("'rematerialise'");
                if (!stated.has_value() || stated.value() != K_REMATERIALISE_OFF)
                    return std::nullopt;
                return std::string("\"rematerialise\": \"im2col\" recomputes each stored column "
                                   "matrix at its later readers and no longer holds it between "
                                   "them");
            }

            /** @brief Suggests a one-buffer optimizer when the state exceeds the parameters. */
            [[nodiscard]] std::optional<std::string> lighter_optimizer(
                const RunFootprint& footprint, const Config::TrainSpec&)
            {
                if (footprint.optimizer_state <= footprint.parameters)
                    return std::nullopt;
                return SushiLog::format_text(
                    "an optimizer that keeps one buffer a parameter, such as \"lion\", holds {} "
                    "less",
                    byte_text(footprint.optimizer_state - footprint.parameters));
            }

            /** @brief Suggests a run without an average when a keeper holds tensors. */
            [[nodiscard]] std::optional<std::string> no_average(const RunFootprint& footprint,
                                                                const Config::TrainSpec& spec)
            {
                if (footprint.kept_state == 0 || spec.ema.is_null())
                    return std::nullopt;
                return SushiLog::format_text("a run without \"ema\" holds {} less",
                                             byte_text(footprint.kept_state));
            }

            /** @brief Lists the remedies in the order a report prints them. */
            constexpr Remedy K_REMEDIES[] = {smaller_batch, half_precision,
                                             rematerialised_columns, lighter_optimizer,
                                             no_average};
        } // namespace

        std::vector<std::string> suggest_remedies(const RunFootprint& footprint,
                                                  const Config::TrainSpec& spec)
        {
            std::vector<std::string> remedies;

            for (const Remedy remedy : K_REMEDIES)
            {
                std::optional<std::string> sentence = remedy(footprint, spec);
                if (sentence.has_value())
                    remedies.push_back(std::move(*sentence));
            }

            return remedies;
        }
    } // namespace Apps
} // namespace SushiAI
