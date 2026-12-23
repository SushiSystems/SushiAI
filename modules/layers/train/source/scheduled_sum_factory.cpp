/**************************************************************************/
/* scheduled_sum_factory.cpp                                              */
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
 * @file scheduled_sum_factory.cpp
 * @brief Implements the reader of a sum whose term weights ramp over epochs.
 * @author Mustafa Garip
 */

#include <SushiAI/train/scheduled_sum_factory.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/scheduled_term_weights.hpp>
#include <SushiAI/train/sum_objective.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the key that states the weight a term ends with. */
            constexpr std::string_view K_FINAL_WEIGHT_KEY = "final_weight";

            /** @brief Names the key that states the last epoch of the starting weights. */
            constexpr std::string_view K_RAMP_START_KEY = "ramp_start";

            /** @brief Names the key that states the epochs the ramp spans. */
            constexpr std::string_view K_RAMP_EPOCHS_KEY = "ramp_epochs";

            /** @brief Lists every key of a "scheduled_sum" section. */
            constexpr std::string_view K_SCHEDULED_KEYS[] = {K_SUM_TERMS_KEY, K_RAMP_START_KEY,
                                                             K_RAMP_EPOCHS_KEY};

            /** @brief Reads the whole number under @p key, or returns @p absent without it. */
            [[nodiscard]] Result<std::int64_t> read_count(const Config::SectionReader& reader,
                                                          std::string_view key,
                                                          std::int64_t absent) noexcept
            {
                if (!reader.has(key))
                    return std::int64_t{absent};

                SA_TRY_ASSIGN(const Config::Value* const stated, reader.find(key));

                return Config::read_whole(*stated, reader.member(key));
            }

            /** @brief Reads one term and the ramp of its weight. */
            [[nodiscard]] Status read_ramped_term(const ObjectiveContext& given,
                                                  const Config::Value& entry,
                                                  std::string_view where,
                                                  std::vector<SumTerm>& terms,
                                                  std::vector<WeightRamp>& ramps) noexcept
            {
                const Config::SectionReader reader(entry, where);
                SA_TRY(reader.check_object());
                const Config::Value described = entry.without(K_FINAL_WEIGHT_KEY);
                SA_TRY_ASSIGN(SumTerm term, read_sum_term(given, described, where));

                WeightRamp ramp{term.weight, term.weight};
                if (reader.has(K_FINAL_WEIGHT_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const stated,
                                  reader.find(K_FINAL_WEIGHT_KEY));
                    SA_TRY_ASSIGN(ramp.to, Config::read_real(*stated,
                                                             reader.member(K_FINAL_WEIGHT_KEY)));
                }

                return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate,
                                              [&]() -> Status
                {
                    terms.push_back(std::move(term));
                    ramps.push_back(ramp);
                    return Status();
                });
            }

            /** @brief Returns InvalidDescription when every weight at one end of @p ramps is 0. */
            [[nodiscard]] Status check_ends(const std::vector<WeightRamp>& ramps,
                                            std::string_view context) noexcept
            {
                bool starts = false;
                bool ends = false;
                for (const WeightRamp& ramp : ramps)
                {
                    starts = starts || ramp.from > 0.0;
                    ends = ends || ramp.to > 0.0;
                }
                SA_FAIL_IF(!starts || !ends, StatusCode::InvalidDescription,
                           "{} gives every term the weight 0 at one end of its ramp, so no "
                           "parameter has a gradient there",
                           context);

                return Status();
            }
        } // namespace

        Result<std::unique_ptr<Objective>> make_scheduled_sum(const ObjectiveContext& given,
                                                              const Config::Value& attributes,
                                                              std::string_view context) noexcept
        {
            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.check_keys(Config::KeySpan(K_SCHEDULED_KEYS, 3)));
            SA_TRY_ASSIGN(const Config::Value* const listed,
                          reader.find_of(K_SUM_TERMS_KEY, Config::Kind::Array));
            SA_TRY_ASSIGN(const std::int64_t start, read_count(reader, K_RAMP_START_KEY, 0));
            SA_FAIL_IF(!reader.has(K_RAMP_EPOCHS_KEY), StatusCode::InvalidDescription,
                       "{} states no 'ramp_epochs', the epochs its weights move over", context);
            SA_TRY_ASSIGN(const std::int64_t span, read_count(reader, K_RAMP_EPOCHS_KEY, 0));

            SA_TRY_ASSIGN(const std::vector<Config::Value>& entries, listed->as_array(context));
            const std::string where = reader.member(K_SUM_TERMS_KEY);
            std::vector<SumTerm> terms;
            std::vector<WeightRamp> ramps;
            for (std::size_t index = 0; index < entries.size(); ++index)
                SA_TRY(read_ramped_term(given, entries[index], Config::entry_of(where, index),
                                        terms, ramps));

            SA_TRY(check_ends(ramps, context));
            SA_TRY_ASSIGN(std::unique_ptr<const TermWeights> weights,
                          ScheduledTermWeights::make(std::move(ramps), start, span));
            SA_TRY_ASSIGN(std::unique_ptr<SumObjective> made,
                          SumObjective::make(std::move(terms), std::move(weights),
                                             K_SCHEDULED_SUM_TYPE));
            std::unique_ptr<Objective> base = std::move(made);

            return std::move(base);
        }

    } // namespace Train
} // namespace SushiAI
