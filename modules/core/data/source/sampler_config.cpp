/**************************************************************************/
/* sampler_config.cpp                                                     */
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
 * @file sampler_config.cpp
 * @brief Implements the sampler types and the class weights they derive.
 * @author Mustafa Garip
 */

#include <SushiAI/data/sampler_config.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/repeated_sampler.hpp>
#include <SushiAI/data/weighted_sampler.hpp>

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Returns how many samples carry each category, at least once. */
            [[nodiscard]] Result<std::vector<double>> count_categories(
                const SampleCategories& categories, std::string_view context) noexcept
            {
                SA_FAIL_IF(categories.count <= 0, StatusCode::InvalidDescription,
                           "{} weighs classes, and the data states no class count", context);
                return Detail::guard_value(Detail::SeamPhase::Allocate,
                                           [&]() -> Result<std::vector<double>>
                {
                    std::vector<double> seen(static_cast<std::size_t>(categories.count), 0.0);
                    std::vector<std::int32_t> distinct;
                    double total = 0.0;
                    for (const std::vector<std::int32_t>& of : categories.of)
                    {
                        distinct.assign(of.begin(), of.end());
                        std::sort(distinct.begin(), distinct.end());
                        distinct.erase(std::unique(distinct.begin(), distinct.end()),
                                       distinct.end());
                        for (const std::int32_t category : distinct)
                        {
                            SA_FAIL_IF(category < 0 || category >= categories.count,
                                       StatusCode::InvalidDescription,
                                       "{}: a sample carries class {} outside [0, {})", context,
                                       category, categories.count);
                            seen[static_cast<std::size_t>(category)] += 1.0;
                            total += 1.0;
                        }
                    }
                    SA_FAIL_IF(total == 0.0, StatusCode::InvalidDescription,
                               "{} weighs classes, and no sample carries one", context);
                    return Result<std::vector<double>>(std::move(seen));
                });
            }

            /**
             * @brief Returns each sample's weight, the largest of its categories' weights.
             *
             * A sample with no category takes the smallest category weight.
             */
            [[nodiscard]] std::vector<double> weigh(const SampleCategories& categories,
                                                    const std::vector<double>& weight_of)
            {
                double background = 0.0;
                for (const double weight : weight_of)
                {
                    if (weight > 0.0 && (background == 0.0 || weight < background))
                        background = weight;
                }

                std::vector<double> weights;
                weights.reserve(categories.of.size());
                for (const std::vector<std::int32_t>& of : categories.of)
                {
                    double weight = of.empty() ? background : 0.0;
                    for (const std::int32_t category : of)
                        weight = std::max(weight, weight_of[static_cast<std::size_t>(category)]);
                    weights.push_back(weight);
                }
                return weights;
            }

            [[nodiscard]] Result<std::unique_ptr<IndexSampler>> as_sampler(
                Result<std::unique_ptr<WeightedSampler>> made) noexcept
            {
                SA_TRY_ASSIGN(std::unique_ptr<WeightedSampler> sampler, std::move(made));
                return std::unique_ptr<IndexSampler>(std::move(sampler));
            }

            [[nodiscard]] Result<std::unique_ptr<IndexSampler>> make_weighted(
                const Config::Value& section, std::string_view context,
                const SampleCategories& categories, std::uint64_t seed) noexcept
            {
                SA_TRY_ASSIGN(const std::vector<double> seen,
                              count_categories(categories, context));
                std::vector<double> weight_of(seen.size(), 0.0);

                if (section.has("class_weights"))
                {
                    const std::string where = Config::member_of(context, "class_weights");
                    SA_TRY_ASSIGN(const Config::Value& stated, section.at("class_weights", where));
                    SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                                  Config::read_array(stated, where));
                    SA_FAIL_IF(entries->size() != weight_of.size() || section.has("power"),
                               StatusCode::InvalidDescription,
                               "{} states {} weights; the data has {} classes and takes "
                               "'class_weights' or 'power', not both",
                               where, entries->size(), weight_of.size());
                    for (std::size_t i = 0; i < entries->size(); ++i)
                    {
                        SA_TRY_ASSIGN(weight_of[i],
                                      Config::read_real((*entries)[i],
                                                        Config::entry_of(where, i)));
                    }
                }
                else
                {
                    double power = 1.0;
                    if (section.has("power"))
                    {
                        const std::string where = Config::member_of(context, "power");
                        SA_TRY_ASSIGN(const Config::Value& stated, section.at("power", where));
                        SA_TRY_ASSIGN(power, Config::read_real(stated, where));
                    }
                    for (std::size_t i = 0; i < seen.size(); ++i)
                        weight_of[i] = seen[i] > 0.0 ? std::pow(seen[i], -power) : 0.0;
                }

                std::size_t length = categories.of.size();
                if (section.has("length"))
                {
                    const std::string where = Config::member_of(context, "length");
                    SA_TRY_ASSIGN(const Config::Value& stated, section.at("length", where));
                    SA_TRY_ASSIGN(const std::int64_t wanted, Config::read_whole(stated, where));
                    SA_FAIL_IF(wanted < 1, StatusCode::InvalidDescription, "{} must be at least 1",
                               where);
                    length = static_cast<std::size_t>(wanted);
                }

                SA_TRY_ASSIGN(const std::vector<double> weights,
                              Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
                {
                    return weigh(categories, weight_of);
                }));
                return as_sampler(WeightedSampler::make(weights, length, seed));
            }

            [[nodiscard]] Result<std::unique_ptr<IndexSampler>> make_repeat_factor(
                const Config::Value& section, std::string_view context,
                const SampleCategories& categories, std::uint64_t seed) noexcept
            {
                double threshold = 0.001;
                if (section.has("threshold"))
                {
                    const std::string where = Config::member_of(context, "threshold");
                    SA_TRY_ASSIGN(const Config::Value& stated, section.at("threshold", where));
                    SA_TRY_ASSIGN(threshold, Config::read_real(stated, where));
                }
                SA_FAIL_IF(!(threshold > 0.0), StatusCode::InvalidDescription,
                           "{}: a threshold of {} is not positive", context, threshold);
                SA_TRY_ASSIGN(const std::vector<double> seen,
                              count_categories(categories, context));

                double total = 0.0;
                SA_TRY_ASSIGN(const std::vector<double> factors,
                              Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
                {
                    const auto images = static_cast<double>(categories.of.size());
                    std::vector<double> factor_of(seen.size(), 1.0);
                    for (std::size_t i = 0; i < seen.size(); ++i)
                    {
                        if (seen[i] > 0.0)
                            factor_of[i] = std::max(1.0, std::sqrt(threshold * images / seen[i]));
                    }
                    std::vector<double> factors = weigh(categories, factor_of);
                    for (const double factor : factors)
                        total += factor;
                    return factors;
                }));

                return as_sampler(WeightedSampler::make(
                    factors, static_cast<std::size_t>(std::ceil(total)), seed));
            }

            [[nodiscard]] Result<std::unique_ptr<IndexSampler>> make_repeated(
                const Config::Value& section, std::string_view context,
                const SampleCategories& categories, std::uint64_t seed) noexcept
            {
                std::int64_t copies = 3;
                if (section.has("copies"))
                {
                    const std::string where = Config::member_of(context, "copies");
                    SA_TRY_ASSIGN(const Config::Value& stated, section.at("copies", where));
                    SA_TRY_ASSIGN(copies, Config::read_whole(stated, where));
                }
                SA_FAIL_IF(copies < 1 || copies > 64, StatusCode::InvalidDescription,
                           "{}: {} copies are outside [1, 64]", context, copies);

                SA_TRY_ASSIGN(std::unique_ptr<RepeatedSampler> sampler,
                              RepeatedSampler::make(categories.of.size(),
                                                    static_cast<std::uint32_t>(copies), seed));
                return std::unique_ptr<IndexSampler>(std::move(sampler));
            }

            /** @brief Holds one sampler type. */
            struct SamplerType
            {
                std::string_view type;
                Result<std::unique_ptr<IndexSampler>> (*make)(const Config::Value& section,
                                                              std::string_view context,
                                                              const SampleCategories& categories,
                                                              std::uint64_t seed) noexcept;
                Config::KeySpan keys;
            };

            constexpr std::string_view K_WEIGHTED_KEYS[] = {"type", "power", "class_weights",
                                                            "length"};
            constexpr std::string_view K_FACTOR_KEYS[] = {"type", "threshold"};
            constexpr std::string_view K_REPEATED_KEYS[] = {"type", "copies"};
        } // namespace

        Result<std::unique_ptr<IndexSampler>> make_sampler(const Config::Value& section,
                                                           std::string_view context,
                                                           const SampleCategories& categories,
                                                           std::uint64_t seed) noexcept
        {
            static const SamplerType K_TYPES[] = {
                {"weighted", &make_weighted, {K_WEIGHTED_KEYS, std::size(K_WEIGHTED_KEYS)}},
                {"repeat_factor", &make_repeat_factor, {K_FACTOR_KEYS, std::size(K_FACTOR_KEYS)}},
                {"repeated", &make_repeated, {K_REPEATED_KEYS, std::size(K_REPEATED_KEYS)}},
            };

            const Config::SectionReader reader(section, context);
            SA_TRY(reader.check_object());
            SA_TRY_ASSIGN(const Config::Value* const stated, reader.find("type"));
            SA_TRY_ASSIGN(const std::string* const type,
                          Config::read_string(*stated, reader.member("type")));

            for (const SamplerType& row : K_TYPES)
            {
                if (row.type != *type)
                    continue;

                SA_TRY(reader.check_keys(row.keys));
                return row.make(section, context, categories, seed);
            }

            SA_FAIL_IF(true, StatusCode::InvalidDescription,
                       "{} is '{}'; a sampler is weighted, repeat_factor or repeated",
                       reader.member("type"), *type);
            return std::unique_ptr<IndexSampler>();
        }
    } // namespace Data
} // namespace SushiAI
