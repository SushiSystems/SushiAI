/**************************************************************************/
/* node_attributes.cpp                                                    */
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
 * @file node_attributes.cpp
 * @brief Implements the status-returning readers a node factory reads a model-file row with.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/node_attributes.hpp>

#include <cstddef>
#include <string>
#include <SushiAI/config/section_reader.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Names the rank of a per-sample [H, W, C] feature map. */
                constexpr int32_t K_FEATURE_MAP_RANK = 3;

                /** @brief Holds the row reference that means the row before. */
                constexpr int64_t K_PREVIOUS_ROW = -1;

                /** @brief Names the key of the object form of a row reference. */
                constexpr std::string_view K_ROW_NODE_KEY = "node";

                /** @brief Lists every key the object form of a row reference accepts. */
                constexpr std::string_view K_ROW_KEYS[] = {K_ROW_NODE_KEY};

            } // namespace

            std::string list_names(KeySpan names)
            {
                std::string listed;
                for (std::size_t index = 0; index < names.size(); ++index)
                {
                    if (index != 0)
                        listed.append(", ");

                    listed.append(names[index]);
                }

                return listed;
            }

            Result<Shape> read_feature_map(NN::ShapeSpan inputs, std::string_view context)
            {
                SA_FAIL_IF(inputs.size() != 1, StatusCode::InvalidDescription,
                           "{} reads one input, but it was given {}", context, inputs.size());
                SA_FAIL_IF(inputs[0].rank() != K_FEATURE_MAP_RANK, StatusCode::InvalidDescription,
                           "{} was given a per-sample input of {}, but it reads a rank-3 "
                           "[H, W, C] input",
                           context, inputs[0].to_string());

                return inputs[0];
            }

            Status reject_unknown_keys(const Config::Value& attributes, KeySpan allowed,
                                       std::string_view context)
            {
                return attributes.reject_unknown_keys(context, allowed);
            }

            Result<int64_t> read_positive_int(const Config::Value& attributes,
                                              std::string_view key, std::string_view context)
            {
                const Config::SectionReader reader(attributes, context);
                SA_TRY(reader.require(key));

                int64_t number = 0;
                SA_TRY(reader.read_positive(key, number));
                return number;
            }

            Result<int64_t> read_positive_int_or(const Config::Value& attributes,
                                                 std::string_view key, std::string_view context,
                                                 int64_t fallback)
            {
                int64_t number = fallback;
                SA_TRY(Config::SectionReader(attributes, context).read_positive(key, number));
                return number;
            }

            Result<int64_t> read_count_or(const Config::Value& attributes, std::string_view key,
                                          std::string_view context, int64_t fallback)
            {
                int64_t number = fallback;
                SA_TRY(Config::SectionReader(attributes, context).read_count(key, number));
                return number;
            }

            Result<double> read_real_or(const Config::Value& attributes, std::string_view key,
                                        std::string_view context, double fallback)
            {
                double value = fallback;
                SA_TRY(Config::SectionReader(attributes, context).read_optional(key, value));
                return value;
            }

            Result<std::string> read_name_or(const Config::Value& attributes, std::string_view key,
                                             std::string_view context, std::string_view fallback)
            {
                std::string name(fallback);
                SA_TRY(Config::SectionReader(attributes, context).read_optional(key, name));
                return name;
            }

            Result<bool> read_bool_or(const Config::Value& attributes, std::string_view key,
                                      std::string_view context, bool fallback)
            {
                bool flag = fallback;
                SA_TRY(Config::SectionReader(attributes, context).read_optional(key, flag));
                return flag;
            }

            Result<std::size_t> read_row_above(const Config::Value& attributes,
                                               std::string_view key, std::string_view context,
                                               std::size_t rows_above)
            {
                SA_TRY(Config::SectionReader(attributes, context).require(key));
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(key, context));
                const bool is_object = stated.kind() == Config::Kind::Object;
                if (is_object)
                    SA_TRY(reject_unknown_keys(stated, KeySpan(K_ROW_KEYS), context));

                SA_FAIL_IF(is_object && !stated.has(K_ROW_NODE_KEY),
                           StatusCode::InvalidDescription,
                           "{} '{}' is an object without '{}', the row it names", context, key,
                           K_ROW_NODE_KEY);

                const Config::Value* number = &stated;
                if (is_object)
                {
                    SA_TRY_ASSIGN(const Config::Value& node, stated.at(K_ROW_NODE_KEY, context));
                    number = &node;
                }

                SA_FAIL_IF(number->kind() != Config::Kind::Int, StatusCode::InvalidDescription,
                           "{} '{}' must be a row number, {} or an object carrying '{}', but "
                           "it is {}",
                           context, key, K_PREVIOUS_ROW, K_ROW_NODE_KEY,
                           Config::kind_name(number->kind()));

                const int64_t above = static_cast<int64_t>(rows_above);
                SA_TRY_ASSIGN(const int64_t named, number->as_int(key));
                const int64_t row = named == K_PREVIOUS_ROW ? above - 1 : named;
                SA_FAIL_IF(row < 0 || row >= above, StatusCode::InvalidDescription,
                           "{} '{}' names row {}, which is not above it; {} rows are above, "
                           "and {} names the one before",
                           context, key, named, above, K_PREVIOUS_ROW);

                return static_cast<std::size_t>(row);
            }

            Result<double> read_real(const Config::Value& attributes, std::string_view key,
                                     std::string_view context)
            {
                const Config::SectionReader reader(attributes, context);
                double value = 0.0;
                SA_TRY(reader.read_required(key, value));
                return value;
            }

            Result<double> read_layer_norm_epsilon(const Config::Value& attributes,
                                                   std::string_view context)
            {
                double epsilon = NN::K_LAYER_NORM_EPSILON;
                SA_TRY(Config::SectionReader(attributes, context)
                           .read_optional(K_LAYER_NORM_EPSILON_KEY, epsilon));
                SA_FAIL_IF(!(epsilon > 0.0), StatusCode::InvalidDescription,
                           "{} '{}' must be positive, but it is {}", context,
                           K_LAYER_NORM_EPSILON_KEY, epsilon);

                return epsilon;
            }

            Result<NN::NormOptions> read_norm_options(const Config::Value& attributes,
                                                      std::string_view context)
            {
                NN::NormOptions options{};
                double epsilon = options.epsilon;
                double momentum = options.momentum;
                const Config::SectionReader reader(attributes, context);
                SA_TRY(reader.read_optional(K_NORM_EPSILON_KEY, epsilon));
                SA_TRY(reader.read_optional(K_NORM_MOMENTUM_KEY, momentum));

                SA_FAIL_IF(!(epsilon > 0.0), StatusCode::InvalidDescription,
                           "{} '{}' must be positive, but it is {}", context, K_NORM_EPSILON_KEY,
                           epsilon);
                SA_FAIL_IF(!(momentum >= 0.0 && momentum <= 1.0), StatusCode::InvalidDescription,
                           "{} '{}' must be in [0, 1], but it is {}", context,
                           K_NORM_MOMENTUM_KEY, momentum);

                options.epsilon = epsilon;
                options.momentum = momentum;
                return options;
            }

        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
