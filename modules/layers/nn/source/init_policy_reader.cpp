/**************************************************************************/
/* init_policy_reader.cpp                                                 */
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
 * @file init_policy_reader.cpp
 * @brief Implements the reader of the initialisation section of a training file.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/init_policy_reader.hpp>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            constexpr std::string_view K_FAMILY_KEY = "family";
            constexpr std::string_view K_NONLINEARITY_KEY = "nonlinearity";
            constexpr std::string_view K_SLOPE_KEY = "negative_slope";
            constexpr std::string_view K_UNIFORM_KEY = "uniform";
            constexpr std::string_view K_ZERO_FINAL_KEY = "zero_final_layer";
            constexpr std::string_view K_DEVIATION_KEY = "deviation";
            constexpr std::string_view K_DEPTH_KEY = "residual_depth";
            constexpr std::string_view K_ZERO_NORM_KEY = "zero_residual_norm";
            constexpr std::string_view K_HEAD_PRIOR_KEY = "head_prior_probability";

            /** @brief Lists the keys the section may carry. */
            constexpr std::string_view K_KEYS[] = {
                K_FAMILY_KEY,    K_NONLINEARITY_KEY, K_SLOPE_KEY,
                K_UNIFORM_KEY,   K_ZERO_FINAL_KEY,   K_DEVIATION_KEY,
                K_DEPTH_KEY,     K_ZERO_NORM_KEY,    K_HEAD_PRIOR_KEY,
            };

            /** @brief Names one variance rule a file may state. */
            struct NamedFamily
            {
                std::string_view name;
                InitFamily family;
            };

            constexpr NamedFamily K_FAMILIES[] = {
                {"kaiming", InitFamily::Kaiming},
                {"xavier", InitFamily::Xavier},
                {"truncated_normal", InitFamily::TruncatedNormal},
                {"orthogonal", InitFamily::Orthogonal},
            };

            /** @brief Names one activation a file may state. */
            struct NamedNonlinearity
            {
                std::string_view name;
                Nonlinearity nonlinearity;
            };

            constexpr NamedNonlinearity K_NONLINEARITIES[] = {
                {"linear", Nonlinearity::Linear},
                {"tanh", Nonlinearity::Tanh},
                {"relu", Nonlinearity::ReLU},
                {"leaky_relu", Nonlinearity::LeakyReLU},
                {"sigmoid", Nonlinearity::Sigmoid},
            };

            /** @brief Returns the row of @p rows that the string member @p key names. */
            template<typename Row, std::size_t N>
            [[nodiscard]] Result<const Row*> read_name(const Config::SectionReader& reader,
                                                       std::string_view key, const Row (&rows)[N])
            {
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(const std::string* const name,
                              Config::read_string(*member, reader.member(key)));
                const Row* found = nullptr;
                std::string known;
                for (const Row& row : rows)
                {
                    if (row.name == *name)
                        found = &row;
                    known += (known.empty() ? "'" : ", '") + std::string(row.name) + "'";
                }

                SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                           "{} is '{}'; it is one of {}", reader.member(key), *name, known);
                return found;
            }

            /** @brief Reads the members of @p section; an allocation throw escapes. */
            [[nodiscard]] Result<InitPolicy> read_members(const Config::Value& section,
                                                          std::string_view context)
            {
                const Config::SectionReader reader(section, context);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_KEYS, std::size(K_KEYS))));

                InitPolicy policy;
                if (reader.has(K_FAMILY_KEY))
                {
                    SA_TRY_ASSIGN(const NamedFamily* const row,
                                  read_name(reader, K_FAMILY_KEY, K_FAMILIES));
                    policy.family = row->family;
                }
                if (reader.has(K_NONLINEARITY_KEY))
                {
                    SA_TRY_ASSIGN(const NamedNonlinearity* const row,
                                  read_name(reader, K_NONLINEARITY_KEY, K_NONLINEARITIES));
                    policy.nonlinearity = row->nonlinearity;
                }

                SA_TRY(reader.read_optional(K_SLOPE_KEY, policy.negative_slope));
                SA_TRY(reader.read_optional(K_UNIFORM_KEY, policy.uniform));
                SA_TRY(reader.read_optional(K_ZERO_FINAL_KEY, policy.zero_final_layer));
                SA_TRY(reader.read_optional(K_ZERO_NORM_KEY, policy.zero_residual_norm));
                SA_TRY(reader.read_optional(K_DEVIATION_KEY, policy.deviation));
                SA_TRY(reader.read_optional(K_HEAD_PRIOR_KEY, policy.head_prior_probability));
                if (reader.has(K_DEPTH_KEY))
                {
                    SA_TRY_ASSIGN(const Config::Value* const depth, reader.find(K_DEPTH_KEY));
                    SA_TRY_ASSIGN(policy.residual_depth,
                                  Config::read_whole(*depth, reader.member(K_DEPTH_KEY)));
                }

                SA_FAIL_IF(policy.uniform && policy.family != InitFamily::Kaiming
                               && policy.family != InitFamily::Xavier,
                           StatusCode::InvalidDescription,
                           "{} is true, but only 'kaiming' and 'xavier' draw uniformly",
                           reader.member(K_UNIFORM_KEY));
                SA_FAIL_IF(reader.has(K_DEVIATION_KEY)
                               && policy.family != InitFamily::TruncatedNormal,
                           StatusCode::InvalidDescription,
                           "{} is read only by the 'truncated_normal' family",
                           reader.member(K_DEVIATION_KEY));
                SA_FAIL_IF(!(policy.deviation > 0.0), StatusCode::InvalidDescription,
                           "{} must be positive", reader.member(K_DEVIATION_KEY));
                SA_FAIL_IF(policy.residual_depth < 0, StatusCode::InvalidDescription,
                           "{} must not be negative", reader.member(K_DEPTH_KEY));
                if (reader.has(K_HEAD_PRIOR_KEY))
                {
                    SA_TRY_ASSIGN(const double bias,
                                  prior_probability_bias(policy.head_prior_probability));
                    static_cast<void>(bias);
                }

                return policy;
            }
        } // namespace

        Result<InitPolicy> read_init_policy(const Config::Value& section,
                                            std::string_view context) noexcept
        {
            if (section.is_null())
                return InitPolicy{};

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&section, context]()
            {
                return read_members(section, context);
            });
        }

    } // namespace NN
} // namespace SushiAI
