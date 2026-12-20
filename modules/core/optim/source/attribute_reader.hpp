/**************************************************************************/
/* attribute_reader.hpp                                                   */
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
 * @file attribute_reader.hpp
 * @brief Defines how the factories of this module read the keys of a configuration object.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the key that decays every slot, whatever its role. */
        inline constexpr std::string_view K_DECAY_ALL_KEY = "decay_all";

        /** @brief Wraps a literal key list as a span, for Config::Value::reject_unknown_keys. */
        template<std::size_t N>
        [[nodiscard]] SushiRuntime::span<const std::string_view> as_span(
            const std::string_view (&keys)[N]) noexcept
        {
            return SushiRuntime::span<const std::string_view>(keys, N);
        }

        /**
         * @brief Reads the optional real @p key of @p attributes.
         * @param prefix What to call the object in a diagnostic.
         * @return The value, @p fallback for an absent key, or InvalidDescription for no number.
         */
        [[nodiscard]] inline Result<double> read_real_or(const Config::Value& attributes,
                                                         std::string_view key,
                                                         std::string_view prefix,
                                                         double fallback)
        {
            const Config::Value spelled = Config::Value::real(fallback);
            return attributes.at_or(key, spelled).as_real(Config::member_of(prefix, key));
        }

        /**
         * @brief Reads the optional boolean @p key of @p attributes.
         * @param prefix What to call the object in a diagnostic.
         * @return The value, @p fallback for an absent key, or InvalidDescription for no boolean.
         */
        [[nodiscard]] inline Result<bool> read_bool_or(const Config::Value& attributes,
                                                       std::string_view key,
                                                       std::string_view prefix, bool fallback)
        {
            const Config::Value spelled = Config::Value::boolean(fallback);
            return attributes.at_or(key, spelled).as_bool(Config::member_of(prefix, key));
        }

        /**
         * @brief Reads the real @p key that @p attributes must state.
         * @param prefix What to call the object in a diagnostic.
         * @return The value, or InvalidDescription for an absent key and for no number.
         */
        [[nodiscard]] inline Result<double> read_stated_real(const Config::Value& attributes,
                                                             std::string_view key,
                                                             std::string_view prefix)
        {
            SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(key, prefix));
            return stated.as_real(Config::member_of(prefix, key));
        }

        /** @brief Refuses a learning rate of @p prefix that is not positive. */
        [[nodiscard]] inline Status check_learning_rate(std::string_view prefix,
                                                        double learning_rate)
        {
            SA_FAIL_IF(learning_rate <= 0.0, StatusCode::InvalidDescription,
                       "{} 'learning_rate' must be positive, but it is {}", prefix,
                       learning_rate);
            return Status();
        }
    } // namespace Optim
} // namespace SushiAI
