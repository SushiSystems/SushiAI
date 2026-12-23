/**************************************************************************/
/* adapter_registry.hpp                                                   */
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
 * @file adapter_registry.hpp
 * @brief Declares the adapter types a training file can name.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/adapter_options.hpp>
#include <SushiAI/nn/weight_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Builds one adapter from checked numbers. */
        using AdapterFactory = std::unique_ptr<WeightAdapter> (*)(const AdapterOptions& options);

        /** @brief One adapter type: the name a file states and its factory. */
        struct AdapterEntry
        {
            std::string_view type;           /**< @brief The name a training file states. */
            AdapterFactory make = nullptr;   /**< @brief Builds the adapter. */
        };

        /**
         * @brief Returns the entry of @p type.
         * @return InvalidDescription naming @p type and every type the build has.
         */
        [[nodiscard]] Result<AdapterEntry> find_adapter(std::string_view type) noexcept;

    } // namespace NN
} // namespace SushiAI
