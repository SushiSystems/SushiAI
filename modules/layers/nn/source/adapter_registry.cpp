/**************************************************************************/
/* adapter_registry.cpp                                                   */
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
 * @file adapter_registry.cpp
 * @brief Implements the table of adapter types.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/adapter_registry.hpp>

#include <string>

#include <SushiAI/nn/dora_adapter.hpp>
#include <SushiAI/nn/lora_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Builds a LoRA pair. */
            std::unique_ptr<WeightAdapter> make_lora(const AdapterOptions& options)
            {
                return std::make_unique<LoraAdapter>(options);
            }

            /** @brief Builds a LoRA pair with a magnitude per output. */
            std::unique_ptr<WeightAdapter> make_dora(const AdapterOptions& options)
            {
                return std::make_unique<DoraAdapter>(options);
            }

            /** @brief Every adapter type a training file can name. */
            constexpr AdapterEntry K_ADAPTERS[] = {{"lora", &make_lora}, {"dora", &make_dora}};
        } // namespace

        Result<AdapterEntry> find_adapter(std::string_view type) noexcept
        {
            const AdapterEntry* found = nullptr;
            std::string known;
            for (const AdapterEntry& entry : K_ADAPTERS)
            {
                if (entry.type == type)
                    found = &entry;

                known += (known.empty() ? "'" : ", '") + std::string(entry.type) + "'";
            }

            SA_FAIL_IF(found == nullptr, StatusCode::InvalidDescription,
                       "no adapter type '{}'; this build has {}", type, known);
            return *found;
        }

    } // namespace NN
} // namespace SushiAI
