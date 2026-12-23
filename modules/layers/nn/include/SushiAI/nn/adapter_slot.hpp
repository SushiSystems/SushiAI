/**************************************************************************/
/* adapter_slot.hpp                                                       */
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
 * @file adapter_slot.hpp
 * @brief Declares the place a layer holds its attached weight adapter.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/weight_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        /** @brief Holds at most one weight adapter; a copy clones it. */
        class AdapterSlot final
        {
            public:
                AdapterSlot() noexcept = default;

                /** @brief Clones the adapter of @p other. */
                AdapterSlot(const AdapterSlot& other) noexcept;

                /** @brief Replaces the adapter by a clone of the one of @p other. */
                AdapterSlot& operator=(const AdapterSlot& other) noexcept;

                AdapterSlot(AdapterSlot&& other) noexcept = default;

                AdapterSlot& operator=(AdapterSlot&& other) noexcept = default;

                ~AdapterSlot() = default;

                /** @brief Takes @p adapter in place of any held one. */
                void attach(std::unique_ptr<WeightAdapter> adapter) noexcept;

                /** @brief Reports whether an adapter is held. */
                [[nodiscard]] bool attached() const noexcept;

                /** @brief Returns the held adapter, or null. */
                [[nodiscard]] const WeightAdapter* adapter() const noexcept;

                /**
                 * @brief Applies the held adapter to @p layer.
                 * @pre attached().
                 */
                [[nodiscard]] Result<Graph::ValueID> apply(const Trace& trace,
                                                           const AdaptedLayer& layer) noexcept;

                /** @brief Reports whether the held adapter computes the layer's result itself. */
                [[nodiscard]] bool replaces_output() const noexcept;

                /** @brief Offers the slot to @p visitor, then walks the held adapter. */
                void walk_state(std::string_view prefix, const StateVisitor& visitor) noexcept;

            private:
                std::unique_ptr<WeightAdapter> adapter_;
        };

    } // namespace NN
} // namespace SushiAI
