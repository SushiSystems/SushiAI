/**************************************************************************/
/* adapter_slot.cpp                                                       */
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
 * @file adapter_slot.cpp
 * @brief Implements the adapter slot a layer holds.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/adapter_slot.hpp>

#include <string>
#include <utility>

namespace SushiAI
{
    namespace NN
    {
        AdapterSlot::AdapterSlot(const AdapterSlot& other) noexcept
            : adapter_(other.adapter_ ? other.adapter_->clone() : nullptr)
        {

        }

        AdapterSlot& AdapterSlot::operator=(const AdapterSlot& other) noexcept
        {
            if (this != &other)
                adapter_ = other.adapter_ ? other.adapter_->clone() : nullptr;

            return *this;
        }

        void AdapterSlot::attach(std::unique_ptr<WeightAdapter> adapter) noexcept
        {
            adapter_ = std::move(adapter);
        }

        bool AdapterSlot::attached() const noexcept
        {
            return adapter_ != nullptr;
        }

        const WeightAdapter* AdapterSlot::adapter() const noexcept
        {
            return adapter_.get();
        }

        Result<Graph::ValueID> AdapterSlot::apply(const Trace& trace,
                                                  const AdaptedLayer& layer) noexcept
        {
            return adapter_->apply(trace, layer);
        }

        bool AdapterSlot::replaces_output() const noexcept
        {
            return adapter_ != nullptr && adapter_->replaces_output();
        }

        void AdapterSlot::walk_state(std::string_view prefix,
                                     const StateVisitor& visitor) noexcept
        {
            visitor.adapter_slot(std::string(prefix), *this);
            if (adapter_ != nullptr)
                adapter_->walk_state(prefix, visitor);
        }

    } // namespace NN
} // namespace SushiAI
