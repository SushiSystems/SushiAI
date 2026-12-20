/**************************************************************************/
/* parameter_slot.hpp                                                     */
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
 * @file parameter_slot.hpp
 * @brief Declares ParameterSlot, one parameter and its gradient, and the check of a slot list.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @struct ParameterSlot
         * @brief One parameter and its gradient, as the optimizer sees them.
         *
         * Tensors by value: a @c SushiBLAS::Tensor is a handle that shares its
         * Storage, so a copy costs a reference-count bump and removes any
         * dependence on where the pool keeps its map entries.
         */
        struct ParameterSlot
        {
            /** @brief The parameter's dotted name, e.g. "0.weight". */
            std::string name;

            /** @brief The parameter itself; updated in place. */
            SushiBLAS::Tensor parameter;

            /** @brief Its gradient, rewritten by every step. */
            SushiBLAS::Tensor gradient;

            /** @brief Whether weight decay applies; an optimizer's decay_all overrides false. */
            bool decays = true;

            /** @brief Names the ParameterGroup of the optimizer that scales this slot's update. */
            std::uint32_t group_id = 0;

            /** @brief The parameter's shape in its layer; empty when the binder states none. */
            Shape original_shape{};

            /** @brief The axis of the layer shape that counts the output units. */
            std::int32_t unit_axis = 0;
        };

        /**
         * @brief Checks that each slot's parameter and gradient agree and hold a real float.
         * @param slots The slots to check, in the order they will be updated.
         * @return Success, or an InvalidDescription status naming the first failing slot.
         */
        [[nodiscard]] Status validate_slots(SushiRuntime::span<const ParameterSlot> slots) noexcept;
    } // namespace Optim
} // namespace SushiAI
