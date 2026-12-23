/**************************************************************************/
/* carried_run_state.hpp                                                  */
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
 * @file carried_run_state.hpp
 * @brief Declares CarriedRunState, which moves a run's state into a rebuilt step by name.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class CarriedRunState
         * @brief Holds a host copy of a model state and of what its keepers keep, by name.
         *
         * A step rebuilt over another set of trainable parameters takes the values the two
         * runs share; a tensor only the new run keeps stays as it was allocated.
         */
        class CarriedRunState final
        {
            public:
                /**
                 * @brief Copies every state entry and every keeper's tensor and scalar.
                 * @pre The tasks that wrote @p state and @p keepers have run.
                 * @return The copy, or the failure of a read or of an allocation.
                 */
                [[nodiscard]] static Result<CarriedRunState> take(
                    NN::ModelState& state,
                    SushiRuntime::span<Optim::RunStateKeeper* const> keepers) noexcept;

                /**
                 * @brief Writes the copy into @p state and @p keepers, matching by name.
                 * @return InvalidDescription when an entry of @p state has no copy,
                 *         Incompatible when a named tensor differs in shape or dtype, or the
                 *         failure of a write.
                 */
                [[nodiscard]] Status restore(
                    NN::ModelState& state,
                    SushiRuntime::span<Optim::RunStateKeeper* const> keepers) const noexcept;

            private:
                /** @brief Holds one tensor's elements on the host. */
                struct Held
                {
                    std::string name;             /**< Its state or keeper name. */
                    DType dtype = DType::Float32; /**< Its element type. */
                    std::int64_t elements = 0;    /**< How many elements it holds. */
                    std::vector<std::byte> bytes; /**< The elements in storage order. */
                };

                /** @brief Starts empty; only take() builds one. */
                CarriedRunState() = default;

                std::vector<Held> model_;                 /**< The state entries. */
                std::vector<Held> kept_;                  /**< Every keeper's tensors. */
                std::vector<Optim::StateScalar> scalars_; /**< Every keeper's scalars. */
        };

    } // namespace Train
} // namespace SushiAI
