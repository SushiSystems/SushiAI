/**************************************************************************/
/* test_update_gate.cpp                                                   */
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
 * @file test_update_gate.cpp
 * @brief Tests the shape of the UpdateGate interface and that a LossScaler is one.
 * @author Mustafa Garip
 * @see tests/core/optim/test_update_gate.md
 */

#include <type_traits>

#include <gtest/gtest.h>

#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/update_gate.hpp>

using namespace SushiAI;

namespace
{
    static_assert(std::is_abstract<Optim::UpdateGate>::value,
                  "an UpdateGate is an interface and is never built on its own");
    static_assert(std::has_virtual_destructor<Optim::UpdateGate>::value,
                  "a gate is destroyed through the interface");
    static_assert(std::is_base_of<Optim::UpdateGate, Optim::LossScaler>::value,
                  "a loss scaler gates the update of the step it screens");
    static_assert(std::is_final<Optim::LossScaler>::value,
                  "a loss scaler is the last type of its line");

    /** @brief Reports a skipped step when told to, over a tensor it does not fill. */
    class StubGate final : public Optim::UpdateGate
    {
        public:
            /** @brief Stores what last_step_skipped() returns. */
            explicit StubGate(bool skipped) noexcept : skipped_(skipped)
            {
            }

            /** @brief Returns the tensor the stub holds. */
            [[nodiscard]] const SushiBLAS::Tensor& overflow() const noexcept override
            {
                return count_;
            }

            /** @brief Returns what the stub was built with. */
            [[nodiscard]] bool last_step_skipped() const noexcept override
            {
                return skipped_;
            }

        private:
            /// @brief The count a task would read; left empty.
            SushiBLAS::Tensor count_;
            /// @brief What last_step_skipped() returns.
            bool skipped_;
    };
} // namespace

/** @brief Tests that a gate read through the interface answers as its type does. */
TEST(Small_UpdateGate, AGateReadThroughTheInterfaceAnswersAsItsType)
{
    const StubGate skipping(true);
    const StubGate passing(false);
    const Optim::UpdateGate& first = skipping;
    const Optim::UpdateGate& second = passing;

    EXPECT_TRUE(first.last_step_skipped());
    EXPECT_FALSE(second.last_step_skipped());
}
