/**************************************************************************/
/* test_run_state_keeper.cpp                                              */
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
 * @file test_run_state_keeper.cpp
 * @brief Tests the shape of the RunStateKeeper interface.
 * @author Mustafa Garip
 * @see tests/core/optim/test_run_state_keeper.md
 */

#include <memory>
#include <type_traits>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>

using namespace SushiAI;

namespace
{
    static_assert(std::is_abstract<Optim::RunStateKeeper>::value,
                  "a RunStateKeeper is an interface and is never built on its own");
    static_assert(std::has_virtual_destructor<Optim::RunStateKeeper>::value,
                  "a keeper is destroyed through the interface");

    /** @brief Keeps nothing, and tells @c destroyed when it is destroyed. */
    class TellingKeeper final : public Optim::RunStateKeeper
    {
        public:
            /** @brief Stores the flag the destructor sets. */
            explicit TellingKeeper(bool& destroyed) noexcept : destroyed_(&destroyed)
            {
            }

            /** @brief Sets the flag. */
            ~TellingKeeper() override
            {
                *destroyed_ = true;
            }

            /** @brief Appends nothing. */
            [[nodiscard]] Status append_run_state(Optim::RunState&) noexcept override
            {
                return Status();
            }

            /** @brief Takes nothing. */
            [[nodiscard]] Status restore_run_scalars(
                SushiRuntime::span<const Optim::StateScalar>) noexcept override
            {
                return Status();
            }

        private:
            /// @brief The flag the destructor sets; never null.
            bool* destroyed_;
    };
} // namespace

/** @brief Tests that a keeper destroyed through the interface runs its own destructor. */
TEST(Small_RunStateKeeper, AKeeperDestroyedThroughTheInterfaceRunsItsDestructor)
{
    bool destroyed = false;
    std::unique_ptr<Optim::RunStateKeeper> keeper = std::make_unique<TellingKeeper>(destroyed);

    keeper.reset();

    EXPECT_TRUE(destroyed);
}
