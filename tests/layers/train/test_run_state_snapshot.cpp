/**************************************************************************/
/* test_run_state_snapshot.cpp                                            */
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
 * @file test_run_state_snapshot.cpp
 * @brief Tests RunStateSnapshot: what it keeps of a run state keeper and what it gives back.
 * @author Mustafa Garip
 * @see tests/layers/train/test_run_state_snapshot.md
 */

#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/run_state_snapshot.hpp>

#include "sweep_fakes.hpp"

using namespace SushiAI;
using Train::RunStateSnapshot;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the gradient of the first step. */
    const std::vector<double> K_FIRST_GRADIENT = {1.0, -1.0};

    /** @brief Holds the gradient of every later step. */
    const std::vector<double> K_LATER_GRADIENT = {0.5, 0.25};

    /** @brief Refuses to list its state. */
    class UnlistedKeeper final : public Optim::RunStateKeeper
    {
        public:
            /** @brief Fails with OutOfMemory. */
            [[nodiscard]] Status append_run_state(Optim::RunState&) noexcept override
            {
                SA_FAIL_IF(true, StatusCode::OutOfMemory, "the listing of the fake cannot grow");
                return Status();
            }

            /** @brief Accepts any scalars. */
            [[nodiscard]] Status restore_run_scalars(
                SushiRuntime::span<const Optim::StateScalar>) noexcept override
            {
                return Status();
            }
    };

    /** @brief Provides an SGD with a momentum of one half over one slot of two ones. */
    class Small_RunStateSnapshot : public ::testing::Test
    {
        protected:
            /** @brief Builds the slot and the optimizer at a rate of a quarter. */
            void SetUp() override
            {
                slot = SweepTest::make_pair_slot(backend);
                Optim::SGDOptions options;
                options.learning_rate = 0.25;
                options.momentum = 0.5;
                SA_ASSERT_OK_AND_ASSIGN(
                    optimizer,
                    Optim::SGD::make(backend, std::vector<Optim::ParameterSlot>{slot}, options));
            }

            /** @brief Writes @p gradient to the slot and steps the optimizer. */
            void step(const std::vector<double>& gradient)
            {
                SushiBLAS::Tensor target = slot.gradient;
                SaTest::write_tensor(target, gradient);
                SA_EXPECT_OK(optimizer->step());
            }

            /** @brief Returns the values of the first state tensor of the optimizer. */
            std::vector<double> momentum()
            {
                const Optim::RunState state = SaTest::require_value(optimizer->run_state());
                return state.tensors.empty() ? std::vector<double>()
                                             : SaTest::read_tensor(state.tensors[0].tensor);
            }

            HostExecutionBackend backend;          /**< The host adapter of the case. */
            Optim::ParameterSlot slot;             /**< The slot "weight". */
            std::unique_ptr<Optim::SGD> optimizer; /**< The optimizer over it. */
    };
} // namespace

/** @brief Tests that a restore gives an optimizer back its momentum and its step count. */
TEST_F(Small_RunStateSnapshot, ARestoreGivesAnOptimizerBackItsMomentumAndItsStepCount)
{
    step(K_FIRST_GRADIENT);
    SA_ASSERT_OK_AND_ASSIGN(const RunStateSnapshot snapshot, RunStateSnapshot::take(*optimizer));
    step(K_LATER_GRADIENT);

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(momentum(), (std::vector<double>{1.0, -1.0}));
    EXPECT_EQ(optimizer->step_count(), 1u);
}

/** @brief Tests that the step behind a restore runs from the state the snapshot held. */
TEST_F(Small_RunStateSnapshot, TheStepBehindARestoreRunsFromTheStateKept)
{
    step(K_FIRST_GRADIENT);
    SA_ASSERT_OK_AND_ASSIGN(const RunStateSnapshot snapshot, RunStateSnapshot::take(*optimizer));
    step(K_LATER_GRADIENT);
    SA_EXPECT_OK(snapshot.restore());

    step(K_LATER_GRADIENT);

    EXPECT_EQ(momentum(), (std::vector<double>{1.0, -0.25}));
    EXPECT_EQ(SaTest::read_tensor(slot.parameter), (std::vector<double>{0.25, 1.375}));
    EXPECT_EQ(optimizer->step_count(), 2u);
}

/** @brief Tests that a restore leaves the parameter, which is no run state, as it is. */
TEST_F(Small_RunStateSnapshot, ARestoreLeavesTheParameterAsItIs)
{
    step(K_FIRST_GRADIENT);
    SA_ASSERT_OK_AND_ASSIGN(const RunStateSnapshot snapshot, RunStateSnapshot::take(*optimizer));
    step(K_LATER_GRADIENT);

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(SaTest::read_tensor(slot.parameter), (std::vector<double>{0.5, 1.3125}));
}

/** @brief Tests that the scalars a keeper listed are the ones it is handed back. */
TEST(Small_RunStateSnapshotKeeper, AKeeperIsHandedBackTheScalarsItListed)
{
    SweepTest::ScalarKeeper keeper;
    keeper.count = 7;
    keeper.level = 0.375;
    SA_ASSERT_OK_AND_ASSIGN(const RunStateSnapshot snapshot, RunStateSnapshot::take(keeper));
    keeper.count = 99;
    keeper.level = -4.0;

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(keeper.count, 7u);
    EXPECT_EQ(keeper.level, 0.375);
}

/** @brief Tests that a keeper that cannot list its state fails the snapshot with its failure. */
TEST(Small_RunStateSnapshotKeeper, AKeeperThatCannotListItsStateFailsTheSnapshot)
{
    UnlistedKeeper keeper;

    SA_EXPECT_FAILURE(RunStateSnapshot::take(keeper), StatusCode::OutOfMemory,
                      "the listing of the fake cannot grow");
}
