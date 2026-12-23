/**************************************************************************/
/* test_validation_pass.cpp                                               */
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
 * @file test_validation_pass.cpp
 * @brief Tests ValidationPass: when it is due, its evaluation weights and the data it refuses.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_validation_pass.md
 */

#include <memory>

#include <gtest/gtest.h>

#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>

#include "validated_tiny_run.hpp"
#include "validation_pass.hpp"

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief Counts the entries and the exits of an evaluation and changes no weight. */
    class CountingWeights final : public Optim::EvaluationWeights
    {
        public:
            /** @brief Returns whether an entry has not been left. */
            bool is_exchanged() const noexcept override { return entered > left; }

            /** @brief Counts one entry. */
            Status enter_evaluation(ExecutionBackend&) noexcept override
            {
                ++entered;
                return Status();
            }

            /** @brief Counts one exit. */
            Status leave_evaluation(ExecutionBackend&) noexcept override
            {
                ++left;
                return Status();
            }

            int entered = 0; /**< The entries so far. */
            int left = 0;    /**< The exits so far. */
    };

    /** @brief Names the cases of the pass every form shares. */
    class Medium_ValidationPass : public TinyRun::ValidatedTinyRunTest
    {

    };
} // namespace

/** @brief Tests that a pass is due at each multiple of its interval and at no other epoch. */
TEST_F(Medium_ValidationPass, APassIsDueAtEachMultipleOfItsInterval)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<TinyRun::ValidatedTinyRun> made,
                            prepare_tiny(8, 2));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));

    EXPECT_FALSE(pass->is_due(1));
    EXPECT_TRUE(pass->is_due(2));
    EXPECT_FALSE(pass->is_due(3));
    EXPECT_TRUE(pass->is_due(4));
}

/** @brief Tests that a pass given evaluation weights enters them once and leaves them once. */
TEST_F(Medium_ValidationPass, APassEntersAndLeavesTheWeightsItIsGiven)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<TinyRun::ValidatedTinyRun> made,
                            prepare_tiny(8, 1));
    CountingWeights weights;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass,
                            pass_of(*made, &weights));

    SA_EXPECT_OK(pass->run());

    EXPECT_EQ(weights.entered, 1);
    EXPECT_EQ(weights.left, 1);
}

/** @brief Tests that data of another batch size than the training's is refused. */
TEST_F(Medium_ValidationPass, DataOfAnotherBatchSizeIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<TinyRun::ValidatedTinyRun> made,
                            prepare_tiny(4, 1));

    SA_EXPECT_FAILURE(pass_of(*made), StatusCode::InvalidDescription, "batches of 4",
                      "batches of 8", "'batch_size'");
}
