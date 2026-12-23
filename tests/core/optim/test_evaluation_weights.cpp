/**************************************************************************/
/* test_evaluation_weights.cpp                                            */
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
 * @file test_evaluation_weights.cpp
 * @brief Tests with_evaluation_weights: its order, and its status when a part fails.
 * @author Mustafa Garip
 * @see tests/core/optim/test_evaluation_weights.md
 */

#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>

using namespace SushiAI;

namespace
{
    static_assert(std::is_abstract<Optim::EvaluationWeights>::value,
                  "EvaluationWeights is an interface and is never built on its own");
    static_assert(std::has_virtual_destructor<Optim::EvaluationWeights>::value,
                  "evaluation weights are destroyed through the interface");

    /** @brief Returns a failure that says @p what. */
    Status refusal(const char* what)
    {
        SA_FAIL_IF(true, StatusCode::InvalidDescription, "{}", what);
        return Status();
    }

    /** @brief Writes each call into a trace, and fails the ones it is told to. */
    class TracingWeights final : public Optim::EvaluationWeights
    {
        public:
            /** @brief Stores the trace and which calls fail. */
            TracingWeights(std::string& trace, bool fails_entry, bool fails_exit) noexcept
                : trace_(&trace), fails_entry_(fails_entry), fails_exit_(fails_exit)
            {
            }

            /** @brief Returns whether enter_evaluation() ran and leave_evaluation() did not. */
            [[nodiscard]] bool is_exchanged() const noexcept override { return exchanged_; }

            /** @brief Appends "enter;" and fails when told to. */
            [[nodiscard]] Status enter_evaluation(ExecutionBackend&) noexcept override
            {
                trace_->append("enter;");
                if (fails_entry_)
                    return refusal("entry refused");

                exchanged_ = true;
                return Status();
            }

            /** @brief Appends "leave;" and fails when told to. */
            [[nodiscard]] Status leave_evaluation(ExecutionBackend&) noexcept override
            {
                trace_->append("leave;");
                exchanged_ = false;
                return fails_exit_ ? refusal("exit refused") : Status();
            }

        private:
            /// @brief The trace the calls append to; never null.
            std::string* trace_;
            /// @brief Whether enter_evaluation() fails.
            bool fails_entry_;
            /// @brief Whether leave_evaluation() fails.
            bool fails_exit_;
            /// @brief Whether the last successful entry has not been left.
            bool exchanged_ = false;
    };

    /** @brief Provides a host backend and the trace the calls append to. */
    class Small_EvaluationWeights : public ::testing::Test
    {
        protected:
            /** @brief Returns work that appends "work;" and fails when @p fails. */
            auto tracing_work(bool fails)
            {
                return [this, fails]()
                {
                    trace.append("work;");
                    return fails ? refusal("work refused") : Status();
                };
            }

            /** @brief Holds the backend the weights are handed. */
            HostExecutionBackend backend;
            /** @brief Holds the calls in the order they ran. */
            std::string trace;
    };
} // namespace

/** @brief Tests that the work runs between the entry and the exit. */
TEST_F(Small_EvaluationWeights, TheWorkRunsBetweenTheEntryAndTheExit)
{
    TracingWeights weights(trace, false, false);

    SA_EXPECT_OK(Optim::with_evaluation_weights(&weights, backend, tracing_work(false)));

    EXPECT_EQ(trace, "enter;work;leave;");
}

/** @brief Tests that work nested inside an entry neither enters nor leaves again. */
TEST_F(Small_EvaluationWeights, NestedWorkEntersOnce)
{
    TracingWeights weights(trace, false, false);

    SA_EXPECT_OK(Optim::with_evaluation_weights(&weights, backend, [&]() -> Status
    {
        return Optim::with_evaluation_weights(&weights, backend, tracing_work(false));
    }));

    EXPECT_EQ(trace, "enter;work;leave;");
}

/** @brief Tests that no weights run the work alone. */
TEST_F(Small_EvaluationWeights, NoWeightsRunTheWorkAlone)
{
    SA_EXPECT_OK(Optim::with_evaluation_weights(nullptr, backend, tracing_work(false)));

    EXPECT_EQ(trace, "work;");
}

/** @brief Tests that a failed entry runs neither the work nor the exit. */
TEST_F(Small_EvaluationWeights, AFailedEntryRunsNeitherTheWorkNorTheExit)
{
    TracingWeights weights(trace, true, false);

    SA_EXPECT_FAILURE(Optim::with_evaluation_weights(&weights, backend, tracing_work(false)),
                      StatusCode::InvalidDescription, "entry refused");
    EXPECT_EQ(trace, "enter;");
}

/** @brief Tests that failed work still leaves the evaluation and returns its own failure. */
TEST_F(Small_EvaluationWeights, FailedWorkStillLeavesAndReturnsItsOwnFailure)
{
    TracingWeights weights(trace, false, true);

    SA_EXPECT_FAILURE(Optim::with_evaluation_weights(&weights, backend, tracing_work(true)),
                      StatusCode::InvalidDescription, "work refused");
    EXPECT_EQ(trace, "enter;work;leave;");
}

/** @brief Tests that a failed exit behind successful work is what the call returns. */
TEST_F(Small_EvaluationWeights, AFailedExitBehindSuccessfulWorkIsReturned)
{
    TracingWeights weights(trace, false, true);

    SA_EXPECT_FAILURE(Optim::with_evaluation_weights(&weights, backend, tracing_work(false)),
                      StatusCode::InvalidDescription, "exit refused");
}
