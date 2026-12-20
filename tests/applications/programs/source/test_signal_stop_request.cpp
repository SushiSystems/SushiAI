/**************************************************************************/
/* test_signal_stop_request.cpp                                           */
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
 * @file test_signal_stop_request.cpp
 * @brief Tests SignalStopRequest: the signals it holds and the request it reports.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_signal_stop_request.md
 */

#include <csignal>
#include <memory>

#include <gtest/gtest.h>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

#include "signal_stop_request.hpp"

using namespace SushiAI;

namespace
{
    /** @brief Counts the termination signals the handler of the fixture received. */
    volatile std::sig_atomic_t outer_signals = 0;

    /** @brief Notes one termination signal for the fixture. */
    extern "C" void note_outer_signal(int)
    {
        outer_signals = outer_signals + 1;
    }

    /**
     * @brief Installs a counting handler for SIGTERM around each case, so a signal a case
     *        raises behind a request ends no process, and puts the old handler back.
     */
    class Small_SignalStopRequest : public ::testing::Test
    {
        protected:
            /** @brief Clears the count and takes SIGTERM for the fixture. */
            void SetUp() override
            {
                outer_signals = 0;
                previous_ = std::signal(SIGTERM, &note_outer_signal);
            }

            /** @brief Gives SIGTERM back the handler it had before the case. */
            void TearDown() override
            {
                std::signal(SIGTERM, previous_);
            }

        private:
            /** @brief Holds the handler SIGTERM had before the case. */
            void (*previous_)(int) = SIG_DFL;
    };
} // namespace

/** @brief Tests that a request that received no signal is not requested. */
TEST_F(Small_SignalStopRequest, ARequestWithoutASignalIsNotRequested)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::SignalStopRequest> request,
                            Apps::SignalStopRequest::make());

    EXPECT_FALSE(request->is_requested());
}

/** @brief Tests that a termination signal makes the request requested. */
TEST_F(Small_SignalStopRequest, ATerminationSignalIsARequest)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::SignalStopRequest> request,
                            Apps::SignalStopRequest::make());

    std::raise(SIGTERM);
    const int outer = outer_signals;

    EXPECT_TRUE(request->is_requested());
    EXPECT_EQ(outer, 0);
}

/** @brief Tests that a second request is refused while the first holds the signals. */
TEST_F(Small_SignalStopRequest, ASecondRequestIsRefusedWhileTheFirstLives)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::SignalStopRequest> request,
                            Apps::SignalStopRequest::make());

    SA_EXPECT_FAILURE(Apps::SignalStopRequest::make(), StatusCode::Busy, "another run");
}

/** @brief Tests that a request made behind a destroyed one starts without a request. */
TEST_F(Small_SignalStopRequest, ARequestMadeBehindADestroyedOneStartsClear)
{
    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Apps::SignalStopRequest> first,
                            Apps::SignalStopRequest::make());
    std::raise(SIGTERM);
    const bool was_requested = first->is_requested();
    first.reset();

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::SignalStopRequest> second,
                            Apps::SignalStopRequest::make());

    EXPECT_TRUE(was_requested);
    EXPECT_FALSE(second->is_requested());
}

/** @brief Tests that a destroyed request gives the signal back the handler it had. */
TEST_F(Small_SignalStopRequest, ADestroyedRequestGivesTheHandlerBack)
{
    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Apps::SignalStopRequest> request,
                            Apps::SignalStopRequest::make());
    request.reset();

    std::raise(SIGTERM);
    const int outer = outer_signals;

    EXPECT_EQ(outer, 1);
}
