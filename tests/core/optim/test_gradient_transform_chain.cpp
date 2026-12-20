/**************************************************************************/
/* test_gradient_transform_chain.cpp                                      */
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
 * @file test_gradient_transform_chain.cpp
 * @brief Tests the order, the task count and the failure of a chain of gradient transforms.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiLog/text/text_format.hpp>

#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>

using namespace SushiAI;
using Optim::GradientTransformChain;

namespace
{
    /** @brief Holds what the transforms of one chain were asked, in the order they were. */
    struct Journal
    {
        std::vector<std::string> recorded; /**< @brief Holds the names record() was called on. */
        std::vector<float> scales;         /**< @brief Holds each before_replay() argument. */
    };

    /** @brief A transform that records nothing and writes each call into a journal. */
    class JournalTransform final : public Optim::GradientTransform
    {
        public:
            /** @brief Stores the name, the task count record() reports and whether it fails. */
            JournalTransform(std::string name, std::size_t tasks, bool fails,
                             Journal& journal) noexcept
                : name_(std::move(name)), tasks_(tasks), fails_(fails), journal_(&journal)
            {

            }

            /** @brief Returns the name the transform was made with. */
            [[nodiscard]] std::string_view type_name() const noexcept override { return name_; }

            /** @brief Notes the call and reports the stated count, or fails as stated. */
            [[nodiscard]] Result<std::size_t> record(SushiBLAS::TaskRecorder&) noexcept override
            {
                journal_->recorded.push_back(name_);
                SA_FAIL_IF(fails_, StatusCode::Unsupported, "the journal refuses");
                return tasks_;
            }

            /** @brief Notes the scale it was handed. */
            void before_replay(float inverse_loss_scale) noexcept override
            {
                journal_->scales.push_back(inverse_loss_scale);
            }

            /** @brief Returns null: the journal rewrites nothing. */
            [[nodiscard]] const SushiBLAS::Tensor* update_scale() const noexcept override
            {
                return nullptr;
            }

        private:
            /** @brief Holds the name type_name() returns. */
            std::string name_;

            /** @brief Holds the count record() reports. */
            std::size_t tasks_;

            /** @brief Tells record() to fail. */
            bool fails_;

            /** @brief Points at the journal of the chain. */
            Journal* journal_;
    };

    /** @brief Provides a chain, its journal and the recording of the chain. */
    class Small_GradientTransformChain : public ::testing::Test
    {
        protected:
            /** @brief Appends a journal transform of @p name to the chain. */
            Status add(std::string name, std::size_t tasks, bool fails = false)
            {
                return chain.add(std::make_unique<JournalTransform>(std::move(name), tasks,
                                                                    fails, journal));
            }

            /** @brief Records the chain on tasks of its own; returns what record() returned. */
            Result<std::size_t> record()
            {
                Result<std::size_t> outcome = std::size_t{0};
                const Status ran = SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    outcome = chain.record(recorder);
                    return Status();
                });
                EXPECT_TRUE(ran.is_ok()) << ran.message();
                return outcome;
            }

            /** @brief Holds the host adapter that makes the recorder. */
            HostExecutionBackend backend;

            /** @brief Holds what the transforms were asked. */
            Journal journal;

            /** @brief Holds the chain under test. */
            GradientTransformChain chain;
    };

    /** @brief Provides the chain to the cases that stop the process. */
    class Medium_GradientTransformChainFatal : public Small_GradientTransformChain
    {
    };
} // namespace

/** @brief Tests that a chain with no transform records no task. */
TEST_F(Small_GradientTransformChain, AnEmptyChainRecordsNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::size_t recorded, record());

    EXPECT_EQ(recorded, 0u);
    EXPECT_EQ(chain.size(), 0u);
}

/** @brief Tests that the transforms are recorded in the order they were added. */
TEST_F(Small_GradientTransformChain, TheTransformsAreRecordedInTheOrderTheyWereAdded)
{
    SA_EXPECT_OK(add("first", 2));
    SA_EXPECT_OK(add("second", 3));

    SA_ASSERT_OK_AND_ASSIGN(const std::size_t recorded, record());

    EXPECT_EQ(recorded, 5u);
    EXPECT_THAT(journal.recorded, ::testing::ElementsAre("first", "second"));
}

/** @brief Tests that a failing transform ends the recording and is returned. */
TEST_F(Small_GradientTransformChain, AFailingTransformEndsTheRecording)
{
    SA_EXPECT_OK(add("first", 2));
    SA_EXPECT_OK(add("broken", 0, true));
    SA_EXPECT_OK(add("third", 1));

    SA_EXPECT_FAILURE(record(), StatusCode::Unsupported, "the journal refuses");

    EXPECT_THAT(journal.recorded, ::testing::ElementsAre("first", "broken"));
}

/** @brief Tests that every transform is handed the scale of the replay. */
TEST_F(Small_GradientTransformChain, EveryTransformIsHandedTheScaleOfTheReplay)
{
    SA_EXPECT_OK(add("first", 1));
    SA_EXPECT_OK(add("second", 1));

    chain.before_replay(0.25f);

    EXPECT_THAT(journal.scales, ::testing::ElementsAre(0.25f, 0.25f));
}

/** @brief Tests that the chain names its transforms by position. */
TEST_F(Small_GradientTransformChain, ATransformIsReadByItsPosition)
{
    SA_EXPECT_OK(add("first", 1));
    SA_EXPECT_OK(add("second", 1));

    EXPECT_EQ(chain.size(), 2u);
    EXPECT_EQ(chain.at(0).type_name(), "first");
    EXPECT_EQ(chain.at(1).type_name(), "second");
}

/** @brief Tests that a null transform is refused and the chain stays as it was. */
TEST_F(Small_GradientTransformChain, ANullTransformIsRefused)
{
    SA_EXPECT_FAILURE(chain.add(nullptr), StatusCode::InvalidDescription, "null transform");

    EXPECT_EQ(chain.size(), 0u);
}

/** @brief Tests that a position the chain does not have stops the process. */
TEST_F(Medium_GradientTransformChainFatal, APositionBehindTheLastIsFatal)
{
    SA_EXPECT_OK(add("first", 1));

    SA_EXPECT_FATAL(static_cast<void>(chain.at(1)), "1 gradient transforms",
                    "no transform 1");
}
