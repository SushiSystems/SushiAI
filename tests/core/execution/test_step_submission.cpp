/**************************************************************************/
/* test_step_submission.cpp                                               */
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
 * @file test_step_submission.cpp
 * @brief Tests that a backend records a step as a command graph only when it was told to.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/report/run_report.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/engine_fixture/test_environment.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/execution/step_submission.hpp>
#include <SushiAI/execution/step_tasks.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <support/replaying_device.hpp>

namespace
{
    namespace SaTest = SushiAI::Test;

    /** @brief Records one kernel that a command graph may hold and replays it. */
    class Medium_StepSubmission : public SaTest::EngineTest
    {
        protected:
            /** @brief Allocates the values 3, 4, 6 and 8 and room for the norm of each pair. */
            void SetUp() override
            {
                SaTest::EngineTest::SetUp();
                const std::int64_t dims[1] = {4};
                const std::int64_t norm_dims[1] = {2};
                SA_ASSERT_OK_AND_ASSIGN(
                    values, SushiAI::allocate_tensor(
                                *engine, SushiRuntime::span<const std::int64_t>(dims, 1)));
                SA_ASSERT_OK_AND_ASSIGN(
                    norms, SushiAI::allocate_tensor(
                               *engine, SushiRuntime::span<const std::int64_t>(norm_dims, 1)));
                const std::vector<double> pairs{3.0, 4.0, 6.0, 8.0};
                SaTest::write_tensor(values,
                                     SushiRuntime::span<const double>(pairs.data(), pairs.size()));
            }

            /** @brief Makes a recording of the kernel on a backend that submits as @p submission. */
            [[nodiscard]] std::unique_ptr<SushiAI::StepTasks> recorded_on(
                SushiAI::StepSubmission submission)
            {
                SushiAI::RuntimeExecutionBackend maker(SaTest::TestEnvironment::runtime(), *engine,
                                                       submission);
                std::unique_ptr<SushiAI::StepTasks> tasks = maker.make_tasks().value();
                SushiAI::DeviceKernels::record_unit_norms(tasks->recorder(), values, norms, 2, 2,
                                                          "pair_norms");
                return tasks;
            }

            /** @brief Replays @p tasks twice and returns the layer the second replay ran on. */
            [[nodiscard]] SushiRuntime::ExecutionLayer layer_of(SushiAI::StepTasks& tasks)
            {
                SushiRuntime::RunReport report;
                SA_EXPECT_OK(tasks.seal());
                SA_EXPECT_OK(tasks.replay(report));
                SA_EXPECT_OK(tasks.replay(report));
                return report.layer;
            }

            SushiBLAS::Tensor values; /**< @brief Holds the two pairs. */
            SushiBLAS::Tensor norms;  /**< @brief Receives the norm of each pair. */
    };
} // namespace

/** @brief Tests that a recording its owner replays many times runs as one command graph. */
TEST_F(Medium_StepSubmission, ARecordingReplayedManyTimesRunsAsOneCommandGraph)
{
    if (!SaTest::first_device_replays(SaTest::TestEnvironment::runtime()))
        GTEST_SKIP() << "the first device is no CUDA GPU";
    const std::unique_ptr<SushiAI::StepTasks> tasks =
        recorded_on(SushiAI::StepSubmission::CommandGraph);

    tasks->expect_many_replays();

    EXPECT_EQ(layer_of(*tasks), SushiRuntime::ExecutionLayer::Replay);
    EXPECT_EQ(SaTest::read_tensor(norms), (std::vector<double>{5.0, 10.0}));
}

/** @brief Tests that a recording no owner announced many replays of is submitted task by task. */
TEST_F(Medium_StepSubmission, ARecordingWithNoReplaysAnnouncedRunsTaskByTask)
{
    const std::unique_ptr<SushiAI::StepTasks> tasks =
        recorded_on(SushiAI::StepSubmission::CommandGraph);

    EXPECT_EQ(layer_of(*tasks), SushiRuntime::ExecutionLayer::Chain);
}

/** @brief Tests that a backend made to submit each task records no command graph. */
TEST_F(Medium_StepSubmission, ABackendThatSubmitsEachTaskRunsManyReplaysTaskByTask)
{
    const std::unique_ptr<SushiAI::StepTasks> tasks =
        recorded_on(SushiAI::StepSubmission::EachTask);

    tasks->expect_many_replays();

    EXPECT_EQ(layer_of(*tasks), SushiRuntime::ExecutionLayer::Chain);
    EXPECT_EQ(SaTest::read_tensor(norms), (std::vector<double>{5.0, 10.0}));
}
