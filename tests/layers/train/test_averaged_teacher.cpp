/**************************************************************************/
/* test_averaged_teacher.cpp                                              */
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
 * @file test_averaged_teacher.cpp
 * @brief Tests that an averaged teacher runs under the average once bound.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/train/averaged_teacher.hpp>

#include "recording_teacher.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Appends "enter;" and "leave;" to a trace. */
    class TracingWeights final : public Optim::EvaluationWeights
    {
        public:
            /** @brief Stores the trace. */
            explicit TracingWeights(std::string& trace) noexcept : trace_(&trace)
            {

            }

            Status enter_evaluation(ExecutionBackend&) noexcept override
            {
                trace_->append("enter;");
                exchanged_ = true;
                return Status();
            }

            Status leave_evaluation(ExecutionBackend&) noexcept override
            {
                trace_->append("leave;");
                exchanged_ = false;
                return Status();
            }

            bool is_exchanged() const noexcept override { return exchanged_; }

        private:
            std::string* trace_;
            bool exchanged_ = false;
    };
} // namespace

/** @brief Tests that a teacher without an average refuses to fill. */
TEST(Small_AveragedTeacher, AnUnboundTeacherRefuses)
{
    HostExecutionBackend backend;
    Train::AveragedTeacher teacher({});
    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor inputs,
                            allocate_tensor(backend.engine(), Shape{1, 2}, DType::Float32,
                                            TensorAccess::Host));
    std::vector<Data::BatchTarget> targets;

    SA_EXPECT_FAILURE(teacher.fill(inputs, targets), StatusCode::InvalidDescription, "ema");
}

/** @brief Tests that the bound teacher runs between the entry and the exit. */
TEST(Small_AveragedTeacher, TheTeacherRunsUnderTheAverage)
{
    HostExecutionBackend backend;
    std::string trace;
    SaTest::RecordingTeacher inner(&trace);
    TracingWeights weights(trace);
    Train::AveragedTeacher teacher(inner.targets());
    teacher.bind(inner, weights, backend);
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor inputs,
                            allocate_tensor(backend.engine(), Shape{1, 2}, DType::Float32,
                                            TensorAccess::Host));
    std::vector<Data::BatchTarget> targets(1);
    targets[0].role = "teacher_logits";
    SA_ASSERT_OK_AND_ASSIGN(targets[0].values,
                            allocate_tensor(backend.engine(), Shape{1, 2}, DType::Float32,
                                            TensorAccess::Host));

    SA_EXPECT_OK(teacher.fill(inputs, targets));

    EXPECT_EQ(trace, "enter;fill;leave;");
    EXPECT_EQ(teacher.targets().size(), 1u);
}
