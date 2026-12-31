/**************************************************************************/
/* test_buffer_update_recorder.cpp                                        */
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
 * @file test_buffer_update_recorder.cpp
 * @brief Tests BufferUpdateRecorder, the recorder that blends a running statistic.
 * @author Mustafa Garip
 * @see tests/core/graph/test_buffer_update_recorder.md
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/report/run_report.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/execution/step_tasks.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/buffer_update_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The weight the blend gives the buffer's current content. */
    constexpr double K_MOMENTUM = 0.1;

    /** @brief The factor the batch value is scaled by before it is blended in. */
    constexpr double K_SOURCE_SCALE = 2.0;

    /**
     * @brief The rounded operations on the longest path to one blended element: a weight rounds,
     *        its product with the running or the batch value rounds, and the sum of the two
     *        rounds once; each path is 3 deep, and the paths run side by side.
     */
    constexpr std::size_t K_BLEND_OPERATIONS = 3;

    /** @brief Allocates a vector of @p values with dtype @p dtype and fills it with them. */
    Result<SushiBLAS::Tensor> vector_of(SushiBLAS::Engine& engine,
                                        const std::vector<double>& values, DType dtype)
    {
        SA_TRY_ASSIGN(SushiBLAS::Tensor tensor,
                      allocate_tensor(engine,
                                      Shape{static_cast<std::int64_t>(values.size())}, dtype));
        SaTest::write_tensor(tensor,
                             SushiRuntime::span<const double>(values.data(), values.size()));
        return std::move(tensor);
    }

    /** @brief Provides the host backend the targets, the sources and the recordings live on. */
    class HostBlend
    {
        protected:
            /** @brief Replays @p tasks once and returns its status. */
            static Status replay_once(StepTasks& tasks)
            {
                SushiRuntime::RunReport report;
                return tasks.replay(report);
            }

            /** @brief The host backend the tensors are allocated from. */
            HostExecutionBackend backend;
    };

    /** @brief Holds a count of slots; each blends a two-element source into a two-element target. */
    struct SlotCountRow
    {
        std::string name;               /**< The row's name. */
        std::size_t slots;              /**< The slots the recorder holds. */
        std::size_t recorded_tasks;     /**< The tasks it records: one for up to 16 slots. */
    };

    /** @brief Records a recorder of a given slot count. */
    class Small_BufferUpdateRecorderCount : public HostBlend,
                                            public ::testing::TestWithParam<SlotCountRow>
    {
    };

    /** @brief Holds one element of a running statistic and the batch statistic blended into it. */
    struct BlendRow
    {
        std::string name;       /**< The row's name. */
        double running;         /**< The element the target holds. */
        double batch;           /**< The element the source holds. */
    };

    /** @brief Replays recorders whose slots differ. */
    class Small_BufferUpdateSlots : public HostBlend, public ::testing::Test
    {
        protected:
            /** @brief Records @p slots, expects @p tasks tasks and replays them once. */
            void blend(const std::vector<Graph::BufferUpdateSlot>& slots, std::size_t tasks)
            {
                Graph::BufferUpdateRecorder recorder(slots);
                SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<StepTasks> step_tasks,
                                        backend.make_tasks());
                const Graph::StepRecording step(step_tasks->recorder(),
                                                step_tasks->runtime_recorder());
                SA_ASSERT_OK_AND_ASSIGN(const std::size_t recorded,
                                        recorder.record_into_step(step));
                EXPECT_EQ(recorded, tasks);
                SA_EXPECT_OK(step_tasks->seal());
                SA_EXPECT_OK(replay_once(*step_tasks));
            }
    };

    /** @brief Replays one blend of one element. */
    class Small_BufferUpdateBlend : public HostBlend, public ::testing::TestWithParam<BlendRow>
    {
    };
} // namespace

/** @brief Tests that a recorder records one task for up to sixteen slots, and none for none. */
TEST_P(Small_BufferUpdateRecorderCount, OneTaskForSixteenSlotsAndNoneForNoSlot)
{
    const SlotCountRow& row = GetParam();
    std::vector<Graph::BufferUpdateSlot> slots;
    for (std::size_t slot = 0; slot < row.slots; ++slot)
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor target,
                                vector_of(backend.engine(), {1.0, 2.0}, DType::Float64));
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor source,
                                vector_of(backend.engine(), {3.0, 4.0}, DType::Float64));
        slots.push_back(Graph::BufferUpdateSlot{target, source, K_MOMENTUM, K_SOURCE_SCALE});
    }
    Graph::BufferUpdateRecorder recorder(std::move(slots));

    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<StepTasks> tasks, backend.make_tasks());
    const Graph::StepRecording step(tasks->recorder(), tasks->runtime_recorder());
    SA_ASSERT_OK_AND_ASSIGN(const std::size_t recorded, recorder.record_into_step(step));

    EXPECT_EQ(recorder.slot_count(), row.slots);
    EXPECT_EQ(recorded, row.recorded_tasks);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_BufferUpdateRecorderCount,
    ::testing::Values(SlotCountRow{"NoSlot", 0, 0}, SlotCountRow{"OneSlot", 1, 1},
                      SlotCountRow{"SixteenSlots", 16, 1},
                      SlotCountRow{"SeventeenSlots", 17, 2}),
    [](const ::testing::TestParamInfo<SlotCountRow>& info) { return info.param.name; });

/**
 * @brief Tests that one replay of a recorder leaves the target at
 *        (1 - momentum) * running + momentum * source_scale * batch.
 */
TEST_P(Small_BufferUpdateBlend, OneReplayBlendsTheSourceIntoTheTarget)
{
    const BlendRow& row = GetParam();
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor target,
                            vector_of(backend.engine(), {row.running}, DType::Float64));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor source,
                            vector_of(backend.engine(), {row.batch}, DType::Float64));

    std::vector<Graph::BufferUpdateSlot> slots;
    slots.push_back(Graph::BufferUpdateSlot{target, source, K_MOMENTUM, K_SOURCE_SCALE});
    Graph::BufferUpdateRecorder recorder(std::move(slots));

    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<StepTasks> tasks, backend.make_tasks());
    const Graph::StepRecording step(tasks->recorder(), tasks->runtime_recorder());
    SA_EXPECT_OK(recorder.record_into_step(step));
    SA_EXPECT_OK(tasks->seal());
    SA_EXPECT_OK(replay_once(*tasks));

    const std::vector<double> blended = SaTest::read_tensor(target);
    ASSERT_EQ(blended.size(), 1u);
    const double expected =
        (1.0 - K_MOMENTUM) * row.running + K_MOMENTUM * K_SOURCE_SCALE * row.batch;
    EXPECT_TRUE(TestSupport::is_within(
        TestSupport::measure_relative_error<double>(blended.front(), expected,
                                                    K_BLEND_OPERATIONS)));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_BufferUpdateBlend,
    ::testing::Values(BlendRow{"AboveTheBatch", 1.0, 0.25}, BlendRow{"BelowTheBatch", -2.0, 3.0},
                      BlendRow{"BatchBelowZero", 0.5, -1.0}, BlendRow{"BatchAboveRunning", 4.0, 2.0}),
    [](const ::testing::TestParamInfo<BlendRow>& info) { return info.param.name; });

/** @brief Tests that slots of different extents each move by their own weight and source. */
TEST_F(Small_BufferUpdateSlots, EachSlotOfATaskMovesByItsOwnWeights)
{
    std::vector<Graph::BufferUpdateSlot> slots;
    std::vector<std::vector<double>> expected;
    for (std::size_t slot = 0; slot < 5; ++slot)
    {
        const double base = static_cast<double>(slot);
        const double momentum = 0.25 * base;
        std::vector<double> running;
        std::vector<double> batch;
        expected.emplace_back();
        for (std::size_t at = 0; at < 2 * slot + 1; ++at)
        {
            running.push_back(base + static_cast<double>(at));
            batch.push_back(8.0 - static_cast<double>(at));
            expected.back().push_back((1.0 - momentum) * running.back() + momentum * batch.back());
        }
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor target,
                                vector_of(backend.engine(), running, DType::Float64));
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor source,
                                vector_of(backend.engine(), batch, DType::Float64));
        slots.push_back(Graph::BufferUpdateSlot{target, source, momentum, 1.0});
    }

    ASSERT_NO_FATAL_FAILURE(blend(slots, 1));

    for (std::size_t slot = 0; slot < slots.size(); ++slot)
        EXPECT_EQ(SaTest::read_tensor(slots[slot].target), expected[slot]) << "slot " << slot;
}

/** @brief Tests that a target given twice is blended twice, in the order of its slots. */
TEST_F(Small_BufferUpdateSlots, ATargetGivenTwiceIsBlendedTwiceInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor target,
                            vector_of(backend.engine(), {8.0}, DType::Float64));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor first,
                            vector_of(backend.engine(), {4.0}, DType::Float64));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor second,
                            vector_of(backend.engine(), {16.0}, DType::Float64));

    ASSERT_NO_FATAL_FAILURE(blend({Graph::BufferUpdateSlot{target, first, 0.5, 1.0},
                                   Graph::BufferUpdateSlot{target, second, 0.25, 1.0}},
                                  2));

    EXPECT_EQ(SaTest::read_tensor(target), std::vector<double>{8.5});
}

/** @brief Tests that a momentum of 1 replaces a target that holds no number. */
TEST_F(Small_BufferUpdateSlots, AMomentumOfOneReplacesANaN)
{
    SA_ASSERT_OK_AND_ASSIGN(
        SushiBLAS::Tensor target,
        vector_of(backend.engine(), {std::numeric_limits<double>::quiet_NaN()}, DType::Float64));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor source,
                            vector_of(backend.engine(), {3.0}, DType::Float64));

    ASSERT_NO_FATAL_FAILURE(blend({Graph::BufferUpdateSlot{target, source, 1.0, 1.0}}, 1));

    EXPECT_EQ(SaTest::read_tensor(target), std::vector<double>{3.0});
}
