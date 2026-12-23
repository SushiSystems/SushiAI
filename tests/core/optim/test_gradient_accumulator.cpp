/**************************************************************************/
/* test_gradient_accumulator.cpp                                          */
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
 * @file test_gradient_accumulator.cpp
 * @brief Tests GradientAccumulator: the sums of its replays and the mean a release writes.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/gradient_accumulator.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/optim/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns one float32 slot per entry of @p gradients, each parameter all zeros. */
    std::vector<Optim::ParameterSlot> make_slots(
        ExecutionBackend& backend, const std::vector<std::vector<double>>& gradients)
    {
        std::vector<Optim::ParameterSlot> slots;
        for (std::size_t i = 0; i < gradients.size(); ++i)
        {
            const Shape shape{static_cast<std::int64_t>(gradients[i].size())};
            SushiBLAS::Tensor parameter =
                SaTest::require_value(allocate_tensor(backend.engine(), shape, DType::Float32));
            SushiBLAS::Tensor gradient =
                SaTest::require_value(allocate_tensor(backend.engine(), shape, DType::Float32));

            SaTest::write_tensor(parameter, std::vector<double>(gradients[i].size(), 0.0));
            SaTest::write_tensor(gradient, gradients[i]);
            slots.push_back(Optim::ParameterSlot{"slot" + std::to_string(i),
                                                 std::move(parameter), std::move(gradient)});
        }
        return slots;
    }

    /** @brief Returns an accumulator over @p slots with the release @p reduction states. */
    std::unique_ptr<Optim::GradientAccumulator> make_accumulator(
        ExecutionBackend& backend, const std::vector<Optim::ParameterSlot>& slots,
        Optim::GradientReduction reduction = Optim::GradientReduction::Mean)
    {
        return SaTest::require_value(Optim::GradientAccumulator::make(
            backend, SushiRuntime::span<const Optim::ParameterSlot>(slots.data(), slots.size()),
            reduction));
    }

    /** @brief Holds an accumulator and the two steps that record its sums and its release. */
    struct AccumulatorSteps
    {
        std::vector<Optim::ParameterSlot> slots;                 /**< The slots summed. */
        std::unique_ptr<Optim::GradientAccumulator> accumulator; /**< Sums the gradients. */
        Graph::Graph empty;                                      /**< Holds no node. */
        std::unique_ptr<Graph::TensorPool> pool;                 /**< Holds no tensor. */
        std::unique_ptr<Graph::CompiledStep> sum;                /**< Replays the sums. */
        std::unique_ptr<Graph::CompiledStep> release;            /**< Replays the release. */
    };

    /** @brief Provides the engine and backend of the program to the cases that run a kernel. */
    class Medium_GradientAccumulator : public SaTest::EngineTest
    {
        protected:
            /** @brief Returns the two steps of an accumulator over @p gradients. */
            std::unique_ptr<AccumulatorSteps> compile(
                const std::vector<std::vector<double>>& gradients,
                Optim::GradientReduction reduction = Optim::GradientReduction::Mean)
            {
                auto steps = std::make_unique<AccumulatorSteps>();
                steps->slots = make_slots(backend(), gradients);
                steps->accumulator = make_accumulator(backend(), steps->slots, reduction);
                steps->pool = std::make_unique<Graph::TensorPool>(*engine);
                steps->sum = SaTest::require_value(Graph::CompiledStep::compile(
                    backend(), steps->empty, *steps->pool, &steps->accumulator->summing()));
                steps->release = SaTest::require_value(Graph::CompiledStep::compile(
                    backend(), steps->empty, *steps->pool, &steps->accumulator->releasing()));
                return steps;
            }
    };

    /** @brief Provides the host backend to the cases that run no kernel. */
    class Small_GradientAccumulator : public ::testing::Test
    {
        protected:
            /** @brief Holds the host adapter the accumulator allocates from. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the host backend to the cases that stop the process. */
    class Medium_GradientAccumulatorFatal : public Small_GradientAccumulator
    {
    };
} // namespace

/** @brief Tests that the release after two replays writes the mean of their gradients. */
TEST_F(Medium_GradientAccumulator, TwoReplaysReleaseTheirMean)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{2.0, 4.0, 6.0}});
    const SushiBLAS::Tensor gradient = steps->slots.front().gradient;

    SA_EXPECT_OK(steps->sum->run());
    SaTest::write_tensor(gradient, std::vector<double>{4.0, 0.0, -6.0});
    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->release->run());

    EXPECT_THAT(SaTest::read_tensor(gradient), ::testing::ElementsAre(3.0, 2.0, 0.0));
}

/** @brief Tests that a sum reduction releases the gradients of the replays added up. */
TEST_F(Medium_GradientAccumulator, ASumReductionReleasesTheGradientsAddedUp)
{
    const std::unique_ptr<AccumulatorSteps> steps =
        compile({{2.0, 4.0, 6.0}}, Optim::GradientReduction::Sum);
    const SushiBLAS::Tensor gradient = steps->slots.front().gradient;

    SA_EXPECT_OK(steps->sum->run());
    SaTest::write_tensor(gradient, std::vector<double>{4.0, 0.0, -6.0});
    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->release->run());

    EXPECT_THAT(SaTest::read_tensor(gradient), ::testing::ElementsAre(6.0, 4.0, 0.0));
}

/** @brief Tests that one replay releases its own gradient unchanged. */
TEST_F(Medium_GradientAccumulator, OneReplayReleasesItsOwnGradient)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{2.0, -4.0, 6.0}});
    const SushiBLAS::Tensor gradient = steps->slots.front().gradient;

    SA_EXPECT_OK(steps->sum->run());
    SaTest::write_tensor(gradient, std::vector<double>{0.0, 0.0, 0.0});
    SA_EXPECT_OK(steps->release->run());

    EXPECT_THAT(SaTest::read_tensor(gradient), ::testing::ElementsAre(2.0, -4.0, 6.0));
}

/** @brief Tests that a release leaves nothing of its sum to the replays after it. */
TEST_F(Medium_GradientAccumulator, AReleaseStartsTheNextSumAtZero)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{2.0, 4.0, 6.0}});
    const SushiBLAS::Tensor gradient = steps->slots.front().gradient;
    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->release->run());

    SaTest::write_tensor(gradient, std::vector<double>{10.0, 20.0, 30.0});
    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->release->run());

    EXPECT_THAT(SaTest::read_tensor(gradient), ::testing::ElementsAre(10.0, 20.0, 30.0));
}

/** @brief Tests that the gradient of every slot is summed into a sum of its own. */
TEST_F(Medium_GradientAccumulator, EverySlotHasASumOfItsOwn)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{1.0, 1.0}, {8.0, 8.0, 8.0}});
    const SushiBLAS::Tensor first = steps->slots[0].gradient;
    const SushiBLAS::Tensor second = steps->slots[1].gradient;

    SA_EXPECT_OK(steps->sum->run());
    SaTest::write_tensor(first, std::vector<double>{3.0, 5.0});
    SaTest::write_tensor(second, std::vector<double>{0.0, 0.0, -8.0});
    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->release->run());

    EXPECT_THAT(SaTest::read_tensor(first), ::testing::ElementsAre(2.0, 3.0));
    EXPECT_THAT(SaTest::read_tensor(second), ::testing::ElementsAre(4.0, 4.0, 0.0));
}

/** @brief Tests that pending() counts the replays summed and a release sets it back to zero. */
TEST_F(Medium_GradientAccumulator, PendingCountsTheReplaysSinceTheLastRelease)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{1.0, 2.0}});
    const std::size_t at_start = steps->accumulator->pending();

    SA_EXPECT_OK(steps->sum->run());
    SA_EXPECT_OK(steps->sum->run());
    const std::size_t after_two = steps->accumulator->pending();
    SA_EXPECT_OK(steps->release->run());

    EXPECT_EQ(at_start, 0u);
    EXPECT_EQ(after_two, 2u);
    EXPECT_EQ(steps->accumulator->pending(), 0u);
}

/** @brief Tests that each recorder records one task per gradient. */
TEST_F(Medium_GradientAccumulator, EachRecorderRecordsOneTaskPerGradient)
{
    const std::unique_ptr<AccumulatorSteps> steps = compile({{1.0}, {2.0, 3.0}, {4.0}});

    EXPECT_EQ(steps->accumulator->gradient_count(), 3u);
    EXPECT_EQ(steps->sum->operation_count(), 3u);
    EXPECT_EQ(steps->release->operation_count(), 3u);
}

/** @brief Tests that an accumulator over no slot is refused. */
TEST_F(Small_GradientAccumulator, NoSlotIsRefused)
{
    SA_EXPECT_FAILURE(Optim::GradientAccumulator::make(
                          backend, SushiRuntime::span<const Optim::ParameterSlot>()),
                      StatusCode::InvalidDescription, "at least one parameter");
}

/** @brief Tests that a release with no replay summed stops the process. */
TEST_F(Medium_GradientAccumulatorFatal, AReleaseWithNothingSummedIsFatal)
{
    const std::vector<Optim::ParameterSlot> slots = make_slots(backend, {{1.0, 2.0}});
    const std::unique_ptr<Optim::GradientAccumulator> accumulator =
        make_accumulator(backend, slots);

    SA_EXPECT_FATAL(accumulator->releasing().before_replay(), "none has run");
}
