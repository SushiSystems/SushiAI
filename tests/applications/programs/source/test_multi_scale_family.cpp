/**************************************************************************/
/* test_multi_scale_family.cpp                                            */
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
 * @file test_multi_scale_family.cpp
 * @brief Tests which family MultiScaleFamily hands each batch, resized to that family's size.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/shape/tensor_shape.hpp>

#include "multi_scale_family.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Records the batches, truths and updates a family is given, and trains nothing. */
    class CountingFamily final : public Apps::DetectionFamily
    {
        public:
            /** @brief Returns an empty subject; the cases check no dataset. */
            [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override
            {
                return {};
            }

            /** @brief Returns an empty description; the cases check no dataset. */
            [[nodiscard]] Result<Data::InputDescription> input_description() const override
            {
                return Data::InputDescription{};
            }

            /** @brief Keeps the images and the boxes of @p batch and counts it. */
            [[nodiscard]] Result<double> run_batch(
                const Data::Batch& batch,
                const Vision::Detect::GroundTruthBatch& truth) override
            {
                SA_TRY_ASSIGN(shape, checked_shape_of(batch.inputs));
                SA_TRY_ASSIGN(images, read_elements<float>(batch.inputs));
                boxes = truth.boxes;
                ++runs;
                return 1.0;
            }

            /** @brief Counts the update. */
            [[nodiscard]] Status apply_update() override
            {
                ++updates;
                return Status();
            }

            /** @brief Prints nothing. */
            void print_epoch(std::int64_t, std::int64_t, double) const override
            {

            }

            /** @brief Returns the batches counted and restored. */
            [[nodiscard]] std::size_t run_count() const noexcept override
            {
                return runs;
            }

            /** @brief Sets the count of batches. */
            [[nodiscard]] Status restore_run_count(std::size_t count) override
            {
                runs = count;
                return Status();
            }

            /** @brief Returns one compile. */
            [[nodiscard]] Result<std::size_t> compile_count() const override
            {
                return std::size_t{1};
            }

            Shape shape;              /**< Holds the shape of the last images. */
            std::vector<float> images; /**< Holds the last images. */
            std::vector<float> boxes;  /**< Holds the last boxes. */
            std::size_t runs = 0;      /**< Counts the batches. */
            int updates = 0;           /**< Counts the updates. */
    };

    /**
     * @brief Returns a schedule of 2 by 2 and 4 by 4, drawn every batch; seed 7 draws 1, 0,
     *        0, 1, 0.
     */
    Vision::Training::MultiScaleSchedule two_sizes()
    {
        Vision::Training::MultiScaleSchedule schedule;
        schedule.sizes = {{2, 2}, {4, 4}};
        schedule.every = 1;
        return schedule;
    }

    /** @brief Provides the engine each case allocates its images on. */
    class Medium_MultiScaleFamily : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that a batch drawn at another size reaches that family resized, boxes too. */
TEST_F(Medium_MultiScaleFamily, ABatchOfAnotherSizeReachesItsFamilyResized)
{
    CountingFamily base;
    CountingFamily large;
    Apps::MultiScaleFamily family(backend(), base, {2, 2}, two_sizes(), {&base, &large}, 7,
                                  false);
    Data::Batch batch;
    SA_ASSERT_OK_AND_ASSIGN(batch.inputs,
                            allocate_tensor(backend().engine(), Shape{1, 2, 2, 1}));
    SA_EXPECT_OK(write_elements(batch.inputs, std::vector<float>{2.0f, 2.0f, 2.0f, 2.0f}));
    Vision::Detect::GroundTruthBatch truth;
    truth.batch = 1;
    truth.max_boxes = 1;
    truth.boxes = {0.0f, 0.0f, 1.0f, 2.0f};

    SA_ASSERT_OK_AND_ASSIGN(const double loss, family.run_batch(batch, truth));

    EXPECT_EQ(loss, 1.0);
    EXPECT_EQ(base.runs, 0u);
    EXPECT_EQ(large.runs, 1u);
    EXPECT_EQ(large.updates, 0);
    EXPECT_EQ(large.shape, (Shape{1, 4, 4, 1}));
    EXPECT_EQ(large.images, std::vector<float>(16, 2.0f));
    EXPECT_EQ(large.boxes, (std::vector<float>{0.0f, 0.0f, 2.0f, 4.0f}));
}

/** @brief Tests that a restored count is split over the sizes as the schedule drew them. */
TEST_F(Medium_MultiScaleFamily, ARestoredCountIsSplitAsTheScheduleDrewIt)
{
    CountingFamily base;
    CountingFamily large;
    Apps::MultiScaleFamily family(backend(), base, {2, 2}, two_sizes(), {&base, &large}, 7,
                                  false);

    SA_EXPECT_OK(family.restore_run_count(5));

    EXPECT_EQ(base.runs, 3u);
    EXPECT_EQ(large.runs, 2u);
    EXPECT_EQ(family.run_count(), 5u);
}

/** @brief Tests that each batch of a run that updates every batch is followed by its update. */
TEST_F(Medium_MultiScaleFamily, ABatchIsFollowedByItsUpdateWhenAsked)
{
    CountingFamily base;
    Vision::Training::MultiScaleSchedule schedule = two_sizes();
    schedule.sizes = {{2, 2}};
    Apps::MultiScaleFamily family(backend(), base, {2, 2}, schedule, {&base}, 7, true);
    Data::Batch batch;
    SA_ASSERT_OK_AND_ASSIGN(batch.inputs,
                            allocate_tensor(backend().engine(), Shape{1, 2, 2, 1}));
    SA_EXPECT_OK(write_elements(batch.inputs, std::vector<float>(4, 0.0f)));

    SA_ASSERT_OK_AND_ASSIGN(const double loss,
                            family.run_batch(batch, Vision::Detect::GroundTruthBatch{}));

    EXPECT_EQ(loss, 1.0);
    EXPECT_EQ(base.runs, 1u);
    EXPECT_EQ(base.updates, 1);
}
