/**************************************************************************/
/* test_free_device_assignment.cpp                                        */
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
 * @file test_free_device_assignment.cpp
 * @brief Tests that the kernels of FreeDeviceAssignment fill the leaves the host stage fills.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/free_device_assignment.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/seeded_noise/host_noise.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/vision/detect/free/free_task.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/free_class_loss_choice.hpp>
#include <SushiAI/vision/training/free_host_assignment.hpp>
#include <SushiAI/vision/training/free_loss_gains.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using Vision::Detect::GroundTruthBatch;
using Vision::Training::FreeDeviceAssignment;
using Vision::Training::FreeHostAssignment;
using Vision::Training::FreeModelFacts;
using Vision::Training::FreeObjective;
using Vision::Training::HostValue;

namespace
{
    /** @brief Holds the images of a batch. */
    constexpr std::int64_t K_BATCH = 3;

    /** @brief Holds the classes of the ports. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Holds the side of the square input in pixels. */
    constexpr std::int64_t K_INPUT_SIDE = 64;

    /** @brief Holds the stride of each level. */
    constexpr std::array<std::int64_t, 3> K_STRIDES = {8, 16, 32};

    /** @brief Holds more boxes than the first recording has slots for. */
    constexpr std::int64_t K_MANY_BOXES = 70;

    /**
     * @brief Bounds a leaf against the host's, relative to its largest value: 2048 float unit
     *        roundoffs, as the test of the host stage bounds a value behind a softmax and a CIoU.
     */
    constexpr double K_TOLERANCE = 2048.0 * TestSupport::unit_roundoff<float>();

    /** @brief Describes one head and what its loss reads. */
    struct HeadCase
    {
        const char* name;     /**< The suffix of the test. */
        std::int64_t bins;    /**< Distribution bins of a side. */
        bool one_to_one;      /**< Whether the head has a one-to-one copy. */
        float l1_gain;        /**< The gain of the L1 term, which reads two leaves of its own. */
        bool weighs_images;   /**< Whether each image has a weight. */
    };

    /** @brief Runs every head on the host backend. */
    class Small_FreeDeviceAssignment : public ::testing::TestWithParam<HeadCase>
    {
        protected:
            /** @brief Returns the backend whose kernels run on the host. */
            ExecutionBackend& backend() { return host_; }

        private:
            /** @brief Holds the host backend. */
            HostExecutionBackend host_;
    };

    /** @brief Runs every head on the device. */
    class Medium_FreeDeviceAssignment : public SaTest::EngineTest,
                                        public ::testing::WithParamInterface<HeadCase>
    {

    };

    /** @brief Returns the objective of @p head over three levels. */
    Result<FreeObjective> make_objective(const HeadCase& head)
    {
        FreeModelFacts facts;
        facts.reg_max = head.bins;
        facts.classes = K_CLASSES;
        facts.has_one_to_one = head.one_to_one;
        for (const std::int64_t stride : K_STRIDES)
        {
            const std::string suffix = std::to_string(stride);
            Vision::Training::FreeLevelFacts level;
            level.height = K_INPUT_SIDE / stride;
            level.width = K_INPUT_SIDE / stride;
            level.stride = stride;
            level.one_to_many = {"boxes" + suffix, "scores" + suffix};
            if (head.one_to_one)
                level.one_to_one = {"copy_boxes" + suffix, "copy_scores" + suffix};
            facts.levels.push_back(level);
        }

        Vision::Training::FreeLossGains gains;
        gains.l1_gain = head.l1_gain;
        return FreeObjective::make(facts, Vision::Detect::Free::FreeTask{}, K_BATCH, gains,
                                   Vision::Training::make_assigned_class_loss().value(), {},
                                   head.weighs_images);
    }

    /**
     * @brief Returns @p boxes boxes in the first image, none in the second and three in the
     *        third, with centres and sides drawn over the input, so that many of them overlap.
     */
    GroundTruthBatch make_truth(std::int64_t boxes, bool weighs_images)
    {
        GroundTruthBatch truth;
        truth.batch = K_BATCH;
        truth.max_boxes = boxes;
        const std::array<std::int64_t, K_BATCH> counts = {boxes, 0, 3};
        SaTest::HostNoise noise(20261231ull);
        for (std::int64_t row = 0; row < K_BATCH * boxes; ++row)
        {
            const bool valid = row % boxes < counts[static_cast<std::size_t>(row / boxes)];
            const double x = 32.0 + noise.next(24.0);
            const double y = 32.0 + noise.next(24.0);
            const double half_width = valid ? 9.0 + noise.next(8.0) : 0.0;
            const double half_height = valid ? 9.0 + noise.next(8.0) : 0.0;
            truth.valid.push_back(valid ? 1 : 0);
            truth.labels.push_back(valid ? row % K_CLASSES : 0);
            for (const double corner : {x - half_width, y - half_height, x + half_width,
                                        y + half_height})
                truth.boxes.push_back(static_cast<float>(corner));
        }
        if (weighs_images)
            truth.weights = {0.5f, 2.0f, 3.0f};
        return truth;
    }

    /** @brief Returns the value lists of @p ports, drawn so that boxes span a few cells. */
    std::vector<std::vector<float>> draw_ports(const std::vector<HostValue>& ports,
                                               std::int64_t bins)
    {
        SaTest::HostNoise noise(7ull);
        std::vector<std::vector<float>> values;
        for (const HostValue& port : ports)
        {
            values.emplace_back();
            for (std::int64_t at = 0; at < port.elements; ++at)
            {
                const double drawn = noise.next(2.0);
                values.back().push_back(
                    static_cast<float>(bins == 1 ? 0.25 + std::fabs(drawn) : drawn));
            }
        }
        return values;
    }

    /** @brief Holds a device assignment bound to tensors of its own. */
    struct BoundCase
    {
        /** @brief Builds the assignment of @p head and draws its ports. */
        void prepare(ExecutionBackend& backend, const HeadCase& head)
        {
            SA_ASSERT_OK_AND_ASSIGN(const FreeObjective objective, make_objective(head));
            SA_ASSERT_OK_AND_ASSIGN(host, FreeHostAssignment::make(objective));
            SA_ASSERT_OK_AND_ASSIGN(device, FreeDeviceAssignment::make(objective));
            port_values = draw_ports(device->ports(), head.bins);

            allocate(backend, device->ports(), ports);
            allocate(backend, device->leaves(), leaves);
            write_ports();
            std::vector<const SushiBLAS::Tensor*> read;
            for (const SushiBLAS::Tensor& port : ports)
                read.push_back(&port);
            std::vector<SushiBLAS::Tensor*> written;
            for (SushiBLAS::Tensor& leaf : leaves)
                written.push_back(&leaf);
            SA_EXPECT_OK(device->bind(
                backend,
                SushiRuntime::span<const SushiBLAS::Tensor* const>(read.data(), read.size()),
                SushiRuntime::span<SushiBLAS::Tensor* const>(written.data(), written.size())));
        }

        /** @brief Allocates one tensor per entry of @p values. */
        static void allocate(ExecutionBackend& backend, const std::vector<HostValue>& values,
                             std::vector<SushiBLAS::Tensor>& tensors)
        {
            for (const HostValue& value : values)
            {
                SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor tensor,
                                        allocate_tensor(backend.engine(), Shape{value.elements}));
                tensors.push_back(std::move(tensor));
            }
        }

        /** @brief Copies port_values to the ports. */
        void write_ports()
        {
            for (std::size_t port = 0; port < ports.size(); ++port)
                SA_EXPECT_OK(write_elements(ports[port], port_values[port]));
        }

        /** @brief Assigns @p truth both ways and expects every leaf to match. */
        void expect_the_leaves_of_the_host(const GroundTruthBatch& truth)
        {
            std::vector<SushiRuntime::span<const float>> views;
            for (const std::vector<float>& values : port_values)
                views.emplace_back(values.data(), values.size());
            SA_EXPECT_OK(host->assign(views, truth));
            SA_EXPECT_OK(device->assign(truth));

            std::map<std::string, double> largest;
            for (std::size_t leaf = 0; leaf < leaves.size(); ++leaf)
            {
                std::vector<float> want(static_cast<std::size_t>(leaves[leaf].num_elements));
                SA_EXPECT_OK(host->write_leaf(leaf, want));
                SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> got,
                                        read_elements<float>(leaves[leaf]));
                const std::string& name = host->leaves()[leaf].name;
                expect_close(got, want, name);
                double& kind = largest[name.substr(0, name.rfind('.'))];
                kind = std::max(kind, largest_of(want));
            }

            for (const auto& [kind, value] : largest)
                EXPECT_GT(value, 0.0) << kind << " would accept leaves of zeros";
        }

        /** @brief Returns the largest magnitude in @p values. */
        static double largest_of(const std::vector<float>& values)
        {
            double largest = 0.0;
            for (const float value : values)
                largest = std::max(largest, std::fabs(static_cast<double>(value)));
            return largest;
        }

        /** @brief Expects @p got to be @p want within the tolerance of its largest value. */
        static void expect_close(const std::vector<float>& got, const std::vector<float>& want,
                                 const std::string& name)
        {
            const double bound = K_TOLERANCE * largest_of(want);
            for (std::size_t at = 0; at < want.size(); ++at)
                ASSERT_NEAR(got[at], want[at], bound) << name << " at " << at;
        }

        std::unique_ptr<FreeHostAssignment> host;     /**< The reference. */
        std::unique_ptr<FreeDeviceAssignment> device; /**< The assignment under test. */
        std::vector<std::vector<float>> port_values;  /**< What both read. */
        std::vector<SushiBLAS::Tensor> ports;         /**< What the kernels read. */
        std::vector<SushiBLAS::Tensor> leaves;        /**< What the kernels write. */
    };

    /** @brief Lists the heads: each adds one thing the first one lacks. */
    const std::array<HeadCase, 4> K_HEADS = {{
        {"Distribution", 4, false, 0.0f, false},
        {"OneToOneCopy", 4, true, 0.0f, false},
        {"PlainDistances", 1, false, 1.0f, false},
        {"ImageWeights", 4, false, 0.0f, true},
    }};
} // namespace

/** @brief Tests that the kernels write what the host stage writes, run as host loops. */
TEST_P(Small_FreeDeviceAssignment, FillsTheLeavesOfTheHostStage)
{
    BoundCase bound;
    bound.prepare(backend(), GetParam());

    bound.expect_the_leaves_of_the_host(make_truth(6, GetParam().weighs_images));
}

INSTANTIATE_TEST_SUITE_P(, Small_FreeDeviceAssignment, ::testing::ValuesIn(K_HEADS),
                         [](const ::testing::TestParamInfo<HeadCase>& info)
                         { return info.param.name; });

/** @brief Tests that the kernels write what the host stage writes, run on the device. */
TEST_P(Medium_FreeDeviceAssignment, FillsTheLeavesOfTheHostStage)
{
    BoundCase bound;
    bound.prepare(backend(), GetParam());

    bound.expect_the_leaves_of_the_host(make_truth(6, GetParam().weighs_images));
}

INSTANTIATE_TEST_SUITE_P(, Medium_FreeDeviceAssignment, ::testing::ValuesIn(K_HEADS),
                         [](const ::testing::TestParamInfo<HeadCase>& info)
                         { return info.param.name; });

/** @brief Tests a truth of more boxes than the recording of the one before it has slots for. */
TEST(Small_FreeDeviceAssignmentRuns, ALargerTruthIsAssignedAfterASmallerOne)
{
    HostExecutionBackend backend;
    BoundCase bound;
    bound.prepare(backend, K_HEADS[0]);

    bound.expect_the_leaves_of_the_host(make_truth(6, false));
    bound.expect_the_leaves_of_the_host(make_truth(K_MANY_BOXES, false));
}

/** @brief Tests that a port with a NaN is refused by name, and the next finite one is not. */
TEST(Small_FreeDeviceAssignmentRuns, AValueThatIsNotFiniteIsNamed)
{
    HostExecutionBackend backend;
    BoundCase bound;
    bound.prepare(backend, K_HEADS[0]);
    const GroundTruthBatch truth = make_truth(6, false);

    const float kept = bound.port_values[3][5];
    bound.port_values[3][5] = std::numeric_limits<float>::quiet_NaN();
    bound.write_ports();
    SA_EXPECT_FAILURE(bound.device->assign(truth), StatusCode::InvalidDescription,
                      "level 1 score 5 is nan");

    bound.port_values[3][5] = kept;
    bound.write_ports();
    SA_EXPECT_OK(bound.device->assign(truth));
}

/** @brief Tests that bind() refuses another number of ports than ports() lists. */
TEST(Small_FreeDeviceAssignmentRuns, BindRefusesAnotherPortCount)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const FreeObjective objective, make_objective(K_HEADS[0]));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<FreeDeviceAssignment> device,
                            FreeDeviceAssignment::make(objective));

    SA_EXPECT_FAILURE(device->bind(backend, {}, {}), StatusCode::InvalidDescription, "6 ports");
}
