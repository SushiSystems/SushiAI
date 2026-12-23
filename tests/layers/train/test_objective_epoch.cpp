/**************************************************************************/
/* test_objective_epoch.cpp                                               */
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
 * @file test_objective_epoch.cpp
 * @brief Tests the epoch hand-over to an objective and through a sum.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/objective_epoch.hpp>
#include <SushiAI/train/sum_objective.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief An objective that records the epoch it was last told. */
    class Recording final : public Train::Objective,
                            public Data::EpochAware,
                            public Train::BatchFed
    {
        public:
            explicit Recording(std::int64_t& seen) noexcept : seen_(&seen)
            {

            }

            void declare(const Graph::GraphBuilder&, Train::ObjectiveLeaves&) const override
            {

            }

            Result<Train::LossTrace> loss(const Graph::GraphBuilder&, const Graph::Graph&,
                                          const NN::ModelOutputs&,
                                          const Train::ObjectiveLeaves&) const override
            {
                return Train::LossTrace();
            }

            Status feed(const Data::Batch&, const Train::ObjectiveLeaves&,
                        Graph::TensorPool&) const override
            {
                return Status();
            }

            std::string_view name() const noexcept override { return "recording"; }

            void begin_epoch(std::int64_t epoch) const noexcept override { *seen_ = epoch; }

        private:
            std::int64_t* seen_;
    };
} // namespace

/** @brief Tests that a sum passes the epoch on to each of its terms. */
TEST(Small_ObjectiveEpoch, ASumPassesTheEpochToItsTerms)
{
    std::int64_t first = -1;
    std::int64_t second = -1;
    std::vector<Train::SumTerm> terms;
    terms.push_back(Train::SumTerm{std::make_unique<Recording>(first), 1.0});
    terms.push_back(Train::SumTerm{std::make_unique<Recording>(second), 1.0});
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::SumObjective> sum,
                            Train::SumObjective::make(std::move(terms)));

    Train::begin_objective_epoch(*sum, 7);

    EXPECT_EQ(first, 7);
    EXPECT_EQ(second, 7);
}
