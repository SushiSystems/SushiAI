/**************************************************************************/
/* test_hard_mining.cpp                                                   */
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
 * @file test_hard_mining.cpp
 * @brief Tests the mean over the hardest rows and its gradient.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/batch_fed.hpp>
#include <SushiAI/train/ohem_objective.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The rows of every case. */
    constexpr std::int64_t K_ROWS = 6;

    /** @brief The rounded operations behind one mean over a few rows. */
    constexpr std::size_t K_OPERATIONS = 16;

    /** @brief An objective whose row losses are its [rows, 1] output and weights it states. */
    class GivenRows final : public Train::Objective,
                            public Train::RowLossSource,
                            public Train::BatchFed
    {
        public:
            explicit GivenRows(std::vector<double> weights) : weights_(std::move(weights))
            {

            }

            void declare(const Graph::GraphBuilder& builder,
                         Train::ObjectiveLeaves& leaves) const override
            {
                leaves.add("given_weights",
                           builder.input(Shape{K_ROWS}, "given_weights", DType::Float64));
            }

            Result<Train::LossTrace> loss(const Graph::GraphBuilder&, const Graph::Graph&,
                                          const NN::ModelOutputs&,
                                          const Train::ObjectiveLeaves&) const override
            {
                return Train::LossTrace();
            }

            Result<Train::RowLosses> row_losses(
                const Graph::GraphBuilder& builder, const Graph::Graph&,
                const NN::ModelOutputs& outputs,
                const Train::ObjectiveLeaves& leaves) const override
            {
                Train::RowLosses rows;
                SA_TRY_ASSIGN(const Graph::ValueID logits, outputs.at("logits"));
                SA_TRY_ASSIGN(rows.values, builder.reshape(logits, Shape{K_ROWS}));
                rows.weights = leaves.at("given_weights");

                return rows;
            }

            Status feed(const Data::Batch&, const Train::ObjectiveLeaves& leaves,
                        Graph::TensorPool& pool) const override
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const leaf,
                              Train::find_leaf_tensor(leaves, "given_weights", pool));
                SaTest::write_tensor(*leaf, weights_);

                return Status();
            }

            std::string_view name() const noexcept override { return "given_rows"; }

        private:
            std::vector<double> weights_;
    };

    class Medium_HardMining : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Expects the mean over the hardest @p keep of @p losses to be @p expected,
             *        and checks its gradient when @p differentiate.
             */
            void expect_mined(const std::vector<double>& losses,
                              const std::vector<double>& weights, double keep, double expected,
                              bool differentiate)
            {
                SA_ASSERT_OK_AND_ASSIGN(
                    const std::unique_ptr<Train::OhemObjective> objective,
                    Train::OhemObjective::make(std::make_unique<GivenRows>(weights), keep));
                SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, 1},
                                             Data::Batch{});

                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                    probe.value(losses), expected, K_OPERATIONS)));
                if (differentiate)
                    probe.expect_gradient_matches(losses);
            }

            const std::vector<double> ones_ = std::vector<double>(K_ROWS, 1.0);
    };
} // namespace

/** @brief Tests that half of six rows keeps the three largest losses. */
TEST_F(Medium_HardMining, KeepsTheLargestHalf)
{
    expect_mined({1.0, 4.0, 2.0, 8.0, 3.0, 5.0}, ones_, 0.5, 17.0 / 3.0, true);
}

/** @brief Tests that keeping everything is the mean of all rows. */
TEST_F(Medium_HardMining, KeepingEveryRowIsTheirMean)
{
    expect_mined({1.0, 4.0, 2.0, 8.0, 3.0, 5.0}, ones_, 1.0, 23.0 / 6.0, true);
}

/** @brief Tests that rows tied with the last kept loss are all kept. */
TEST_F(Medium_HardMining, KeepsEveryTiedRow)
{
    expect_mined({5.0, 5.0, 1.0, 5.0, 1.0, 0.5}, ones_, 0.2, 5.0, false);
}

/** @brief Tests that a row of weight 0 is neither ranked nor averaged. */
TEST_F(Medium_HardMining, ARowOfNoWeightIsNotRanked)
{
    expect_mined({1.0, 9.0, 2.0, 8.0, 3.0, 5.0}, {1.0, 0.0, 1.0, 1.0, 1.0, 1.0}, 0.5,
                 16.0 / 3.0, true);
}

/** @brief Tests that a batch whose rows all weigh 0 has a loss of 0. */
TEST_F(Medium_HardMining, NoWeightedRowGivesZero)
{
    expect_mined({1.0, 4.0, 2.0, 8.0, 3.0, 5.0}, std::vector<double>(K_ROWS, 0.0), 0.5, 0.0,
                 false);
}
