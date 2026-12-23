/**************************************************************************/
/* test_row_loss_source.cpp                                               */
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
 * @file test_row_loss_source.cpp
 * @brief Tests that the row losses of each row loss source average to its objective's loss.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/class_loss_objective.hpp>
#include <SushiAI/train/class_terms.hpp>
#include <SushiAI/train/class_vector.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/ohem_objective.hpp>
#include <SushiAI/train/row_mask.hpp>
#include <SushiAI/train/single_label_targets.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples and classes of every case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Logits whose two rows have different losses. */
    const std::vector<double> K_LOGITS{0.7, -1.3, 2.1, -0.4, 1.6, -2.2};

    /** @brief The rounded operations of a loss and of the bisected mean of its rows. */
    constexpr std::size_t K_OPERATIONS = 256;

    /** @brief Builds one instance of the objective a case checks. */
    using Make = std::function<Result<std::unique_ptr<Train::Objective>>()>;

    /** @brief Returns a float64 cross entropy with @p selection and @p weights. */
    Result<std::unique_ptr<Train::Objective>> cross_entropy(Train::ObjectiveSelection selection,
                                                            Train::ClassVector weights)
    {
        return std::unique_ptr<Train::Objective>(std::make_unique<Train::CrossEntropyObjective>(
            K_ROWS, K_CLASSES, DType::Float64, std::move(selection), std::move(weights)));
    }

    /** @brief Returns a float64 class loss of the terms @p terms. */
    Result<std::unique_ptr<Train::Objective>> class_loss(
        Result<std::unique_ptr<const Train::ClassTerms>> terms)
    {
        Train::ClassLossParts parts;
        SA_TRY_ASSIGN(parts.terms, std::move(terms));
        SA_TRY_ASSIGN(parts.targets, Train::make_single_label_targets());
        SA_TRY_ASSIGN(std::unique_ptr<Train::ClassLossObjective> built,
                      Train::ClassLossObjective::make("probed", K_ROWS, K_CLASSES,
                                                      std::move(parts), {}, DType::Float64));

        return std::unique_ptr<Train::Objective>(std::move(built));
    }

    class Medium_RowLossSource : public SaTest::EngineTest
    {
        protected:
            /** @brief Expects the mean of every row of @p make's loss to be that loss. */
            void expect_rows_average_to_loss(const Make& make)
            {
                SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::Objective> whole, make());
                SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Train::Objective> mined, make());
                SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::OhemObjective> rows,
                                        Train::OhemObjective::make(std::move(mined), 1.0));
                Data::Batch batch;
                ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
                    backend(), batch, Data::K_ROLE_LABELS, Shape{K_ROWS}, DType::Int32,
                    {2.0, 0.0})));
                ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
                    backend(), batch, Data::K_ROLE_TYPE_MASK, Shape{K_ROWS}, DType::Float32,
                    {0.0, 1.0})));
                SaTest::ClassLossProbe stated(backend(), *whole, Shape{K_ROWS, K_CLASSES}, batch);
                SaTest::ClassLossProbe mean(backend(), *rows, Shape{K_ROWS, K_CLASSES}, batch);

                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                    mean.value(K_LOGITS), stated.value(K_LOGITS), K_OPERATIONS)));
            }
    };
} // namespace

/** @brief Tests the rows of a cross entropy with class weights. */
TEST_F(Medium_RowLossSource, CrossEntropyRowsAverageToItsLoss)
{
    expect_rows_average_to_loss([] {
        return cross_entropy({}, SaTest::require_value(Train::ClassVector::make({1.0, 2.0, 4.0})));
    });
}

/** @brief Tests that a row the type mask drops takes no part in the mean. */
TEST_F(Medium_RowLossSource, MaskedRowsAreLeftOutOfTheMean)
{
    expect_rows_average_to_loss([] {
        Train::ObjectiveSelection selection;
        selection.mask = SaTest::require_value(Train::RowMask::make(1, 0));
        return cross_entropy(std::move(selection), {});
    });
}

/** @brief Tests the rows of a focal loss, whose terms are summed per class. */
TEST_F(Medium_RowLossSource, ClassLossRowsAverageToItsLoss)
{
    expect_rows_average_to_loss(
        [] { return class_loss(Train::make_softmax_focal_terms(2.0)); });
}

/** @brief Tests the rows of a binary loss, whose terms are averaged over the classes. */
TEST_F(Medium_RowLossSource, AveragedClassRowsAverageToItsLoss)
{
    expect_rows_average_to_loss([] { return class_loss(Train::make_logistic_terms()); });
}
