/**************************************************************************/
/* test_class_loss_objective.cpp                                          */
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
 * @file test_class_loss_objective.cpp
 * @brief Tests the values and gradients of ClassLossObjective for every shipped loss.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/class_loss_objective.hpp>
#include <SushiAI/train/row_mask.hpp>
#include <SushiAI/train/single_label_targets.hpp>
#include <SushiAI/train/sum_objective.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /**
     * @brief The rounded operations on the longest path to a loss: the exponentials, sum and
     *        logarithm of a row's softmax, the terms' products and powers and the sum of the six
     *        elements.
     */
    constexpr std::size_t K_LOSS_OPERATIONS = 32;

    /** @brief The samples and classes of every case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Logits away from 0, where the logistic terms have their kink. */
    const std::vector<double> K_LOGITS{0.7, -1.3, 2.1, -0.4, 1.6, -2.2};

    /** @brief The labels of the single-label cases. */
    const std::vector<double> K_LABELS{2.0, 0.0};

    /** @brief The targets the labels give as one-hot rows. */
    const std::vector<double> K_ONE_HOT{0.0, 0.0, 1.0, 1.0, 0.0, 0.0};

    /** @brief The shares a blended batch states. */
    const std::vector<double> K_SOFT{0.25, 0.0, 0.75, 0.5, 0.5, 0.0};

    /** @brief The quality of each class of the varifocal case. */
    const std::vector<double> K_QUALITY{0.0, 0.0, 0.875, 0.625, 0.0, 0.0};

    /** @brief Returns log softmax of the row @p row of K_LOGITS at column @p column. */
    double log_share(std::size_t row, std::size_t column)
    {
        double total = 0.0;
        for (std::size_t other = 0; other < K_CLASSES; ++other)
            total += std::exp(K_LOGITS[row * K_CLASSES + other]);

        return K_LOGITS[row * K_CLASSES + column] - std::log(total);
    }

    /** @brief Returns the sigmoid cross entropy of logit @p x against @p t. */
    double logistic(double x, double t)
    {
        return std::max(x, 0.0) - x * t + std::log1p(std::exp(-std::fabs(x)));
    }

    /** @brief Returns the logistic function of @p x. */
    double sigmoid(double x)
    {
        return 1.0 / (1.0 + std::exp(-x));
    }

    /** @brief Returns @p term of every element summed, divided by @p divisor. */
    double reduced(const std::function<double(std::size_t, std::size_t)>& term, double divisor)
    {
        double total = 0.0;
        for (std::size_t row = 0; row < K_ROWS; ++row)
        {
            for (std::size_t column = 0; column < K_CLASSES; ++column)
                total += term(row, column);
        }

        return total / divisor;
    }

    /** @brief Returns the value at (@p row, @p column) of a [K_ROWS, K_CLASSES] list. */
    double at(const std::vector<double>& values, std::size_t row, std::size_t column)
    {
        return values[row * K_CLASSES + column];
    }

    /** @brief Names one loss, what it reads and the value it must give. */
    struct LossCase
    {
        std::string name;                  /**< The case's name. */
        std::function<Result<std::unique_ptr<const Train::ClassTerms>>()> terms;
        std::string role;                  /**< The role the batch holds beside the labels. */
        std::vector<double> role_values;   /**< Its values; empty for the labels alone. */
        double expected = 0.0;             /**< The loss at K_LOGITS. */
    };

    /** @brief Returns every shipped loss with its value computed here. */
    std::vector<LossCase> loss_cases()
    {
        const double rows = static_cast<double>(K_ROWS);
        const double elements = static_cast<double>(K_ROWS * K_CLASSES);

        std::vector<LossCase> cases;
        cases.push_back(LossCase{
            "SoftBinaryCrossEntropy", [] { return Train::make_logistic_terms(); },
            std::string(Data::K_ROLE_SOFT_LABELS), K_SOFT,
            reduced([](std::size_t r, std::size_t c)
            {
                return logistic(at(K_LOGITS, r, c), at(K_SOFT, r, c));
            }, elements)});
        cases.push_back(LossCase{
            "SigmoidFocal", [] { return Train::make_sigmoid_focal_terms(2.0, 0.25); },
            std::string(Data::K_ROLE_SOFT_LABELS), K_SOFT,
            reduced([](std::size_t r, std::size_t c)
            {
                const double x = at(K_LOGITS, r, c);
                const double y = at(K_SOFT, r, c);
                const double p = sigmoid(x);
                const double miss = y + p - 2.0 * y * p;
                return (0.25 * y + 0.75 * (1.0 - y)) * miss * miss * logistic(x, y);
            }, elements)});
        cases.push_back(LossCase{
            "SoftmaxFocal", [] { return Train::make_softmax_focal_terms(2.0); }, "", {},
            reduced([](std::size_t r, std::size_t c)
            {
                const double p = std::exp(log_share(r, c));
                return -at(K_ONE_HOT, r, c) * (1.0 - p) * (1.0 - p) * log_share(r, c);
            }, rows)});
        cases.push_back(LossCase{
            "CrossEntropy", [] { return Train::make_cross_entropy_terms(); }, "", {},
            reduced([](std::size_t r, std::size_t c)
            {
                return -at(K_ONE_HOT, r, c) * log_share(r, c);
            }, rows)});
        cases.push_back(LossCase{
            "SymmetricCrossEntropy",
            [] { return Train::make_symmetric_cross_entropy_terms(0.1, 1.0, -4.0); },
            std::string(Data::K_ROLE_SOFT_LABELS), K_SOFT,
            reduced([](std::size_t r, std::size_t c)
            {
                const double y = at(K_SOFT, r, c);
                const double log_y = std::log(std::max(y, std::exp(-4.0)));
                return -0.1 * y * log_share(r, c) - std::exp(log_share(r, c)) * log_y;
            }, rows)});
        cases.push_back(LossCase{
            "GeneralizedCrossEntropy",
            [] { return Train::make_generalized_cross_entropy_terms(0.7); }, "", {},
            reduced([](std::size_t r, std::size_t c)
            {
                const double p = std::exp(log_share(r, c));
                return at(K_ONE_HOT, r, c) * (1.0 - std::pow(p, 0.7)) / 0.7;
            }, rows)});

        return cases;
    }

    /** @brief Builds an objective of one loss case over the float64 probe. */
    class Medium_ClassLoss : public SaTest::EngineTest,
                             public ::testing::WithParamInterface<LossCase>
    {
        protected:
            /** @brief Returns the objective of @p parts over float64 logits. */
            Result<std::unique_ptr<Train::ClassLossObjective>> objective_of(
                Train::ClassLossParts parts, Train::ObjectiveSelection selection = {})
            {
                return Train::ClassLossObjective::make("probed", K_ROWS, K_CLASSES,
                                                       std::move(parts), std::move(selection),
                                                       DType::Float64);
            }

            /** @brief Returns the parts of @p terms over single-label targets. */
            Train::ClassLossParts parts_of(
                Result<std::unique_ptr<const Train::ClassTerms>> terms)
            {
                Train::ClassLossParts parts;
                parts.terms = SaTest::require_value(std::move(terms));
                parts.targets = SaTest::require_value(Train::make_single_label_targets());
                return parts;
            }

            /** @brief Returns a batch of K_LABELS and, when named, @p values under @p role. */
            Data::Batch batch_of(const std::string& role, const std::vector<double>& values)
            {
                Data::Batch batch;
                SA_EXPECT_OK(SaTest::add_target(backend(), batch, Data::K_ROLE_LABELS,
                                                Shape{K_ROWS}, DType::Int32, K_LABELS));
                if (!role.empty())
                {
                    SA_EXPECT_OK(SaTest::add_target(backend(), batch, role,
                                                    Shape{K_ROWS, K_CLASSES}, DType::Float32,
                                                    values));
                }

                return batch;
            }

            /** @brief Expects the loss of @p probe at K_LOGITS to be @p expected. */
            static void expect_loss(SaTest::ClassLossProbe& probe, double expected)
            {
                const double value = probe.value(K_LOGITS);
                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                    value, expected, K_LOSS_OPERATIONS)));
            }
    };
} // namespace

/** @brief Tests that every shipped loss gives the value of its formula and its gradient. */
TEST_P(Medium_ClassLoss, GivesItsFormulaAndItsGradient)
{
    const LossCase& row = GetParam();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::ClassLossObjective> objective,
                            objective_of(parts_of(row.terms())));
    const Data::Batch batch = batch_of(row.role, row.role_values);

    SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES}, batch);

    expect_loss(probe, row.expected);
    probe.expect_gradient_matches(K_LOGITS);
}

INSTANTIATE_TEST_SUITE_P(EveryLoss, Medium_ClassLoss, ::testing::ValuesIn(loss_cases()),
                         [](const ::testing::TestParamInfo<LossCase>& info)
                         {
                             return info.param.name;
                         });

/** @brief Tests that varifocal weighs positives by their quality and negatives by their score. */
TEST_F(Medium_ClassLoss, VarifocalReadsTheQualityTargets)
{
    Train::ClassLossParts parts;
    parts.terms = SaTest::require_value(Train::make_varifocal_terms(0.75, 2.0));
    parts.targets = SaTest::require_value(Train::make_quality_targets());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::ClassLossObjective> objective,
                            objective_of(std::move(parts)));
    Data::Batch batch;
    ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
        backend(), batch, Data::K_ROLE_QUALITY_TARGETS, Shape{K_ROWS, K_CLASSES},
        DType::Float32, K_QUALITY)));
    const double expected = reduced([](std::size_t r, std::size_t c)
    {
        const double x = at(K_LOGITS, r, c);
        const double q = at(K_QUALITY, r, c);
        const double p = sigmoid(x);
        const double weight = q > 0.0 ? q : 0.75 * p * p;
        return weight * logistic(x, q);
    }, static_cast<double>(K_ROWS * K_CLASSES));

    SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES}, batch);

    expect_loss(probe, expected);
    probe.expect_gradient_matches(K_LOGITS);
}

/** @brief Tests that class weights scale their class and logit offsets shift their logit. */
TEST_F(Medium_ClassLoss, ClassWeightsAndLogitOffsetsActOnTheirClass)
{
    const std::vector<double> weights{2.0, 1.0, 0.5};
    const std::vector<double> offsets{std::log(0.5), std::log(0.25), std::log(0.25)};
    Train::ClassLossParts parts = parts_of(Train::make_cross_entropy_terms());
    parts.class_weights = SaTest::require_value(Train::ClassVector::make(weights));
    parts.logit_offsets = SaTest::require_value(Train::ClassVector::make(offsets));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::ClassLossObjective> objective,
                            objective_of(std::move(parts)));

    SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES},
                                 batch_of("", {}));

    double expected = 0.0;
    for (std::size_t row = 0; row < K_ROWS; ++row)
    {
        const std::size_t label = static_cast<std::size_t>(K_LABELS[row]);
        double total = 0.0;
        for (std::size_t c = 0; c < K_CLASSES; ++c)
            total += std::exp(at(K_LOGITS, row, c) + offsets[c]);
        expected -= weights[label] * (at(K_LOGITS, row, label) + offsets[label]
                                      - std::log(total));
    }
    expect_loss(probe, expected / static_cast<double>(K_ROWS));
    probe.expect_gradient_matches(K_LOGITS);
}

/** @brief Tests that the sample weight of each row scales its loss. */
TEST_F(Medium_ClassLoss, ASampleWeightScalesItsRow)
{
    Train::ObjectiveSelection selection;
    selection.mask = Train::RowMask().with_sample_weight();
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::ClassLossObjective> objective,
        objective_of(parts_of(Train::make_cross_entropy_terms()), std::move(selection)));
    Data::Batch batch = batch_of("", {});
    ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
        backend(), batch, Data::K_ROLE_SAMPLE_WEIGHT, Shape{K_ROWS}, DType::Float32,
        {3.0, 0.5})));

    SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES}, batch);

    expect_loss(probe, (-3.0 * log_share(0, 2) - 0.5 * log_share(1, 0)) / 2.0);
    probe.expect_gradient_matches(K_LOGITS);
}

/** @brief Tests that a sum adds two class losses, each with its own leaves. */
TEST_F(Medium_ClassLoss, ASumAddsTwoClassLosses)
{
    std::vector<Train::SumTerm> terms(2);
    terms[0].objective = SaTest::require_value(
        objective_of(parts_of(Train::make_cross_entropy_terms())));
    terms[1].objective = SaTest::require_value(
        objective_of(parts_of(Train::make_softmax_focal_terms(0.0))));
    terms[1].weight = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::SumObjective> sum,
                            Train::SumObjective::make(std::move(terms)));

    SaTest::ClassLossProbe probe(backend(), *sum, Shape{K_ROWS, K_CLASSES}, batch_of("", {}));

    expect_loss(probe, -1.5 * (log_share(0, 2) + log_share(1, 0)) / 2.0);
    probe.expect_gradient_matches(K_LOGITS);
}
