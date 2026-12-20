/**************************************************************************/
/* test_validation_runner.cpp                                             */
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
 * @file test_validation_runner.cpp
 * @brief Tests ValidationRunner: the mean of the metrics over the batches of a dataset.
 * @author Mustafa Garip
 * @see tests/layers/train/test_validation_runner.md
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/validation_runner.hpp>

using namespace SushiAI;

// SaTest keeps SushiAI::Test reachable inside TEST_F; see tests/layers/train/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Samples per batch of the validation data. */
    constexpr std::int64_t K_BATCH = 4;

    /** @brief Batches of the validation data. */
    constexpr std::int64_t K_BATCHES = 2;

    /** @brief Features of one sample. */
    constexpr std::int64_t K_FEATURES = 5;

    /** @brief Classes of the problem. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Forwards to a dataset and changes how many batches it reports or whether it reads. */
    class AlteredDataset final : public Data::Dataset
    {
        public:
            /** @brief Wraps @p inner, which outlives the wrapper. */
            AlteredDataset(const Data::Dataset& inner, std::size_t batches, bool reads) noexcept
                : inner_(&inner), batches_(batches), reads_(reads)
            {

            }

            std::int64_t batch_size() const noexcept override { return inner_->batch_size(); }
            Shape sample_shape() const override { return inner_->sample_shape(); }
            const std::vector<Data::TargetDescription>& targets() const noexcept override
            {
                return inner_->targets();
            }
            std::size_t batch_count() const noexcept override { return batches_; }

            /** @brief Reads the batch of the wrapped dataset, or fails when told to. */
            Status read(std::size_t index, Data::Batch& batch) const override
            {
                if (!reads_)
                    return Status::from_message(StatusCode::InvalidFile, []()
                    {
                        return std::string("the dataset was told to fail");
                    });

                return inner_->read(index, batch);
            }

            Status read_rows(std::size_t index, Data::RowRange rows,
                             Data::Batch& batch) const override
            {
                return inner_->read_rows(index, rows, batch);
            }
            std::string_view name() const noexcept override { return "altered"; }

        private:
            const Data::Dataset* inner_; /**< The dataset read through. */
            std::size_t batches_;        /**< The batch count reported. */
            bool reads_;                 /**< Whether read() succeeds. */
    };

    /**
     * @brief Builds a linear classifier that predicts class 0 for every row, its evaluation
     *        step, and a synthetic dataset whose labels go round the classes.
     */
    class Medium_ValidationRunner : public SaTest::EngineTest
    {
        protected:
            /** @brief Builds every part; a refusal fails the test. */
            void SetUp() override
            {
                SaTest::EngineTest::SetUp();

                SA_ASSERT_OK_AND_ASSIGN(traced_,
                                        Train::build_evaluation_graph(
                                            model_, Shape{K_BATCH, K_FEATURES}, objective_));
                SA_ASSERT_OK_AND_ASSIGN(state_, NN::ModelState::create(*engine, model_));
                predict_class_zero();
                pool_ = std::make_unique<Graph::TensorPool>(*engine);
                SA_ASSERT_OK_AND_ASSIGN(
                    step_, Train::EvaluationStep::make(backend(), *traced_, *state_, *pool_));

                Data::SyntheticOptions options;
                options.batch_size = K_BATCH;
                options.batches = K_BATCHES;
                options.features = K_FEATURES;
                options.classes = K_CLASSES;
                SA_ASSERT_OK_AND_ASSIGN(dataset_,
                                        Data::SyntheticClassification::make(backend(), options));
            }

            /** @brief Zeroes the weight and sets the bias so that class 0 has the largest logit. */
            void predict_class_zero()
            {
                for (const NN::StateEntry& entry : state_->entries())
                {
                    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const tensor,
                                            state_->tensor(entry.state));
                    std::vector<double> values(
                        static_cast<std::size_t>(entry.shape.num_elements()), 0.0);
                    if (entry.shape == Shape{K_CLASSES})
                        values.front() = 1.0;

                    SaTest::write_tensor(*tensor, values);
                }
            }

            NN::Linear model_{K_FEATURES, K_CLASSES};                    /**< The classifier. */
            Train::CrossEntropyObjective objective_{K_BATCH, K_CLASSES}; /**< Measures accuracy. */
            std::optional<Train::TracedStep> traced_;                    /**< Its forward graph. */
            std::optional<NN::ModelState> state_;                        /**< Its weights. */
            std::unique_ptr<Graph::TensorPool> pool_;                    /**< The step's tensors. */
            std::unique_ptr<Train::EvaluationStep> step_;                /**< The compiled step. */
            std::unique_ptr<Data::SyntheticClassification> dataset_;     /**< The batches. */
    };
} // namespace

/**
 * @brief Tests that the accuracy is the mean over the batches of the rows whose label is the
 *        class the model predicts.
 */
TEST_F(Medium_ValidationRunner, TheAccuracyIsTheMeanOverTheBatches)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::ValidationRunner> runner,
        Train::ValidationRunner::make(*step_, *traced_, objective_, *dataset_));

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics measured, runner->run());

    EXPECT_DOUBLE_EQ(measured.value_or(Train::K_ACCURACY_METRIC, -1.0), 0.375);
}

/** @brief Tests that a second run measures what the first did. */
TEST_F(Medium_ValidationRunner, ASecondRunMeasuresTheSame)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::ValidationRunner> runner,
        Train::ValidationRunner::make(*step_, *traced_, objective_, *dataset_));
    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics first, runner->run());

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics second, runner->run());

    EXPECT_DOUBLE_EQ(second.value_or(Train::K_ACCURACY_METRIC, -1.0),
                     first.value_or(Train::K_ACCURACY_METRIC, -2.0));
}

/** @brief Tests that the runner reads only the batches the dataset reports. */
TEST_F(Medium_ValidationRunner, OnlyTheReportedBatchesAreMeasured)
{
    const AlteredDataset first_batch(*dataset_, 1, true);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::ValidationRunner> runner,
        Train::ValidationRunner::make(*step_, *traced_, objective_, first_batch));

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics measured, runner->run());

    EXPECT_DOUBLE_EQ(measured.value_or(Train::K_ACCURACY_METRIC, -1.0), 0.5);
}

/** @brief Tests that a dataset with no batch is refused by name. */
TEST_F(Medium_ValidationRunner, ADatasetWithNoBatchIsRefused)
{
    const AlteredDataset empty(*dataset_, 0, true);

    SA_EXPECT_FAILURE(Train::ValidationRunner::make(*step_, *traced_, objective_, empty),
                      StatusCode::InvalidDescription, "'altered'", "no batch");
}

/** @brief Tests that the failure of a read ends the run and is returned. */
TEST_F(Medium_ValidationRunner, TheFailureOfAReadIsReturned)
{
    const AlteredDataset failing(*dataset_, 2, false);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::ValidationRunner> runner,
        Train::ValidationRunner::make(*step_, *traced_, objective_, failing));

    SA_EXPECT_FAILURE(runner->run(), StatusCode::InvalidFile, "the dataset was told to fail");
}
