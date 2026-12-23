/**************************************************************************/
/* class_loss_probe.hpp                                                   */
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
 * @file class_loss_probe.hpp
 * @brief Declares a compiled loss of an objective over float64 logits, for value and gradient
 *        checks, and builds the batches it reads.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/autograd/gradcheck.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective.hpp>

namespace SushiAI::Test
{
    /** @brief Appends a target of @p role holding @p values to @p batch. */
    inline Status add_target(ExecutionBackend& backend, Data::Batch& batch,
                             std::string_view role, const Shape& shape, DType dtype,
                             const std::vector<double>& values)
    {
        Data::BatchTarget target;
        target.role = std::string(role);
        SA_TRY_ASSIGN(target.values, allocate_tensor(backend.engine(), shape, dtype,
                                                     TensorAccess::Host));
        write_tensor(target.values, values);
        batch.targets.push_back(std::move(target));

        return Status();
    }

    /** @brief Holds the compiled loss of one objective over [N, C] logits and its gradient. */
    class ClassLossProbe
    {
        public:
            /** @brief Compiles the loss of @p objective and feeds it @p batch. */
            ClassLossProbe(ExecutionBackend& backend, const Train::Objective& objective,
                           Shape shape, const Data::Batch& batch,
                           DType logits_dtype = DType::Float64)
                : pool_(backend.engine())
            {
                SA_EXPECT_OK(build(backend, objective, shape, batch, logits_dtype));
            }

            ClassLossProbe(const ClassLossProbe&) = delete;
            ClassLossProbe& operator=(const ClassLossProbe&) = delete;

            /** @brief Feeds @p objective's leaves again, as the next step would, uncompiled. */
            [[nodiscard]] Status feed(const Train::Objective& objective, const Data::Batch& batch)
            {
                return objective.feed(batch, leaves_, pool_);
            }

            /** @brief Returns whether the step compiled. */
            [[nodiscard]] bool compiled() const noexcept { return step_ != nullptr; }

            /** @brief Returns the loss at @p logits, or 0 when the step did not compile. */
            double value(SushiRuntime::span<const double> logits)
            {
                if (!run(logits))
                    return 0.0;

                return read_tensor(pool_.tensor(loss_))[0];
            }

            /** @brief Writes the gradient of the loss at @p logits into @p out. */
            void grad(SushiRuntime::span<const double> logits, SushiRuntime::span<double> out)
            {
                if (!run(logits))
                    return;

                const std::vector<double> values = read_tensor(pool_.tensor(gradient_));
                ASSERT_EQ(values.size(), out.size());
                std::copy(values.begin(), values.end(), out.begin());
            }

            /** @brief Expects the gradient at @p logits to match central differences. */
            void expect_gradient_matches(std::vector<double> logits)
            {
                ASSERT_TRUE(compiled());
                const Autograd::GradCheckResult result = Autograd::check_full_jacobian(
                    [this](SushiRuntime::span<const double> point) { return value(point); },
                    [this](SushiRuntime::span<const double> point,
                           SushiRuntime::span<double> out) { grad(point, out); },
                    logits);

                EXPECT_TRUE(result.passed) << result.to_string();
            }

        private:
            /** @brief Declares, traces, differentiates, binds and compiles the loss. */
            Status build(ExecutionBackend& backend, const Train::Objective& objective,
                         Shape shape, const Data::Batch& batch, DType logits_dtype)
            {
                const Graph::GraphBuilder builder(graph_);
                logits_ = builder.parameter(shape, "logits", logits_dtype);

                objective.declare(builder, leaves_);
                NN::ModelOutputs outputs;
                SA_TRY(outputs.add("logits", logits_));
                SA_TRY_ASSIGN(const Train::LossTrace trace,
                              objective.loss(builder, graph_, outputs, leaves_));
                loss_ = trace.loss();

                const std::vector<Graph::ValueID> wrt{logits_};
                SA_TRY_ASSIGN(const std::vector<Graph::ValueID> gradients,
                              Autograd::differentiate(graph_, loss_,
                                                      SushiRuntime::span<const Graph::ValueID>(
                                                          wrt.data(), wrt.size())));
                gradient_ = gradients.at(0);

                SA_TRY(pool_.materialise_leaves(graph_));
                SA_TRY(objective.feed(batch, leaves_, pool_));
                SA_TRY_ASSIGN(step_, Graph::CompiledStep::compile(backend, graph_, pool_));

                return Status();
            }

            /** @brief Writes @p logits and runs the step; false when there is none. */
            bool run(SushiRuntime::span<const double> logits)
            {
                if (!compiled())
                    return false;

                write_tensor(pool_.tensor(logits_), logits);
                SA_EXPECT_OK(step_->run());

                return true;
            }

            Graph::Graph graph_;
            Graph::TensorPool pool_;
            Train::ObjectiveLeaves leaves_;
            std::unique_ptr<Graph::CompiledStep> step_;
            Graph::ValueID logits_ = Graph::K_NO_VALUE;
            Graph::ValueID loss_ = Graph::K_NO_VALUE;
            Graph::ValueID gradient_ = Graph::K_NO_VALUE;
    };
} // namespace SushiAI::Test
