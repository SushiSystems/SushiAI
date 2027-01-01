/**************************************************************************/
/* steps.cpp                                                              */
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
 * @file steps.cpp
 * @brief Implements the parts of the step builders that do not depend on the model's type.
 * @author Mustafa Garip
 */

#include <SushiAI/train/steps.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/autograd/backward.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/cast_insertion.hpp>
#include <SushiAI/graph/batch_norm_fusion.hpp>
#include <SushiAI/graph/convolution_fusion.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/lowering.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/graph/norm_folding.hpp>
#include <SushiAI/graph/parameter_narrowing.hpp>
#include <SushiAI/graph/rematerialise.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/norm_fold.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/training_graph.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Labels the leaf of every extra input in the graph's diagnostics. */
            constexpr std::string_view K_EXTRA_INPUT_LABEL = "extra_input";

            /** @brief Views @p values as the span the passes read. */
            SushiRuntime::span<const Graph::ValueID> view_of(
                const std::vector<Graph::ValueID>& values) noexcept
            {
                return SushiRuntime::span<const Graph::ValueID>(values.data(), values.size());
            }

            /**
             * @brief Runs the cast pass, the fusion pass and, when asked, the rematerialisation
             *        of column matrices over @p graph.
             * @param observed The values the step reads by id; the caller's own are appended.
             * @return The failure of a pass, or OutOfMemory when @p observed cannot grow.
             */
            [[nodiscard]] Status run_passes(Graph::Graph& graph,
                                            std::vector<Graph::ValueID>& observed,
                                            const GraphOptions& options,
                                            Graph::CastReport& casts,
                                            Graph::FusionReport& fusion)
            {
                SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                [&]() -> Status
                {
                    observed.insert(observed.end(), options.fusion.observed.begin(),
                                    options.fusion.observed.end());
                    return Status();
                }));

                Graph::FusionOptions fusion_options = options.fusion;
                fusion_options.observed = view_of(observed);

                Graph::CastOptions cast_options;
                cast_options.policy = options.precision;
                cast_options.observed = fusion_options.observed;

                // The policy gives a fused convolution one type, which its parts would not share.
                if (fusion_options.enabled)
                    Graph::fuse_convolutions(graph, fusion_options.observed);

                // insert_casts() proves the layouts fuse() requires.
                SA_TRY_ASSIGN(casts, Graph::insert_casts(graph, cast_options));

                if (fusion_options.enabled)
                    Graph::fuse_batch_norms(graph, fusion_options.observed);

                fusion = Graph::fuse(graph, fusion_options);

                if (options.rematerialise)
                    Graph::rematerialise_im2col(graph);

                return Status();
            }

            /** @brief Appends the id of every entry of @p outputs to @p observed. */
            void append_outputs(const NN::ModelOutputs& outputs,
                                std::vector<Graph::ValueID>& observed)
            {
                for (const NN::ModelOutputs::Entry& entry : outputs.all())
                    observed.push_back(entry.second);
            }
        } // namespace

        Result<Shape> batch_shape(int64_t batch, const Shape& sample) noexcept
        {
            SA_FAIL_IF(batch <= 0, StatusCode::InvalidDescription,
                       "batch_shape: the batch is {}; it must be positive", batch);
            SA_FAIL_IF(sample.rank() >= K_MAX_RANK, StatusCode::InvalidDescription,
                       "batch_shape: a sample of rank {} leaves no extent for the batch; a "
                       "shape holds at most {}",
                       sample.rank(), K_MAX_RANK);

            std::array<int64_t, static_cast<std::size_t>(K_MAX_RANK)> extents{};
            extents[0] = batch;
            for (int32_t axis = 0; axis < sample.rank(); ++axis)
                extents[static_cast<std::size_t>(axis) + 1] = sample[axis];

            return Shape(SushiRuntime::span<const int64_t>(
                extents.data(), static_cast<std::size_t>(sample.rank()) + 1));
        }

        Status retain(const NN::BufferUpdateList& updates,
                      std::vector<Graph::ValueID>& observed,
                      std::vector<Graph::ValueID>& pinned) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                const SushiRuntime::span<const Graph::ValueID> sources = updates.sources();
                observed.insert(observed.end(), sources.begin(), sources.end());
                pinned.insert(pinned.end(), sources.begin(), sources.end());
                return Status();
            });
        }

        Status fill_host_tables(const NN::HostTableList& tables, Graph::TensorPool& pool) noexcept
        {
            for (const NN::HostTable& table : tables.tables())
            {
                const SushiBLAS::Tensor& leaf = pool.tensor(table.leaf);
                const bool is_single = leaf.dtype == DType::Float32;
                SA_FAIL_IF((!is_single && leaf.dtype != DType::Float64) ||
                               static_cast<std::size_t>(leaf.num_elements) != table.values.size(),
                           StatusCode::Incompatible,
                           "the leaf of a host table holds {} {} elements, but the table holds "
                           "{} values for a float32 or a float64 leaf",
                           leaf.num_elements, dtype_name(leaf.dtype), table.values.size());

                SA_TRY(write_reals(leaf, SushiRuntime::span<const double>(table.values.data(),
                                                                          table.values.size())));
            }

            return Status();
        }

        namespace Detail
        {
            Result<Graph::ValueID> declare_input(const Graph::GraphBuilder& builder,
                                                 const Shape& batch_shape, DType dtype)
            {
                return builder.input(batch_shape, "inputs", dtype);
            }

            Status declare_extra_inputs(const Graph::GraphBuilder& builder, std::int64_t rows,
                                        SushiRuntime::span<const NN::ExtraInput> extras,
                                        NN::InputLeafList& leaves)
            {
                for (const NN::ExtraInput& extra : extras)
                {
                    SA_FAIL_IF(extra.name == K_MODEL_INPUT_NAME, StatusCode::InvalidDescription,
                               "the extra input '{}' is named as the model input of every step "
                               "is", extra.name);

                    SA_TRY_ASSIGN(const Shape leaf_shape, Train::batch_shape(rows, extra.sample));
                    SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                    [&]() -> Status
                    {
                        // The graph keeps the label, so it is a literal that outlives it.
                        leaves.add(NN::InputLeaf{extra.name,
                                                 builder.input(leaf_shape, K_EXTRA_INPUT_LABEL,
                                                               extra.dtype)});
                        return Status();
                    }));
                }

                return Status();
            }

            namespace
            {
                /** @brief Returns whether @p id is @p leaf or a reshape of it. */
                [[nodiscard]] bool reads_leaf(const Graph::Graph& graph, Graph::ValueID id,
                                              Graph::ValueID leaf) noexcept
                {
                    while (id != leaf)
                    {
                        const Graph::NodeID producer = graph.value(id).producer;
                        if (producer == Graph::K_NO_NODE
                            || graph.node(producer).op != Ops::K_RESHAPE.id)
                            return false;

                        id = graph.node(producer).inputs[0];
                    }

                    return true;
                }

                /** @brief Returns the rows of the smallest table @p leaf indexes, or 0 for none. */
                [[nodiscard]] std::int64_t indexed_rows(const Graph::Graph& graph,
                                                        Graph::ValueID leaf) noexcept
                {
                    std::int64_t rows = 0;
                    for (const Graph::Node& node : graph.nodes())
                    {
                        if (node.op != Ops::K_GATHER_ROWS.id
                            || !reads_leaf(graph, node.inputs[1], leaf))
                            continue;

                        const std::int64_t held = graph.value(node.inputs[0]).shape[0];
                        rows = rows == 0 ? held : std::min(rows, held);
                    }

                    return rows;
                }
            } // namespace

            void require_extra_roles(TrainingGraph& built,
                                     SushiRuntime::span<const NN::ExtraInput> extras)
            {
                for (const NN::ExtraInput& extra : extras)
                {
                    Data::TargetDescription role{extra.name, extra.sample, extra.dtype, 0};
                    role.classes = indexed_rows(built.graph, built.extra_inputs.find(extra.name));
                    role.is_counted = role.classes == 0;
                    built.leaves.require(std::move(role));
                }
            }

            Result<NN::ModelOutputs> single_output(Graph::ValueID id)
            {
                NN::ModelOutputs outputs;
                SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                [&outputs, id]() -> Status
                {
                    return outputs.add(std::string(NN::K_SINGLE_PORT_NAME), id);
                }));

                return Result<NN::ModelOutputs>(std::move(outputs));
            }

            Status declare_objective(TrainingGraph& built, const Graph::GraphBuilder& builder,
                                     const Objective& objective)
            {
                objective.declare(builder, built.leaves);

                return Status();
            }

            Status add_loss(TrainingGraph& built, const Graph::GraphBuilder& builder,
                            const Objective& objective)
            {
                SA_TRY_ASSIGN(const LossTrace trace,
                              objective.loss(builder, built.graph, built.outputs, built.leaves));
                built.spec.loss = trace.loss();
                SA_TRY_ASSIGN(built.metric_values,
                              objective.declare_metric_values(builder, built.outputs, trace));

                if (built.leaves.has("targets"))
                {
                    built.spec.targets = built.leaves.at("targets");
                }

                // logits stays unset for a model that publishes more than one value.
                const std::vector<NN::ModelOutputs::Entry>& published = built.outputs.all();
                built.spec.logits =
                    published.size() == 1 ? published.front().second : Graph::K_NO_VALUE;

                return Status();
            }

            Status add_metric_values(TracedStep& step, const Graph::GraphBuilder& builder,
                                     const Objective& objective)
            {
                // An evaluation graph has no loss, so the objective is handed the empty trace.
                SA_TRY_ASSIGN(step.metric_values,
                              objective.declare_metric_values(builder, step.outputs,
                                                              LossTrace()));

                return Status();
            }

            Status differentiate_and_finish(TrainingGraph& built,
                                            const Graph::GraphBuilder& builder,
                                            const GraphOptions& options)
            {
                for (const ParameterBinding& parameter : built.parameters)
                {
                    SA_FAIL_IF(parameter.value == Graph::K_NO_VALUE,
                               StatusCode::InvalidDescription,
                               "build_training_graph: the parameter '{}' is declared and has "
                               "no leaf in the traced graph",
                               parameter.name);
                }

                std::vector<Graph::ValueID> wrt;
                SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                [&built, &wrt]() -> Status
                {
                    wrt.reserve(built.parameters.size());
                    for (const ParameterBinding& parameter : built.parameters)
                        wrt.push_back(parameter.value);
                    return Status();
                }));

                // The loss-scale leaf is declared before differentiation, which reads it.
                if (options.loss_scaling)
                {
                    built.loss_scale = builder.input(Shape{1}, "loss_scale", DType::Float32);
                }

                SA_TRY_ASSIGN(const std::vector<Graph::ValueID> gradients,
                              Autograd::differentiate(built.graph, built.spec.loss, view_of(wrt),
                                                      built.loss_scale));

                for (std::size_t i = 0; i < built.parameters.size(); ++i)
                    built.parameters[i].gradient = gradients[i];

                std::vector<Graph::ValueID> observed;
                SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                [&built, &observed]() -> Status
                {
                    observed.push_back(built.spec.inputs);
                    for (const NN::InputLeaf& leaf : built.extra_inputs.leaves())
                        observed.push_back(leaf.value);
                    if (built.spec.targets != Graph::K_NO_VALUE)
                        observed.push_back(built.spec.targets);
                    observed.push_back(built.spec.loss);
                    if (built.loss_scale != Graph::K_NO_VALUE)
                        observed.push_back(built.loss_scale);
                    append_outputs(built.outputs, observed);
                    append_outputs(built.metric_values, observed);

                    // The host reads the loss, the outputs and the metric values after the run.
                    built.pinned.push_back(built.spec.loss);
                    append_outputs(built.outputs, built.pinned);
                    append_outputs(built.metric_values, built.pinned);
                    return Status();
                }));
                SA_TRY(retain(built.updates, observed, built.pinned));

                return run_passes(built.graph, observed, options, built.casts, built.fusion);
            }

            Status finish_traced_step(TracedStep& step, const GraphOptions& options)
            {
                std::vector<Graph::ValueID> observed;
                SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                                [&step, &observed]() -> Status
                {
                    observed.push_back(step.input);
                    for (const NN::InputLeaf& leaf : step.extra_inputs.leaves())
                        observed.push_back(leaf.value);
                    append_outputs(step.outputs, observed);
                    append_outputs(step.metric_values, observed);

                    // A fed leaf is written by id, and a carried pair is read by id after the run.
                    for (const NN::FedLeaf& leaf : step.fed.leaves())
                        observed.push_back(leaf.value);

                    for (const NN::CarriedValue& carried : step.carried.values())
                    {
                        observed.push_back(carried.leaf);
                        observed.push_back(carried.next);
                    }

                    return Status();
                }));

                if (options.fold_batch_norms)
                {
                    // The trace folded the blocks; the pass folds the layers a model lists apart.
                    for (const NN::NormFold& fold : Graph::fold_batch_norms(step.graph,
                                                                            view_of(observed)))
                        step.folds.add(fold);
                }

                SA_TRY(run_passes(step.graph, observed, options, step.casts, step.fusion));
                if (options.narrow_parameters)
                    step.narrowed_parameters =
                        Graph::narrow_parameters(step.graph, view_of(observed));

                return Status();
            }

            Status adopt_plan(const Graph::Graph& graph, Graph::TensorPool& pool,
                              const Graph::PlanOptions& options,
                              const Graph::TensorPool* lender)
            {
                if (pool.has_plan())
                    return Status();

                const std::vector<Graph::ScratchRequest> scratch = Graph::scratch_of(graph);
                SA_TRY_ASSIGN(Graph::MemoryPlan plan,
                              Graph::MemoryPlan::build(
                                  graph, options,
                                  SushiRuntime::span<const Graph::ScratchRequest>(
                                      scratch.data(), scratch.size())));

                return pool.adopt(std::move(plan), lender);
            }

        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
