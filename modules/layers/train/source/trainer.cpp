/**************************************************************************/
/* trainer.cpp                                                            */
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
 * @file trainer.cpp
 * @brief Implements training loop driver, step execution, and parameter binding.
 * @author Mustafa Garip
 */

#include <SushiAI/data/epoch.hpp>
#include <SushiAI/train/trainer.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/graph/cast_insertion.hpp>
#include <SushiAI/graph/arena.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/profile/timelines.hpp>
#include <SushiAI/train/batch_feed.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/input_match.hpp>
#include <SushiAI/train/objective_epoch.hpp>
#include <SushiAI/train/parameter_groups.hpp>
#include <SushiAI/train/role_match.hpp>
#include <SushiAI/train/update_cycle.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns the caller's pins of @p options followed by @p pinned. */
            [[nodiscard]] Result<std::vector<Graph::ValueID>> merged_pins(
                const Graph::PlanOptions& options, const std::vector<Graph::ValueID>& pinned)
            {
                return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    std::vector<Graph::ValueID> merged;
                    merged.reserve(options.pinned.size() + pinned.size());
                    merged.insert(merged.end(), options.pinned.begin(), options.pinned.end());
                    merged.insert(merged.end(), pinned.begin(), pinned.end());
                    return merged;
                });
            }

            /** @brief Returns Incompatible when the plan of @p pool packs a value of @p pinned. */
            [[nodiscard]] Status require_unpacked(const Graph::TensorPool& pool,
                                                  const std::vector<Graph::ValueID>& pinned)
            {
                const Graph::MemoryPlan& plan = pool.arenas().plan();
                for (const Graph::ValueID id : pinned)
                {
                    SA_FAIL_IF(plan.is_packed(plan.buffer_of(id)), StatusCode::Incompatible,
                               "The pool's plan packs value {}, which the step must keep past "
                               "its last reader. Plan the pool with TrainingGraph::pinned, or "
                               "pass a pool that holds no plan.",
                               id);
                }

                return Status();
            }

            /**
             * @brief Materialises a zeroed gradient per parameter and pairs the two tensors.
             * @param backend Runs the fill of the zeroed gradients.
             * @pre @p pool holds the tensor of every parameter leaf of @p built.
             * @return One slot per trainable parameter, shaped as its value and decaying by
             *         takes_weight_decay() of its role; InvalidDescription for a trainable
             *         parameter no gradient reaches or for none trainable, or the pool's failure.
             */
            [[nodiscard]] Result<std::vector<Optim::ParameterSlot>> pair_with_gradients(
                ExecutionBackend& backend, const TrainingGraph& built, Graph::TensorPool& pool)
            {
                std::vector<Optim::ParameterSlot> slots;
                SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    slots.reserve(built.parameters.size());
                    return Status();
                }));

                for (const ParameterBinding& binding : built.parameters)
                {
                    if (!binding.trainable)
                        continue;

                    SA_FAIL_IF(binding.gradient == Graph::K_NO_VALUE,
                               StatusCode::InvalidDescription,
                               "Parameter '{}' receives no gradient. It is not on any path from "
                               "the loss, so no optimizer could ever move it - either wire it "
                               "into the model or stop listing it as a parameter.",
                               binding.name);

                    const Graph::Value& gradient_value = built.graph.value(binding.gradient);

                    SA_TRY_ASSIGN(SushiBLAS::Tensor& gradient,
                                  pool.materialise(binding.gradient, gradient_value));

                    // Gradients are initialised to zero before the first backward execution.
                    SA_TRY(pool.request_constant(gradient, 0.0));
                    SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
                    {
                        slots.push_back(Optim::ParameterSlot{
                            binding.name, pool.tensor(binding.value), gradient,
                            takes_weight_decay(binding.role),
                        });
                        slots.back().original_shape = built.graph.value(binding.value).shape;
                        slots.back().unit_axis =
                            unit_axis_of(binding.layout, slots.back().original_shape.rank());
                        return Status();
                    }));
                }

                SA_FAIL_IF(slots.empty() && !built.parameters.empty(),
                           StatusCode::InvalidDescription,
                           "Every one of the {} parameter(s) is frozen, so a step would change "
                           "nothing. Leave at least one trainable.",
                           built.parameters.size());

                // Constant buffers must be flushed before optimizer initialisation.
                SA_TRY(pool.flush_constants(backend));

                return std::move(slots);
            }
            /**
             * @brief Makes the value @p id of @p graph in @p pool a view over @p tensor, which
             *        holds it in another pool.
             * @pre @p pool holds a plan that leaves @p id unpacked.
             * @return Success, or the pool's failure.
             */
            [[nodiscard]] Status share_value(const Graph::Graph& graph, Graph::TensorPool& pool,
                                             Graph::ValueID id, const SushiBLAS::Tensor& tensor)
            {
                // A value that views another is bound through the value that owns the buffer.
                const Graph::ValueID owner = pool.arenas().plan().buffer_of(id);
                if (!pool.is_bound(owner))
                {
                    const Graph::Value& value = graph.value(owner);
                    SA_TRY_ASSIGN(SushiBLAS::Tensor view,
                                  SushiAI::Detail::guard_value(
                                      SushiAI::Detail::SeamPhase::Allocate, [&]()
                    {
                        return SushiBLAS::Tensor(
                            tensor.storage,
                            SushiRuntime::span<const std::int64_t>(
                                value.shape.data(), static_cast<std::size_t>(value.shape.rank())),
                            tensor.dtype, tensor.storage_offset, tensor.layout);
                    }));
                    SA_TRY(pool.bind(owner, std::move(view)));
                }

                SA_TRY(pool.materialise(id, graph.value(id)));
                return Status();
            }

            /**
             * @brief Shares into @p pool the gradient @p primary holds of each trainable
             *        parameter of @p built.
             * @return InvalidDescription for a parameter @p primary does not train at the same
             *         shape, or the pool's failure.
             */
            [[nodiscard]] Status share_gradients(const TrainingGraph& built,
                                                 Graph::TensorPool& pool,
                                                 const TrainingGraph& primary,
                                                 const Graph::TensorPool& primary_pool)
            {
                std::unordered_map<std::string_view, const ParameterBinding*> trained;
                for (const ParameterBinding& binding : primary.parameters)
                {
                    if (binding.trainable)
                        trained.emplace(binding.name, &binding);
                }

                for (const ParameterBinding& binding : built.parameters)
                {
                    if (!binding.trainable)
                        continue;

                    const auto found = trained.find(binding.name);
                    SA_FAIL_IF(found == trained.end()
                                   || binding.gradient == Graph::K_NO_VALUE
                                   || primary.graph.value(found->second->value).shape
                                          != built.graph.value(binding.value).shape,
                               StatusCode::InvalidDescription,
                               "Parameter '{}' is not trained at the same shape by the graph "
                               "whose gradients this one shares",
                               binding.name);
                    SA_TRY(share_value(built.graph, pool, binding.gradient,
                                       primary_pool.tensor(found->second->gradient)));
                }

                return Status();
            }
        } // namespace

        Status bind_shared_parameters(ExecutionBackend& backend, const TrainingGraph& built,
                                      const NN::ModelState& state, Graph::TensorPool& pool,
                                      const TrainingGraph& primary,
                                      const Graph::TensorPool& primary_pool) noexcept
        {
            Graph::PlanOptions options;
            options.pinned = SushiRuntime::span<const Graph::ValueID>(built.pinned.data(),
                                                                      built.pinned.size());
            SA_TRY(Detail::adopt_plan(built.graph, pool, options, &primary_pool));
            SA_TRY(require_unpacked(pool, built.pinned));

            SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return share_gradients(built, pool, primary, primary_pool);
            }));
            if (built.loss_scale != Graph::K_NO_VALUE)
            {
                SA_FAIL_IF(primary.loss_scale == Graph::K_NO_VALUE, StatusCode::InvalidDescription,
                           "The graph whose loss scale this one shares has none");
                SA_TRY(share_value(built.graph, pool, built.loss_scale,
                                   primary_pool.tensor(primary.loss_scale)));
            }

            SA_TRY(state.attach(built.graph, pool));
            SA_TRY(pool.materialise_leaves(built.graph));
            SA_TRY(fill_host_tables(built.tables, pool));

            if (built.spec.loss != Graph::K_NO_VALUE)
                SA_TRY(pool.materialise(built.spec.loss, built.graph.value(built.spec.loss)));
            for (const Graph::ValueID source : built.updates.sources())
                SA_TRY(pool.materialise(source, built.graph.value(source)));

            return pool.flush_constants(backend);
        }

        Result<std::vector<Optim::ParameterSlot>> bind_parameters(ExecutionBackend& backend,
                                                                  const TrainingGraph& built,
                                                                  const NN::ModelState& state,
                                                                  Graph::TensorPool& pool,
                                                                  Graph::PlanOptions options) noexcept
        {
            SA_TRY_ASSIGN(const std::vector<Graph::ValueID> pinned,
                          merged_pins(options, built.pinned));
            options.pinned = SushiRuntime::span<const Graph::ValueID>(pinned.data(),
                                                                      pinned.size());

            SA_TRY(Detail::adopt_plan(built.graph, pool, options));
            SA_TRY(require_unpacked(pool, pinned));

            // The state binds its leaves first, so materialise_leaves() allocates the rest.
            SA_TRY(state.attach(built.graph, pool));
            SA_TRY(pool.materialise_leaves(built.graph));
            SA_TRY(fill_host_tables(built.tables, pool));

            // The pinned loss and update sources get their tensors before the step is compiled.
            if (built.spec.loss != Graph::K_NO_VALUE)
                SA_TRY(pool.materialise(built.spec.loss, built.graph.value(built.spec.loss)));
            for (const Graph::ValueID source : built.updates.sources())
                SA_TRY(pool.materialise(source, built.graph.value(source)));

            return pair_with_gradients(backend, built, pool);
        }

        Result<std::vector<Optim::ParameterSlot>> bind_step_results(ExecutionBackend& backend,
                                                                    const TrainingGraph& built,
                                                                    const NN::ModelState& state,
                                                                    Graph::TensorPool& pool) noexcept
        {
            SA_FATAL_IF(pool.has_plan(),
                        "bind_step_results: the pool holds a plan; use bind_parameters()");
            SA_FAIL_IF(built.spec.loss == Graph::K_NO_VALUE, StatusCode::InvalidDescription,
                       "The training graph names no loss to bind.");

            SA_TRY(state.attach(built.graph, pool));
            SA_TRY(pool.materialise(built.spec.loss, built.graph.value(built.spec.loss)));
            for (const Graph::ValueID source : built.updates.sources())
                SA_TRY(pool.materialise(source, built.graph.value(source)));

            return pair_with_gradients(backend, built, pool);
        }

                std::string RunReport::to_string() const noexcept
        {
            std::string text = SushiLog::format_text(
                "compiles       : {}\n"
                "steps          : {}\n"
                "ops per step   : {}\n",
                compile_count, steps, operations_per_step);

            text += SushiLog::format_text("loss           : {} -> {}\n",
                                          SushiLog::fixed(first_loss, 6),
                                            SushiLog::fixed(last_loss, 6));
            for (const Metric& metric : last_metrics.all())
            {
                text += SushiLog::format_text("final {}: {}\n", SushiLog::left(metric.name, 9),
                                                describe_metric_value(metric));
            }
            return text;
        }

        namespace
        {
            /**
             * @brief Checks the operand types of @p graph against the precision policy.
             * @return Success when no policy is set or every node agrees with it, otherwise
             *         InvalidDescription naming the first node that disagrees.
             */
            [[nodiscard]] Status verify_precision(const Graph::Graph& graph,
                                                  const TrainerOptions& options)
            {
                if (options.precision == nullptr)
                    return Status();

                const std::vector<Graph::DTypeMismatch> mismatches =
                    Graph::find_dtype_mismatches(graph, *options.precision);

                SA_FAIL_IF(!mismatches.empty(), StatusCode::InvalidDescription,
                           "This graph does not agree with the precision policy it was given: "
                           "{} node(s) read or write an element type they do not compute in. "
                           "The first is: {}. Build the graph with the same policy - "
                           "build_classifier()'s `precision` argument runs the cast pass "
                           "between differentiation and fusion, which is the only window in "
                           "which the conversions can be placed.",
                           mismatches.size(), Graph::describe(mismatches.front()));

                return Status();
            }
        } // namespace

        Result<std::unique_ptr<Trainer>> Trainer::make(ExecutionBackend& backend,
                                                       const TrainingGraph& built,
                                                       Graph::TensorPool& pool,
                                                       const Objective& objective,
                                                       Optim::Optimizer& optimizer,
                                                       TrainerOptions options,
                                                       std::vector<BufferUpdateSlot> updates) noexcept
        {
            SA_TRY_ASSIGN(Binding binding,
                          SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return Binding{built.spec.inputs, built.spec.loss, built.leaves, built.outputs,
                               built.extra_inputs, built.metric_values};
            }));

            return assemble(backend, built.graph, pool, std::move(binding), objective, optimizer,
                            options, std::move(updates));
        }

        Result<std::unique_ptr<Trainer>> Trainer::assemble(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Binding binding, const Objective& objective, Optim::Optimizer& optimizer,
            TrainerOptions options, std::vector<BufferUpdateSlot> updates)
        {
            SA_FAIL_IF(binding.inputs == Graph::K_NO_VALUE || binding.loss == Graph::K_NO_VALUE,
                       StatusCode::InvalidDescription,
                       "The trainer needs both the inputs and the loss of the training graph");

            const Graph::Value& loss = graph.value(binding.loss);

            SA_FAIL_IF(loss.shape.num_elements() != 1, StatusCode::InvalidDescription,
                       "The loss must be a single element; got {}", loss.shape.to_string());
            SA_FAIL_IF(loss.dtype != DType::Float32 && loss.dtype != DType::Float64,
                       StatusCode::InvalidDescription,
                       "The loss is {}; only float32 and float64 can be read back",
                       dtype_name(loss.dtype));

            const Shape& inputs = graph.value(binding.inputs).shape;
            SA_FAIL_IF(inputs.rank() == 0, StatusCode::InvalidDescription,
                       "The inputs have no batch extent; the trainer needs [rows, sample...]");
            const int64_t rows = inputs.dim(0);
            SA_TRY_ASSIGN(Data::InputDescription input,
                          describe_input_leaf(graph.value(binding.inputs)));

            SA_TRY(verify_precision(graph, options));
            SA_TRY(SA_ANNOTATE(check_batches_per_update(options.accumulation_steps),
                               "TrainerOptions::accumulation_steps"));

            BatchStepOptions step_options;
            step_options.batches_per_update = options.accumulation_steps;
            step_options.step.optimizer_placement = options.optimizer_placement;
            step_options.step.fusion_selector = options.fusion_selector;
            step_options.step.after_update = options.after_update;
            step_options.sharpness = options.sharpness;
            Result<std::unique_ptr<StagedBatchStep>> made = make_batch_step(
                backend, graph, pool, optimizer, std::move(updates), std::move(step_options));
            SA_TRY(SA_ANNOTATE(made.status(),
                               "a trainer made with TrainerOptions::accumulation_steps of {}",
                               options.accumulation_steps));
            std::unique_ptr<BatchStep> step = std::move(made).value();

            // The compilation above materialised every value the step writes.
            for (const NN::ModelOutputs::Entry& entry : binding.outputs.all())
            {
                SA_FAIL_IF(!pool.is_bound(entry.second), StatusCode::InvalidDescription,
                           "The compiled step holds no tensor for the model output '{}'",
                           entry.first);
            }

            for (const NN::ModelOutputs::Entry& entry : binding.metric_values.all())
            {
                SA_FAIL_IF(!pool.is_bound(entry.second), StatusCode::InvalidDescription,
                           "The compiled step holds no tensor for the objective's value '{}'",
                           entry.first);
            }

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<StepOutput> outputs;
                outputs.reserve(binding.outputs.all().size());
                for (const NN::ModelOutputs::Entry& entry : binding.outputs.all())
                    outputs.push_back(StepOutput{entry.first, &pool.tensor(entry.second)});

                std::vector<StepOutput> values;
                values.reserve(binding.metric_values.all().size());
                for (const NN::ModelOutputs::Entry& entry : binding.metric_values.all())
                    values.push_back(StepOutput{entry.first, &pool.tensor(entry.second)});

                return std::unique_ptr<Trainer>(
                    new Trainer(backend, pool, std::move(binding), objective, options,
                                std::move(step), rows, input, std::move(outputs),
                                std::move(values)));
            });
        }

        Trainer::Trainer(ExecutionBackend& backend, Graph::TensorPool& pool, Binding binding,
                         const Objective& objective, TrainerOptions options,
                         std::unique_ptr<BatchStep> step, int64_t rows,
                         const Data::InputDescription& input,
                         std::vector<StepOutput> outputs,
                         std::vector<StepOutput> values) noexcept
            : backend_(&backend),
              pool_(&pool),
              binding_(std::move(binding)),
              objective_(&objective),
              options_(options),
              step_(std::move(step)),
              rows_(rows),
              input_(input),
              outputs_(std::move(outputs)),
              values_(std::move(values))
        {

        }

        double Trainer::current_loss() const noexcept
        {
            const SushiBLAS::Tensor& loss = pool_->tensor(binding_.loss);
            Result<std::vector<double>> value = read_reals(loss);
            SA_FATAL_IF(!value.has_value(), "The loss could not be read back: {}",
                        value.status().message());

            return value.value().front();
        }

        Status Trainer::apply_update() noexcept
        {
            SA_ZONE("device", "update");
            return SA_ANNOTATE(step_->update(),
                               "a trainer made with TrainerOptions::accumulation_steps of {}",
                               options_.accumulation_steps);
        }

        Result<StepMetrics> Trainer::run_step(const Data::Batch& batch) noexcept
        {
            const FedLeaves leaves{binding_.inputs, binding_.leaves,
                                   binding_.extra_inputs.leaves()};
            SA_TRY(feed_batch(*backend_, batch, *objective_, leaves, *pool_, extra_feeds_));

            // The step replays the plan, and steps a per-step optimizer or sums the gradients.
            {
                SA_ZONE("device", "run");
                SA_TRY(step_->run());
            }

            StepMetrics result;
            {
                SA_ZONE("host", "loss");
                result.loss = current_loss();
            }
            if (options_.track_metrics)
            {
                SA_ZONE("host", "measure");
                const StepView view{batch, result.loss,
                                    SushiRuntime::span<const StepOutput>(outputs_.data(),
                                                                         outputs_.size()),
                                    SushiRuntime::span<const StepOutput>(values_.data(),
                                                                         values_.size())};
                SA_TRY(objective_->measure(view, result.metrics));
            }

            ++steps_;

            return result;
        }

        Result<RunReport> Trainer::fit(const Data::Dataset& dataset, int64_t first_epoch) noexcept
        {
            SA_FAIL_IF(first_epoch < 0 || first_epoch > options_.epochs,
                       StatusCode::InvalidDescription,
                       "The first epoch {} is outside the run of {} epochs", first_epoch,
                       options_.epochs);
            SA_FAIL_IF(dataset.batch_count() == 0, StatusCode::InvalidDescription,
                       "The dataset holds no batches");
            SA_FAIL_IF(dataset.batch_size() != rows_, StatusCode::Incompatible,
                       "The dataset's batch size is {} but the step was compiled for {}",
                       dataset.batch_size(), rows_);
            SA_TRY(match_input(input_, dataset));
            SA_TRY(match_roles(binding_.leaves, dataset));

            RunReport report;
            report.operations_per_step = step_->step().operation_count();

            SA_ZONE("train", "fit");

            // One Batch for the run, so a dataset that builds its batches reuses the tensors.
            Data::Batch batch;
            UpdateCycle cycle(options_.accumulation_steps);
            bool first = true;
            Data::begin_run(dataset, options_.epochs);
            for (int64_t epoch = first_epoch; epoch < options_.epochs; ++epoch)
            {
                Data::begin_epoch(dataset, epoch);
                begin_objective_epoch(*objective_, epoch);
                for (std::size_t index = 0; index < dataset.batch_count(); ++index)
                {
                    Profile::mark_period(Profile::Timeline::TrainStep);
                    {
                        SA_ZONE("data", "read");
                        SA_TRY(dataset.read(index, batch));
                    }
                    SA_TRY_ASSIGN(const StepMetrics metrics, run_step(batch));

                    // A step of one batch per update applies it in the replay above.
                    const bool closes = cycle.closes_update(index + 1 == dataset.batch_count());
                    if (closes && step_->pending() != 0)
                        SA_TRY(apply_update());

                    if (first)
                    {
                        report.first_loss = metrics.loss;
                        first = false;
                    }
                    report.last_loss = metrics.loss;
                    report.last_metrics = metrics.metrics;
                    ++report.steps;
                }
            }

            report.compile_count = step_->step().compile_count();
            return report;
        }

    } // namespace Train
} // namespace SushiAI
