/**************************************************************************/
/* multi_scale_family.cpp                                                 */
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
 * @file multi_scale_family.cpp
 * @brief Implements MultiScaleFamily.
 * @author Mustafa Garip
 */

#include "multi_scale_family.hpp"

#include <optional>
#include <utility>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Returns @p size as the imaging functions take it. */
            [[nodiscard]] Vision::Imaging::ImageSize image_size(
                const Vision::Training::TrainingSize& size) noexcept
            {
                return Vision::Imaging::ImageSize{static_cast<std::int32_t>(size.height),
                                                  static_cast<std::int32_t>(size.width)};
            }

            /** @brief Owns the graph of one size and the family that trains it. */
            struct SizedRunner
            {
                SizedGraph graph;                        /**< Declared first, so it dies last. */
                std::unique_ptr<DetectionFamily> family; /**< Trains the graph above. */
            };
        } // namespace

        MultiScaleFamily::MultiScaleFamily(ExecutionBackend& backend, DetectionFamily& base,
                                           Vision::Training::TrainingSize base_size,
                                           Vision::Training::MultiScaleSchedule schedule,
                                           std::vector<DetectionFamily*> at_size,
                                           std::uint64_t seed, bool updates_each_batch) noexcept
            : backend_(&backend), base_(&base), base_size_(base_size),
              schedule_(std::move(schedule)), at_size_(std::move(at_size)), seed_(seed),
              updates_each_batch_(updates_each_batch), last_(&base),
              batches_(at_size_.size())
        {

        }

        Vision::Training::DetectionRunSubject MultiScaleFamily::subject() const
        {
            return base_->subject();
        }

        Result<Data::InputDescription> MultiScaleFamily::input_description() const
        {
            return base_->input_description();
        }

        void MultiScaleFamily::enter_epoch(std::int64_t epoch_index,
                                           std::int64_t horizon) noexcept
        {
            base_->enter_epoch(epoch_index, horizon);
            for (DetectionFamily* const family : at_size_)
            {
                if (family != base_)
                    family->enter_epoch(epoch_index, horizon);
            }
        }

        Result<double> MultiScaleFamily::run_batch(const Data::Batch& batch,
                                                   const Vision::Detect::GroundTruthBatch& truth)
        {
            const std::size_t index =
                Vision::Training::draw_size_index(schedule_, seed_, run_count());
            last_ = at_size_[index];

            double loss = 0.0;
            if (last_ == base_)
            {
                SA_TRY_ASSIGN(loss, base_->run_batch(batch, truth));
            }
            else
            {
                SA_TRY(resize_to(index, batch, truth));
                SA_TRY_ASSIGN(loss, last_->run_batch(batches_[index], truth_));
            }

            if (updates_each_batch_)
                SA_TRY(last_->apply_update());

            return loss;
        }

        Status MultiScaleFamily::apply_update()
        {
            // Every family sums into one plan, so any of them applies all the batches.
            return last_->apply_update();
        }

        void MultiScaleFamily::print_epoch(std::int64_t epoch, std::int64_t epochs,
                                           double rate) const
        {
            last_->print_epoch(epoch, epochs, rate);
        }

        std::size_t MultiScaleFamily::run_count() const noexcept
        {
            std::size_t total = base_->run_count();
            for (const DetectionFamily* const family : at_size_)
            {
                if (family != base_)
                    total += family->run_count();
            }

            return total;
        }

        Status MultiScaleFamily::restore_run_count(std::size_t count)
        {
            SA_TRY_ASSIGN(const std::vector<std::uint64_t> counts,
                          Vision::Training::count_batches_per_size(schedule_, seed_, count));

            bool base_listed = false;
            for (std::size_t index = 0; index < at_size_.size(); ++index)
            {
                base_listed = base_listed || at_size_[index] == base_;
                SA_TRY(at_size_[index]->restore_run_count(
                    static_cast<std::size_t>(counts[index])));
            }

            return base_listed ? Status() : base_->restore_run_count(0);
        }

        Result<std::size_t> MultiScaleFamily::compile_count() const
        {
            return base_->compile_count();
        }

        Status MultiScaleFamily::resize_to(std::size_t index, const Data::Batch& batch,
                                           const Vision::Detect::GroundTruthBatch& truth)
        {
            SA_FAIL_IF(batch.inputs.dtype != DType::Float32, StatusCode::InvalidDescription,
                       "'multi_scale' resizes float32 images; the data reads {}",
                       dtype_name(batch.inputs.dtype));
            SA_TRY_ASSIGN(const Shape shape, checked_shape_of(batch.inputs));
            SA_FAIL_IF(shape.rank() != 4 || shape[1] != base_size_.height
                           || shape[2] != base_size_.width,
                       StatusCode::InvalidDescription,
                       "'multi_scale' resizes [B, {}, {}, C] images; the data reads {}",
                       base_size_.height, base_size_.width, shape.to_string());

            const Vision::Training::TrainingSize size = schedule_.sizes[index];
            const std::int64_t images = shape[0];
            const std::int64_t channels = shape[3];
            Data::Batch& sized = batches_[index];
            if (sized.inputs.num_elements == 0)
            {
                SA_TRY_ASSIGN(sized.inputs,
                              allocate_tensor(backend_->engine(),
                                              Shape{images, size.height, size.width, channels}));
            }

            read_.resize(static_cast<std::size_t>(batch.inputs.num_elements));
            SA_TRY(read_elements(batch.inputs, 0,
                                 SushiRuntime::span<float>(read_.data(), read_.size())));
            resized_.resize(static_cast<std::size_t>(sized.inputs.num_elements));

            const std::size_t from = read_.size() / static_cast<std::size_t>(images);
            const std::size_t to = resized_.size() / static_cast<std::size_t>(images);
            for (std::size_t image = 0; image < static_cast<std::size_t>(images); ++image)
            {
                Vision::Imaging::resize_bilinear_floats(
                    read_.data() + image * from, image_size(base_size_),
                    static_cast<std::int32_t>(channels), image_size(size),
                    resized_.data() + image * to);
            }
            SA_TRY(write_elements(sized.inputs, resized_));

            truth_ = truth;
            Vision::Detect::scale_boxes(
                truth_, static_cast<float>(size.width) / static_cast<float>(base_size_.width),
                static_cast<float>(size.height) / static_cast<float>(base_size_.height));

            return Status();
        }
        namespace
        {
            /** @brief Returns the update every step of a multi-scale run sums into. */
            [[nodiscard]] Result<std::shared_ptr<Train::UpdatePlan>> make_shared_update(
                ExecutionBackend& backend, const PreparedRun& run,
                Optim::GradientReduction reduction)
            {
                Train::UpdatePlanOptions options;
                options.reduction = reduction;
                options.after_update = run.after_update;

                return Train::UpdatePlan::make(backend, run.built.graph, run.pool, run.optimizer,
                                               options);
            }
        } // namespace

        Result<RunSummary> run_detection_at_sizes(ExecutionBackend& backend, PreparedRun& run,
                                                  Optim::GradientReduction reduction,
                                                  const MakeDetectionFamily& make_family)
        {
            SA_TRY_ASSIGN(const std::optional<Vision::Training::MultiScaleSchedule> schedule,
                          Vision::Training::read_multi_scale_section(run.spec.multi_scale));
            const Shape& sample = run.given.input_sample;
            SA_FAIL_IF(schedule && (!run.trace_size || sample.rank() != 3),
                       StatusCode::Unsupported,
                       "'multi_scale' trains [height, width, channels] images of a run that "
                       "builds its own training graph; remove the key from the training file");

            std::shared_ptr<Train::UpdatePlan> update;
            if (schedule && Train::can_share_update(detection_step_options(run, nullptr)))
            {
                SA_TRY_ASSIGN(update, make_shared_update(backend, run, reduction));
            }

            SA_TRY_ASSIGN(const std::unique_ptr<DetectionFamily> base,
                          make_family(DetectionGraph{run.given, run.built, run.pool,
                                                     std::move(run.updates)},
                                      update));
            std::vector<std::unique_ptr<SizedRunner>> runners;
            std::vector<DetectionFamily*> at_size;
            std::optional<MultiScaleFamily> scaled;
            DetectionFamily* trained = base.get();
            if (schedule)
            {
                const Vision::Training::TrainingSize base_size{sample[0], sample[1]};
                for (const Vision::Training::TrainingSize& size : schedule->sizes)
                {
                    if (size.height == base_size.height && size.width == base_size.width)
                    {
                        at_size.push_back(base.get());
                        continue;
                    }

                    std::unique_ptr<SizedRunner> runner = std::make_unique<SizedRunner>();
                    SA_TRY_ASSIGN(runner->graph,
                                  run.trace_size(Shape{size.height, size.width, sample[2]}));
                    SA_TRY_ASSIGN(runner->family,
                                  make_family(DetectionGraph{runner->graph.given,
                                                             runner->graph.built,
                                                             *runner->graph.pool,
                                                             std::move(runner->graph.updates)},
                                              update));
                    at_size.push_back(runner->family.get());
                    runners.push_back(std::move(runner));
                }

                trained = &scaled.emplace(backend, *base, base_size, *schedule, std::move(at_size),
                                          run.start.seed,
                                          update && run.spec.grad_accum_steps == 1);
            }

            SA_TRY_ASSIGN(RunSummary summary, run_detection(run, *trained));
            SA_TRY_ASSIGN(summary.compile_count, base->compile_count());

            return summary;
        }
    } // namespace Apps
} // namespace SushiAI
