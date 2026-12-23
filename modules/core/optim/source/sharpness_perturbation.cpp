/**************************************************************************/
/* sharpness_perturbation.cpp                                             */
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
 * @file sharpness_perturbation.cpp
 * @brief Implements SAM's ascent: the perturbation of the weights and their exact restore.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/sharpness_perturbation.hpp>

#include <cmath>
#include <cstddef>
#include <string_view>
#include <utility>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief The task name of |theta| g; the OpID's own string. */
            constexpr const char* K_WEIGHT_TASK = "sushiai.optim.sharpness_weight";

            /** @brief The task name of the radius over the norm; the OpID's own string. */
            constexpr const char* K_SCALE_TASK = "sushiai.optim.sharpness_scale";

            /** @brief The task name of the perturbation; the OpID's own string. */
            constexpr const char* K_ASCENT_TASK = "sushiai.optim.sharpness_ascent";

            static_assert(Ops::K_SHARPNESS_WEIGHT.name == std::string_view(K_WEIGHT_TASK) &&
                              Ops::K_SHARPNESS_SCALE.name == std::string_view(K_SCALE_TASK) &&
                              Ops::K_SHARPNESS_ASCENT.name == std::string_view(K_ASCENT_TASK),
                          "each task name must be the string its OpID hashes");

            /** @brief Refuses a slot list whose gradients do not share a foldable type. */
            [[nodiscard]] Status check_gradients(const std::vector<ParameterSlot>& slots)
            {
                SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                           "A sharpness perturbation needs at least one parameter to perturb");
                const DType dtype = slots.front().gradient.dtype;
                for (const ParameterSlot& slot : slots)
                {
                    SA_FAIL_IF(slot.gradient.dtype != dtype ||
                                   (dtype != DType::Float32 && dtype != DType::Float64),
                               StatusCode::InvalidDescription,
                               "A sharpness perturbation needs float32 or float64 gradients of "
                               "one type; '{}' has {}",
                               slot.name, dtype_name(slot.gradient.dtype));
                }

                return Status();
            }
        } // namespace

        /** @brief Records the perturbation behind the first backward pass. */
        class SharpnessPerturbation::Ascent final : public Graph::StepRecorder
        {
            public:
                /** @brief Records onto the buffers of @p owner, which outlives this. */
                explicit Ascent(SharpnessPerturbation& owner) noexcept : owner_(&owner) {}

                [[nodiscard]] Result<std::size_t> record_into_step(
                    const Graph::StepRecording& recording) override
                {
                    return Detail::guard_value(Detail::SeamPhase::Record, [&]()
                    {
                        SushiBLAS::TaskRecorder& recorder = recording.tasks();
                        SharpnessPerturbation& owner = *owner_;
                        const bool adaptive = owner.options_.adaptive;
                        SushiBLAS::ReductionOps reductions(recorder);
                        std::size_t recorded = 0;
                        for (std::size_t i = 0; i < owner.slots_.size(); ++i)
                        {
                            ParameterSlot& slot = owner.slots_[i];
                            if (adaptive)
                            {
                                DeviceKernels::record_sharpness_weighted(
                                    recorder, owner.weighted_[i], slot.parameter,
                                    slot.gradient, K_WEIGHT_TASK, Ops::K_SHARPNESS_WEIGHT.id);
                                ++recorded;
                            }

                            reductions.nrm2(adaptive ? owner.weighted_[i] : slot.gradient,
                                            owner.norm_views_[i]);
                            ++recorded;
                        }

                        DeviceKernels::record_sharpness_scale(
                            recorder, owner.scale_, owner.norms_, owner.slots_.size(),
                            owner.options_.rho, owner.options_.epsilon, K_SCALE_TASK,
                            Ops::K_SHARPNESS_SCALE.id);
                        ++recorded;
                        for (std::size_t i = 0; i < owner.slots_.size(); ++i)
                        {
                            ParameterSlot& slot = owner.slots_[i];
                            DeviceKernels::record_sharpness_ascent(
                                recorder, slot.parameter, owner.backups_[i],
                                adaptive ? owner.weighted_[i] : slot.gradient, owner.scale_,
                                adaptive, K_ASCENT_TASK, Ops::K_SHARPNESS_ASCENT.id);
                            ++recorded;
                        }

                        return recorded;
                    });
                }

            private:
                SharpnessPerturbation* owner_;
        };

        /** @brief Records the copy of the kept weights ahead of the second pass's update. */
        class SharpnessPerturbation::Restore final : public Graph::StepRecorder
        {
            public:
                /** @brief Records onto the buffers of @p owner, which outlives this. */
                explicit Restore(SharpnessPerturbation& owner) noexcept : owner_(&owner) {}

                [[nodiscard]] Result<std::size_t> record_into_step(
                    const Graph::StepRecording& recording) override
                {
                    return Detail::guard_value(Detail::SeamPhase::Record, [&]()
                    {
                        owner_->record_copies(recording.tasks());
                        return owner_->slots_.size();
                    });
                }

            private:
                SharpnessPerturbation* owner_;
        };

        Status check_sharpness_options(const SharpnessOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.rho > 0.0) || !std::isfinite(options.rho),
                       StatusCode::InvalidDescription,
                       "SAM's rho must be positive and finite; got {}", options.rho);
            SA_FAIL_IF(!(options.epsilon > 0.0), StatusCode::InvalidDescription,
                       "SAM's epsilon must be positive; got {}", options.epsilon);
            return Status();
        }

        Result<std::unique_ptr<SharpnessPerturbation>> SharpnessPerturbation::make(
            ExecutionBackend& backend, const std::vector<ParameterSlot>& slots,
            SharpnessOptions options) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            SA_TRY(check_sharpness_options(options));
            SA_TRY(check_gradients(slots));
            const DType dtype = slots.front().gradient.dtype;
            const std::size_t element = dtype_size(dtype);
            SA_TRY_ASSIGN(auto arena, allocate_arena(engine, (slots.size() + 1) * element));
            std::vector<SushiBLAS::Tensor> backups;
            std::vector<SushiBLAS::Tensor> weighted;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                for (const ParameterSlot& slot : slots)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor backup,
                                  allocate_like(engine, slot.parameter));
                    backups.push_back(std::move(backup));
                    if (options.adaptive)
                    {
                        SA_TRY_ASSIGN(SushiBLAS::Tensor product,
                                      allocate_like(engine, slot.gradient));
                        weighted.push_back(std::move(product));
                    }
                }

                return Status();
            }));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<SushiBLAS::Tensor> views;
                views.reserve(slots.size());
                for (std::size_t i = 0; i < slots.size(); ++i)
                    views.push_back(view_tensor(engine, arena, i * element, Shape{1}, dtype));
                SushiBLAS::Tensor norms = view_tensor(
                    engine, arena, 0, Shape{static_cast<int64_t>(slots.size())}, dtype);
                SushiBLAS::Tensor scale =
                    view_tensor(engine, arena, slots.size() * element, Shape{1}, dtype);
                return std::unique_ptr<SharpnessPerturbation>(new SharpnessPerturbation(
                    slots, std::move(backups), std::move(weighted), std::move(arena),
                    std::move(views), std::move(norms), std::move(scale), options));
            });
        }

        SharpnessPerturbation::SharpnessPerturbation(
            std::vector<ParameterSlot> slots, std::vector<SushiBLAS::Tensor> backups,
            std::vector<SushiBLAS::Tensor> weighted,
            SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
            std::vector<SushiBLAS::Tensor> norm_views, SushiBLAS::Tensor norms,
            SushiBLAS::Tensor scale, SharpnessOptions options)
            : slots_(std::move(slots)), backups_(std::move(backups)),
              weighted_(std::move(weighted)), arena_(std::move(arena)),
              norm_views_(std::move(norm_views)), norms_(std::move(norms)),
              scale_(std::move(scale)), options_(options),
              ascent_(std::make_unique<Ascent>(*this)),
              restore_(std::make_unique<Restore>(*this))
        {
        }

        SharpnessPerturbation::~SharpnessPerturbation() = default;

        Graph::StepRecorder& SharpnessPerturbation::ascent() noexcept
        {
            return *ascent_;
        }

        Graph::StepRecorder& SharpnessPerturbation::restore() noexcept
        {
            return *restore_;
        }

        Status SharpnessPerturbation::restore_now(ExecutionBackend& backend) noexcept
        {
            return Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                record_copies(recorder);
                return Status();
            });
        }

        void SharpnessPerturbation::record_copies(SushiBLAS::TaskRecorder& recorder)
        {
            SushiBLAS::BLASOps blas(recorder);
            for (std::size_t i = 0; i < slots_.size(); ++i)
                blas.copy(backups_[i], slots_[i].parameter);
        }
    } // namespace Optim
} // namespace SushiAI
