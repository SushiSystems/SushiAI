/**************************************************************************/
/* gradient_clip.cpp                                                      */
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
 * @file gradient_clip.cpp
 * @brief Implements the clip of a step's gradients to a global norm.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/gradient_clip.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief The norm the gradients are clipped to. */
            constexpr std::size_t K_MAX_NORM = 0;

            /** @brief 1 / the gradient loss scale; exactly 1 when unscaled. */
            constexpr std::size_t K_INVERSE_LOSS_SCALE = 1;

            /** @brief Holds the number of per-step scalars in the device buffer. */
            constexpr std::size_t K_SCALAR_COUNT = 2;

            /** @brief Names the task that folds the norms into the factor. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.clip_scale";

            static_assert(Ops::K_CLIP_SCALE.name == std::string_view(K_TASK_NAME),
                          "the folding task's name must be the string its OpID hashes");

            /** @brief Reports whether @p max_norm is a norm a gradient can be clipped to. */
            [[nodiscard]] bool is_usable_norm(double max_norm) noexcept
            {
                // The comparison is false for a NaN, which is refused with the other values.
                return max_norm > 0.0 && std::isfinite(max_norm);
            }

            /**
             * @brief Writes a norm of 0 for each of @p gradient_count gradients and a factor of
             *        1 behind them, over the whole of @p arena.
             * @return Success, or the failure of the allocation or of the copy.
             */
            [[nodiscard]] Status clear_arena(
                SushiBLAS::Engine& engine,
                const SushiRuntime::sushi_ptr<SushiBLAS::Storage>& arena, DType dtype,
                std::size_t gradient_count)
            {
                SA_TRY_ASSIGN(const std::vector<double> start,
                              Detail::guard_value(Detail::SeamPhase::Allocate, [gradient_count]()
                {
                    std::vector<double> values(gradient_count + 1, 0.0);
                    values.back() = 1.0;
                    return values;
                }));
                const SushiBLAS::Tensor whole = view_tensor(
                    engine, arena, 0, Shape{static_cast<int64_t>(gradient_count + 1)}, dtype);

                return write_reals(whole, SushiRuntime::span<const double>(start.data(),
                                                                           start.size()));
            }

            /**
             * @brief Carves one element per gradient out of @p arena, in slot order.
             * @param arena Storage of at least @p gradient_count elements of @p dtype.
             * @return The views, or the failure of the allocation seam.
             */
            [[nodiscard]] Result<std::vector<SushiBLAS::Tensor>> carve_norm_views(
                SushiBLAS::Engine& engine,
                const SushiRuntime::sushi_ptr<SushiBLAS::Storage>& arena, DType dtype,
                std::size_t gradient_count)
            {
                return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
                {
                    std::vector<SushiBLAS::Tensor> views;
                    views.reserve(gradient_count);
                    for (std::size_t i = 0; i < gradient_count; ++i)
                        views.push_back(view_tensor(engine, arena, i * dtype_size(dtype),
                                                    Shape{1}, dtype));
                    return views;
                });
            }
        } // namespace

        Result<std::unique_ptr<GradientClip>> GradientClip::make(SushiBLAS::Engine& engine,
                                                                 DType dtype,
                                                                 std::size_t gradient_count,
                                                                 double max_norm) noexcept
        {
            SA_FAIL_IF(gradient_count == 0, StatusCode::InvalidDescription,
                       "A gradient clip needs at least one gradient to take a norm over");
            SA_FAIL_IF(dtype != DType::Float32 && dtype != DType::Float64,
                       StatusCode::InvalidDescription,
                       "A gradient clip folds float32 or float64 norms; the gradients are {}",
                       dtype_name(dtype));
            SA_TRY(check_clip_norm(max_norm));

            const std::size_t element = dtype_size(dtype);
            SA_TRY_ASSIGN(auto arena, allocate_arena(engine, (gradient_count + 1) * element));
            SA_TRY_ASSIGN(auto norm_views,
                          carve_norm_views(engine, arena, dtype, gradient_count));
            SA_TRY_ASSIGN(StepScalars scalars, StepScalars::make(engine, K_SCALAR_COUNT));
            SA_TRY(clear_arena(engine, arena, dtype, gradient_count));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                SushiBLAS::Tensor norms = view_tensor(
                    engine, arena, 0, Shape{static_cast<int64_t>(gradient_count)}, dtype);
                SushiBLAS::Tensor scale =
                    view_tensor(engine, arena, gradient_count * element, Shape{1}, dtype);

                return std::unique_ptr<GradientClip>(
                    new GradientClip(std::move(arena), std::move(norm_views), std::move(norms),
                                     std::move(scale), std::move(scalars), max_norm));
            });
        }

        GradientClip::GradientClip(SushiRuntime::sushi_ptr<SushiBLAS::Storage> arena,
                                   std::vector<SushiBLAS::Tensor> norm_views,
                                   SushiBLAS::Tensor norms, SushiBLAS::Tensor scale,
                                   StepScalars scalars, double max_norm) noexcept
            : arena_(std::move(arena)), norm_views_(std::move(norm_views)),
              norms_(std::move(norms)), scale_(std::move(scale)), scalars_(std::move(scalars)),
              max_norm_(max_norm)
        {

        }

        Result<std::size_t> GradientClip::record(SushiBLAS::TaskRecorder& recorder,
                                                 const std::vector<SushiBLAS::Tensor*>& gradients) noexcept
        {
            SA_FATAL_IF(gradients.size() != norm_views_.size(),
                        "This gradient clip takes a norm over {} gradients but was handed {}",
                        norm_views_.size(), gradients.size());

            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                SushiBLAS::ReductionOps reductions(recorder);
                for (std::size_t i = 0; i < norm_views_.size(); ++i)
                {
                    SA_FATAL_IF(gradients[i] == nullptr,
                                "Gradient {} is null; every parameter must have one to clip", i);
                    SA_FATAL_IF(gradients[i]->dtype != scale_.dtype,
                                "Gradient {} is {} but this clip was made for {} gradients", i,
                                dtype_name(gradients[i]->dtype), dtype_name(scale_.dtype));

                    reductions.nrm2(*gradients[i], norm_views_[i]);
                }

                // The kernel reads the scalars at execution, so a replay sees the last write.
                const float* const s = scalars_.device_pointer();
                const std::size_t count = norm_views_.size();

                SushiBLAS::Dispatch::execute_unary_inplace(
                    recorder, scale_, K_TASK_NAME, Ops::K_CLIP_SCALE.id,
                    SushiBLAS::Dispatch::bind_reads(
                        [s, count](auto previous, auto norms)
                        {
                            using T = std::decay_t<decltype(previous)>;

                            T squares = static_cast<T>(0);
                            for (std::size_t k = 0; k < count; ++k)
                                squares = squares + norms[k] * norms[k];

                            const T norm = SushiBLAS::Dispatch::safe_sqrt(squares)
                                         * static_cast<T>(s[K_INVERSE_LOSS_SCALE]);
                            const T limit = static_cast<T>(s[K_MAX_NORM]);

                            // A norm that is not a number compares false and leaves the factor 1.
                            return norm > limit ? limit / norm : static_cast<T>(1);
                        },
                        SushiBLAS::Dispatch::read_as_element(norms_)));

                return count + 1;
            });
        }

        void GradientClip::before_replay(float inverse_loss_scale) noexcept
        {
            std::array<float, K_SCALAR_COUNT> values{};
            values[K_MAX_NORM] = static_cast<float>(max_norm_);
            values[K_INVERSE_LOSS_SCALE] = inverse_loss_scale;

            scalars_.write(SushiRuntime::span<const float>(values.data(), values.size()));
        }

        Status check_clip_norm(double max_norm) noexcept
        {
            SA_FAIL_IF(!is_usable_norm(max_norm), StatusCode::InvalidDescription,
                       "A clip norm must be positive and finite; got {}", max_norm);
            return Status();
        }

        Status check_clip_kernel(bool replay_invariant) noexcept
        {
            SA_FAIL_IF(!replay_invariant, StatusCode::InvalidDescription,
                       "This optimizer records its update as separate operations, which bake "
                       "their scalars in when recorded and cannot read a factor the device "
                       "computes. Use Optim::UpdateKernel::Fused with a clip norm.");
            return Status();
        }

        void GradientClip::set_max_norm(double max_norm) noexcept
        {
            SA_FATAL_IF(!is_usable_norm(max_norm),
                        "A clip norm of {} is not positive and finite", max_norm);

            max_norm_ = max_norm;
        }

        double GradientClip::applied_scale() const noexcept
        {
            Result<std::vector<double>> scale = read_reals(scale_);
            SA_FATAL_IF(!scale.has_value(), "The clip factor could not be read back: {}",
                        scale.status().message());
            return scale.value().front();
        }

    } // namespace Optim
} // namespace SushiAI
