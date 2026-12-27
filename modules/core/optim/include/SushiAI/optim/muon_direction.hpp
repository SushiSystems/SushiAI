/**************************************************************************/
/* muon_direction.hpp                                                     */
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
 * @file muon_direction.hpp
 * @brief Declares the orthogonalised momentum direction Muon gives one matrix parameter.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/newton_schulz.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Holds what a Muon direction adds to its Frobenius norm before the division. */
        inline constexpr double K_MUON_EPSILON = 1e-7;

        /** @brief Holds how many tasks a Muon direction records before its iteration. */
        inline constexpr std::size_t K_MUON_LEADING_TASKS = 3;

        /** @brief Holds how many scalars the tasks of one Muon direction read. */
        inline constexpr std::size_t K_MUON_SCALAR_COUNT = 7;

        /**
         * @struct MuonStep
         * @brief What one step of a Muon direction reads, as its optimizer states it.
         */
        struct MuonStep
        {
            /** @brief The momentum coefficient, in [0, 1). */
            double momentum = 0.0;
            /** @brief Whether the direction orthogonalises Nesterov's look-ahead. */
            bool nesterov = false;
            /** @brief 1 / the gradient loss scale; exactly 1 unscaled. */
            float inverse_loss_scale = 1.0f;
            /** @brief The step size of the direction, before the scale of its slot. */
            double rate = 0.0;
            /** @brief What the parameter is multiplied by before the direction; 1 undecayed. */
            double decay_factor = 1.0;
        };

        /**
         * @struct MatrixExtents
         * @brief The matrix a parameter is orthogonalised as, and the scale its direction takes.
         */
        struct MatrixExtents
        {
            /** @brief The first extent of the parameter's shape. */
            int64_t rows = 0;
            /** @brief The product of every other extent. */
            int64_t columns = 0;
            /** @brief sqrt(max(1, ratio)), the factor on the orthogonalised direction. */
            double scale = 1.0;
        };

        /**
         * @struct MuonDirectionOptions
         * @brief How a Muon direction orthogonalises its matrix and what scales the result.
         */
        struct MuonDirectionOptions
        {
            /** @brief The rounds of the iteration, in order; empty takes the static five. */
            std::vector<IterationCoefficients> schedule;

            /** @brief The factor on the direction; absent takes MatrixExtents::scale. */
            std::optional<double> scale;
        };

        /**
         * @brief Reads the matrix @p slot is orthogonalised as from its layer shape.
         * @param slot Read for ParameterSlot::original_shape, or the tensor's shape when the
         *             binder stated none.
         * @return The extents, or nothing for a rank below 2 or a matrix of one row or column.
         */
        [[nodiscard]] std::optional<MatrixExtents> muon_matrix_extents(
            const ParameterSlot& slot) noexcept;

        /**
         * @class MuonDirection
         * @brief Records the momentum of one matrix parameter and its orthogonalisation.
         */
        class MuonDirection final
        {
            public:
                /**
                 * @brief Allocates the momentum and the scratch of the direction of @p slot.
                 * @return The direction, InvalidDescription for a slot muon_matrix_extents()
                 *         gives nothing for, one whose shape and tensor disagree or one that is
                 *         neither float32 nor float64, or the failure of an allocation.
                 */
                [[nodiscard]] static Result<MuonDirection> make(SushiBLAS::Engine& engine,
                                                                const ParameterSlot& slot) noexcept;

                /**
                 * @brief Allocates the direction of @p slot with the rounds and scale stated.
                 * @return The direction, InvalidDescription for what the other make() refuses
                 *         and for a scale that is not positive and finite, or the failure of an
                 *         allocation.
                 */
                [[nodiscard]] static Result<MuonDirection> make(
                    SushiBLAS::Engine& engine, const ParameterSlot& slot,
                    MuonDirectionOptions options) noexcept;

                /** @brief Records the tasks that zero the momentum and the staged direction. */
                void record_reset(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Engine& engine);

                /**
                 * @brief Writes the scalars of @p step where the recorded tasks read them.
                 * @param offset Where the K_MUON_SCALAR_COUNT scalars of this direction start.
                 * @pre @p scalars holds K_MUON_SCALAR_COUNT scalars from @p offset on.
                 */
                void write_scalars(StepScalars& scalars, std::size_t offset,
                                   const MuonStep& step) const noexcept;

                /**
                 * @brief Records the momentum, the normalisation and the iteration.
                 * @param offset The offset write_scalars() writes this direction's scalars at.
                 * @param overflow The step's overflow count, or null.
                 * @param clip The step's clip factor, or null.
                 * @return The number of tasks recorded.
                 */
                std::size_t record(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& gradient,
                                   const StepScalars& scalars, std::size_t offset,
                                   const SushiBLAS::Tensor* overflow,
                                   const SushiBLAS::Tensor* clip);

                /**
                 * @brief Records the task that subtracts rate times scale times the direction.
                 * @param parameter A tensor of the description make() was given.
                 * @param offset The offset write_scalars() writes this direction's scalars at.
                 * @param overflow The step's overflow count, or null.
                 * @return The number of tasks recorded, which is 1.
                 */
                std::size_t record_apply(SushiBLAS::TaskRecorder& recorder,
                                         SushiBLAS::Tensor& parameter, const StepScalars& scalars,
                                         std::size_t offset,
                                         const SushiBLAS::Tensor* overflow);

                /** @brief Returns the momentum, the one tensor of the direction a run keeps. */
                SushiBLAS::Tensor& momentum() noexcept { return momentum_; }

                /** @brief Returns the orthogonalised direction, shaped like the parameter. */
                SushiBLAS::Tensor& direction() noexcept { return direction_; }

                /** @brief Returns how many tasks record() records. */
                [[nodiscard]] std::size_t task_count() const noexcept
                {
                    return K_MUON_LEADING_TASKS + iteration_.task_count();
                }

                /** @brief Returns the factor on the direction that write_scalars() applies. */
                [[nodiscard]] double scale() const noexcept { return scale_; }

            private:
                /** @brief Takes the tensors make() allocated and the views it cut. */
                MuonDirection(SushiBLAS::Tensor momentum, SushiBLAS::Tensor staged,
                              SushiBLAS::Tensor matrix, SushiBLAS::Tensor norm,
                              NewtonSchulz iteration, SushiBLAS::Tensor direction,
                              double scale) noexcept;

                /** @brief The momentum, shaped like the parameter. */
                SushiBLAS::Tensor momentum_;
                /** @brief The momentum or its look-ahead, then the same divided by its norm. */
                SushiBLAS::Tensor staged_;
                /** @brief The rows-by-columns view of staged_. */
                SushiBLAS::Tensor matrix_;
                /** @brief The one-element Frobenius norm of staged_. */
                SushiBLAS::Tensor norm_;
                /** @brief The iteration over matrix_. */
                NewtonSchulz iteration_;
                /** @brief The view of the iteration's result under the parameter's shape. */
                SushiBLAS::Tensor direction_;
                /** @brief The factor on the direction. */
                double scale_ = 1.0;
        };

    } // namespace Optim
} // namespace SushiAI
