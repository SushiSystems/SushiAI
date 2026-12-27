/**************************************************************************/
/* optim_kernels.hpp                                                      */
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
 * @file optim_kernels.hpp
 * @brief Declares the SYCL optimizer kernel launchers exported by sushiai_device.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/device_kernels/export.hpp>
#include <SushiAI/device_kernels/step_scalar_view.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Indexes the scalars a fused AdamW update reads from the tuple of its group. */
        namespace AdamWScalar
        {
            /** @brief 1 - lr * weight_decay. */
            inline constexpr std::size_t K_DECAY_FACTOR = 0;
            /** @brief beta1. */
            inline constexpr std::size_t K_BETA1 = 1;
            /** @brief 1 - beta1. */
            inline constexpr std::size_t K_ONE_MINUS_BETA1 = 2;
            /** @brief beta2. */
            inline constexpr std::size_t K_BETA2 = 3;
            /** @brief 1 - beta2. */
            inline constexpr std::size_t K_ONE_MINUS_BETA2 = 4;
            /** @brief 1 / (1 - beta2^t). */
            inline constexpr std::size_t K_INVERSE_BC2 = 5;
            /** @brief eps, added after the correction. */
            inline constexpr std::size_t K_EPSILON = 6;
            /** @brief -lr / (1 - beta1^t). */
            inline constexpr std::size_t K_STEP_SIZE = 7;
            /** @brief 1 / the gradient loss scale; exactly 1 when unscaled. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 8;
            /** @brief Holds the number of scalars in one tuple. */
            inline constexpr std::size_t K_COUNT = 9;
        } // namespace AdamWScalar

        /** @brief Indexes the scalars a fused SGD update reads from the tuple it is handed. */
        namespace SGDScalar
        {
            /** @brief -lr. */
            inline constexpr std::size_t K_NEG_LEARNING_RATE = 0;
            /** @brief momentum. */
            inline constexpr std::size_t K_MOMENTUM = 1;
            /** @brief Coupled L2 penalty. */
            inline constexpr std::size_t K_WEIGHT_DECAY = 2;
            /** @brief 1 - dampening. */
            inline constexpr std::size_t K_RETAINED = 3;
            /** @brief 1 on a step that writes the gradient over the buffer, 0 otherwise. */
            inline constexpr std::size_t K_FIRST_STEP = 4;
            /** @brief 1 when Nesterov's look-ahead is on. */
            inline constexpr std::size_t K_NESTEROV = 5;
            /** @brief 1 / the gradient loss scale; exactly 1 unscaled. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 6;
            /** @brief Holds the number of scalars in one tuple. */
            inline constexpr std::size_t K_COUNT = 7;
        } // namespace SGDScalar

        /** @brief Indexes the scalars the Muon tasks of one slot read from its tuple. */
        namespace MuonScalar
        {
            /** @brief The momentum coefficient beta. */
            inline constexpr std::size_t K_MOMENTUM = 0;
            /** @brief 1 - beta. */
            inline constexpr std::size_t K_ONE_MINUS_MOMENTUM = 1;
            /** @brief 1 when Nesterov's look-ahead is on. */
            inline constexpr std::size_t K_NESTEROV = 2;
            /** @brief 1 / the gradient loss scale; exactly 1 unscaled. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 3;
            /** @brief The term added to the Frobenius norm before the division. */
            inline constexpr std::size_t K_EPSILON = 4;
            /** @brief Minus the step size of the orthogonalised direction, its scale included. */
            inline constexpr std::size_t K_NEG_RATE = 5;
            /** @brief What the parameter is multiplied by before the direction; 1 undecayed. */
            inline constexpr std::size_t K_DECAY_FACTOR = 6;
            /** @brief Holds the number of scalars in one tuple. */
            inline constexpr std::size_t K_COUNT = 7;
        } // namespace MuonScalar

        /** @brief Indexes the scalars a fused Lion update reads from the tuple of its group. */
        namespace LionScalar
        {
            /** @brief beta1, the weight of the momentum in the sign that is applied. */
            inline constexpr std::size_t K_BETA1 = 0;
            /** @brief 1 - beta1. */
            inline constexpr std::size_t K_ONE_MINUS_BETA1 = 1;
            /** @brief beta2, the weight of the momentum in the momentum that is kept. */
            inline constexpr std::size_t K_BETA2 = 2;
            /** @brief 1 - beta2. */
            inline constexpr std::size_t K_ONE_MINUS_BETA2 = 3;
            /** @brief 1 - lr * weight_decay. */
            inline constexpr std::size_t K_DECAY_FACTOR = 4;
            /** @brief -lr. */
            inline constexpr std::size_t K_NEG_LEARNING_RATE = 5;
            /** @brief 1 / the gradient loss scale; exactly 1 unscaled. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 6;
            /** @brief Holds the number of scalars in one tuple. */
            inline constexpr std::size_t K_COUNT = 7;
        } // namespace LionScalar

        /** @brief Indexes the scalars the LAMB kernels read from the tuple of a group. */
        namespace LambScalar
        {
            inline constexpr std::size_t K_BETA1 = 0;           /**< beta1. */
            inline constexpr std::size_t K_ONE_MINUS_BETA1 = 1; /**< 1 - beta1. */
            inline constexpr std::size_t K_BETA2 = 2;           /**< beta2. */
            inline constexpr std::size_t K_ONE_MINUS_BETA2 = 3; /**< 1 - beta2. */
            inline constexpr std::size_t K_INVERSE_BC1 = 4;     /**< 1 / (1 - beta1^t). */
            inline constexpr std::size_t K_INVERSE_BC2 = 5;     /**< 1 / (1 - beta2^t). */
            inline constexpr std::size_t K_EPSILON = 6;         /**< Added to the root. */
            inline constexpr std::size_t K_WEIGHT_DECAY = 7;    /**< Added times theta. */
            inline constexpr std::size_t K_NEG_LEARNING_RATE = 8; /**< -lr. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 9; /**< 1 / the loss scale. */
            inline constexpr std::size_t K_NORM_FLOOR = 10;   /**< Least weight norm used. */
            inline constexpr std::size_t K_NORM_CEILING = 11; /**< Most weight norm used. */
            inline constexpr std::size_t K_COUNT = 12;        /**< How many there are. */
        } // namespace LambScalar

        /** @brief Indexes the scalars a Schedule-Free update reads from the tuple of a group. */
        namespace ScheduleFreeScalar
        {
            inline constexpr std::size_t K_BETA1 = 0;           /**< beta1, or the momentum. */
            inline constexpr std::size_t K_BETA2 = 1;           /**< beta2. */
            inline constexpr std::size_t K_ONE_MINUS_BETA2 = 2; /**< 1 - beta2. */
            inline constexpr std::size_t K_INVERSE_BC2 = 3;     /**< 1 / (1 - beta2^t). */
            inline constexpr std::size_t K_EPSILON = 4;         /**< Added to the root. */
            inline constexpr std::size_t K_WEIGHT_DECAY = 5;    /**< Added times theta. */
            inline constexpr std::size_t K_LEARNING_RATE = 6;   /**< lr. */
            inline constexpr std::size_t K_AVERAGING = 7;       /**< This step's c. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 8; /**< 1 / the loss scale. */
            inline constexpr std::size_t K_COUNT = 9;           /**< How many there are. */
        } // namespace ScheduleFreeScalar

        /** @brief Indexes the scalars a fused ADOPT update reads from the tuple of its group. */
        namespace AdoptScalar
        {
            /** @brief beta1, the weight of the first moment that is kept. */
            inline constexpr std::size_t K_BETA1 = 0;

            /** @brief 1 - beta1. */
            inline constexpr std::size_t K_ONE_MINUS_BETA1 = 1;

            /** @brief beta2, the weight of the second moment that is kept. */
            inline constexpr std::size_t K_BETA2 = 2;

            /** @brief 1 - beta2. */
            inline constexpr std::size_t K_ONE_MINUS_BETA2 = 3;

            /** @brief The floor of the root of the second moment. */
            inline constexpr std::size_t K_EPSILON = 4;

            /** @brief The bound of the normalised gradient on this step. */
            inline constexpr std::size_t K_CLIP = 5;

            /** @brief 1 on the step that only measures the gradient, 0 otherwise. */
            inline constexpr std::size_t K_FIRST_STEP = 6;

            /** @brief 1 - lr * weight_decay. */
            inline constexpr std::size_t K_DECAY_FACTOR = 7;

            /** @brief -lr. */
            inline constexpr std::size_t K_NEG_LEARNING_RATE = 8;

            /** @brief 1 / the gradient loss scale; exactly 1 unscaled. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 9;

            /** @brief Holds the number of scalars in one tuple. */
            inline constexpr std::size_t K_COUNT = 10;
        } // namespace AdoptScalar

        /**
         * @brief Records one fused AdamW update task for a single parameter slot.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter and both moments as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_adamw_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                                   SushiBLAS::Tensor& parameter,
                                                   SushiBLAS::Tensor& gradient,
                                                   SushiBLAS::Tensor& first_moment,
                                                   SushiBLAS::Tensor& second_moment,
                                                   StepScalarView scalars,
                                                   const SushiBLAS::Tensor* overflow,
                                                   const SushiBLAS::Tensor* clip,
                                                   bool decays,
                                                   const char* task_name,
                                                   SushiRuntime::OperationID op_id);

        /** @brief Records |theta| g of one slot into @p weighted, for adaptive SAM. */
        SA_DEVICE_API void record_sharpness_weighted(SushiBLAS::TaskRecorder& recorder,
                                                     SushiBLAS::Tensor& weighted,
                                                     const SushiBLAS::Tensor& parameter,
                                                     const SushiBLAS::Tensor& gradient,
                                                     const char* task_name,
                                                     SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that writes rho / (norm + epsilon) into @p scale.
         * @param norms The Euclidean norm of each slot's ascent direction, @p count of them.
         */
        SA_DEVICE_API void record_sharpness_scale(SushiBLAS::TaskRecorder& recorder,
                                                  SushiBLAS::Tensor& scale,
                                                  const SushiBLAS::Tensor& norms,
                                                  std::size_t count, double rho,
                                                  double epsilon, const char* task_name,
                                                  SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that copies one slot into @p backup and adds its
         *        perturbation: scale times @p direction, or times |theta| @p direction.
         * @param adaptive Whether @p direction is |theta| g, to be weighted once more.
         */
        SA_DEVICE_API void record_sharpness_ascent(SushiBLAS::TaskRecorder& recorder,
                                                   SushiBLAS::Tensor& parameter,
                                                   SushiBLAS::Tensor& backup,
                                                   SushiBLAS::Tensor& direction,
                                                   const SushiBLAS::Tensor& scale,
                                                   bool adaptive, const char* task_name,
                                                   SushiRuntime::OperationID op_id);

        /** @brief Records the global-norm gradient clip scale reduction task. */
        SA_DEVICE_API void record_gradient_clip_scale(SushiBLAS::TaskRecorder& recorder,
                                                      SushiBLAS::Tensor& scale,
                                                      const SushiBLAS::Tensor& norms,
                                                      StepScalarView scalars,
                                                      std::size_t gradient_count,
                                                      const char* task_name,
                                                      SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that writes @p sum times a factor into @p value and zeroes
         *        @p sum.
         * @param factor Device-readable address of the factor, read at every replay; the
         *                   buffer outlives the recorded step.
         */
        SA_DEVICE_API void record_release_mean(SushiBLAS::TaskRecorder& recorder,
                                               SushiBLAS::Tensor& value, SushiBLAS::Tensor& sum,
                                               StepScalarView factor, const char* task_name,
                                               SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that moves @p shadow towards @p source by a weight.
         * @param weight Device-readable address of the weight in [0, 1], read at every
         *               replay; 0 leaves @p shadow as it is and 1 writes @p source over it.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves @p shadow as it is.
         */
        SA_DEVICE_API void record_ema_slot(SushiBLAS::TaskRecorder& recorder,
                                           SushiBLAS::Tensor& shadow, SushiBLAS::Tensor& source,
                                           StepScalarView weight,
                                           const SushiBLAS::Tensor* overflow,
                                           const char* task_name,
                                           SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that totals the non-finite counts of a step's gradients.
         * @param total One int64 element the sum is written to; it overlaps no count.
         * @param counts The int64 counts, one per gradient, that the screens of the step write.
         */
        SA_DEVICE_API void record_global_overflow_reduce(SushiBLAS::TaskRecorder& recorder,
                                                         SushiBLAS::Tensor& total,
                                                         const SushiBLAS::Tensor& counts,
                                                         const char* task_name,
                                                         SushiRuntime::OperationID op_id);

        /**
         * @brief Records one fused SGD update task for a parameter without momentum.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter as it is.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_sgd_fused_plain(SushiBLAS::TaskRecorder& recorder,
                                                  SushiBLAS::Tensor& parameter,
                                                  SushiBLAS::Tensor& gradient,
                                                  StepScalarView scalars,
                                                  const SushiBLAS::Tensor* overflow,
                                                  const SushiBLAS::Tensor* clip,
                                                  bool decays,
                                                  const char* task_name,
                                                  SushiRuntime::OperationID op_id);

        /**
         * @brief Records one fused SGD update task for a parameter with a momentum buffer.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter and the buffer as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_sgd_fused_momentum(SushiBLAS::TaskRecorder& recorder,
                                                     SushiBLAS::Tensor& parameter,
                                                     SushiBLAS::Tensor& gradient,
                                                     SushiBLAS::Tensor& buffer,
                                                     StepScalarView scalars,
                                                     const SushiBLAS::Tensor* overflow,
                                                     const SushiBLAS::Tensor* clip,
                                                     bool decays,
                                                     const char* task_name,
                                                     SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that moves a Muon momentum and writes the direction it gives.
         * @param direction Written with the momentum, or with Nesterov's look-ahead of it.
         * @param scalars The slot's tuple, laid out as @ref MuonScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the momentum and the direction as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_muon_momentum(SushiBLAS::TaskRecorder& recorder,
                                                SushiBLAS::Tensor& gradient,
                                                SushiBLAS::Tensor& momentum,
                                                SushiBLAS::Tensor& direction,
                                                StepScalarView scalars,
                                                const SushiBLAS::Tensor* overflow,
                                                const SushiBLAS::Tensor* clip,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that divides @p direction by its norm plus an epsilon.
         * @param norm One element of the element type of @p direction, read at every replay.
         * @param scalars The slot's tuple, laid out as @ref MuonScalar says.
         */
        SA_DEVICE_API void record_muon_normalise(SushiBLAS::TaskRecorder& recorder,
                                                 SushiBLAS::Tensor& direction,
                                                 const SushiBLAS::Tensor& norm,
                                                 StepScalarView scalars,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that decays a parameter and adds a scaled direction to it.
         * @param scalars The slot's tuple, laid out as @ref MuonScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter as it is.
         */
        SA_DEVICE_API void record_muon_apply(SushiBLAS::TaskRecorder& recorder,
                                             SushiBLAS::Tensor& parameter,
                                             SushiBLAS::Tensor& direction,
                                             StepScalarView scalars,
                                             const SushiBLAS::Tensor* overflow,
                                             const char* task_name,
                                             SushiRuntime::OperationID op_id);

        /**
         * @brief Records one fused Lion update task for a single parameter slot.
         * @param scalars The tuple of the slot's group, laid out as @ref LionScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter and the momentum as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_lion_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                                  SushiBLAS::Tensor& parameter,
                                                  SushiBLAS::Tensor& gradient,
                                                  SushiBLAS::Tensor& momentum,
                                                  StepScalarView scalars,
                                                  const SushiBLAS::Tensor* overflow,
                                                  const SushiBLAS::Tensor* clip,
                                                  bool decays,
                                                  const char* task_name,
                                                  SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that updates both moments of one LAMB slot and writes the
         *        AdamW direction, weight decay included, into @p direction.
         * @param scalars The tuple of the slot's group, laid out as @ref LambScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the moments as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_lamb_direction(SushiBLAS::TaskRecorder& recorder,
                                                 SushiBLAS::Tensor& parameter,
                                                 SushiBLAS::Tensor& gradient,
                                                 SushiBLAS::Tensor& momentum,
                                                 SushiBLAS::Tensor& velocity,
                                                 SushiBLAS::Tensor& direction,
                                                 StepScalarView scalars,
                                                 const SushiBLAS::Tensor* overflow,
                                                 const SushiBLAS::Tensor* clip, bool decays,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that writes the trust ratio of one LAMB slot.
         * @param ratio One element: the clamped weight norm over the direction norm, or 1 when
         *              either is zero.
         * @param scalars The tuple of the slot's group, laid out as @ref LambScalar says.
         */
        SA_DEVICE_API void record_lamb_ratio(SushiBLAS::TaskRecorder& recorder,
                                             SushiBLAS::Tensor& ratio,
                                             const SushiBLAS::Tensor& parameter_norm,
                                             const SushiBLAS::Tensor& direction_norm,
                                             StepScalarView scalars, const char* task_name,
                                             SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that steps a LAMB slot along its direction.
         * @param scalars The tuple of the slot's group, laid out as @ref LambScalar says.
         * @param overflow As record_lamb_direction() takes it.
         * @param ratio The one-element trust ratio, or null for a ratio of 1.
         */
        SA_DEVICE_API void record_lamb_apply(SushiBLAS::TaskRecorder& recorder,
                                             SushiBLAS::Tensor& parameter,
                                             SushiBLAS::Tensor& direction, StepScalarView scalars,
                                             const SushiBLAS::Tensor* overflow,
                                             const SushiBLAS::Tensor* ratio,
                                             const char* task_name,
                                             SushiRuntime::OperationID op_id);

        /**
         * @brief Records the fused Schedule-Free AdamW update of one slot.
         * @param offset The distance z - y of the slot's iterates; zeros before the first step.
         * @param scalars The tuple of the slot's group, laid out as @ref ScheduleFreeScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves every operand as it is.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_schedule_free_adamw_slot(
            SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& parameter,
            SushiBLAS::Tensor& gradient, SushiBLAS::Tensor& second_moment,
            SushiBLAS::Tensor& offset, StepScalarView scalars, const SushiBLAS::Tensor* overflow,
            const SushiBLAS::Tensor* clip, bool decays, const char* task_name,
            SushiRuntime::OperationID op_id);

        /**
         * @brief Records the fused Schedule-Free SGD update of one slot, whose operands are as
         *        record_schedule_free_adamw_slot() takes them.
         */
        SA_DEVICE_API void record_schedule_free_sgd_slot(
            SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& parameter,
            SushiBLAS::Tensor& gradient, SushiBLAS::Tensor& offset, StepScalarView scalars,
            const SushiBLAS::Tensor* overflow, const SushiBLAS::Tensor* clip, bool decays,
            const char* task_name, SushiRuntime::OperationID op_id);

        /**
         * @brief Records one fused ADOPT update task for a single parameter slot.
         * @param scalars The tuple of the slot's group, laid out as @ref AdoptScalar says.
         * @param overflow The step's one-element int64 overflow count, or null; a non-zero
         *                 count leaves the parameter and both moments as they are.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_adopt_fused_slot(SushiBLAS::TaskRecorder& recorder,
                                                   SushiBLAS::Tensor& parameter,
                                                   SushiBLAS::Tensor& gradient,
                                                   SushiBLAS::Tensor& first_moment,
                                                   SushiBLAS::Tensor& second_moment,
                                                   StepScalarView scalars,
                                                   const SushiBLAS::Tensor* overflow,
                                                   const SushiBLAS::Tensor* clip,
                                                   bool decays,
                                                   const char* task_name,
                                                   SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that writes 1 where a momentum agrees with its gradient.
         * @param mask Written: 1 where (beta m + (1 - beta) g) g is positive, 0 elsewhere.
         * @param beta Points at beta, at 1 - beta behind it, and is read at execution.
         * @param inverse_loss_scale Points at 1 / the gradient loss scale, read at execution.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_agreement_mask(SushiBLAS::TaskRecorder& recorder,
                                                 SushiBLAS::Tensor& mask,
                                                 SushiBLAS::Tensor& gradient,
                                                 SushiBLAS::Tensor& momentum,
                                                 StepScalarView beta,
                                                 StepScalarView inverse_loss_scale,
                                                 const SushiBLAS::Tensor* clip,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that divides a mask by its mean, floored.
         * @param mean The one-element mean of @p mask before this task.
         * @param floor The least value the mask is divided by.
         */
        SA_DEVICE_API void record_agreement_scale(SushiBLAS::TaskRecorder& recorder,
                                                  SushiBLAS::Tensor& mask,
                                                  const SushiBLAS::Tensor& mean,
                                                  float floor,
                                                  const char* task_name,
                                                  SushiRuntime::OperationID op_id);

        /** @brief Names the cautious modifiers of one fused AdamW update. */
        struct AdamWCaution
        {
            /** @brief Multiplies each element's direction, or null for no masking. */
            SushiBLAS::Tensor* agreement = nullptr;

            /** @brief Decays only an element whose sign agrees with its direction's. */
            bool decay = false;
        };

        /**
         * @brief Records one fused AdamW update whose direction or decay is cautious.
         * @param scalars The tuple of the slot's group, laid out as @ref AdamWScalar says.
         * @param overflow The step's one-element int64 overflow count, or null.
         * @param clip The step's one-element clip factor, or null.
         */
        SA_DEVICE_API void record_adamw_cautious_slot(SushiBLAS::TaskRecorder& recorder,
                                                      SushiBLAS::Tensor& parameter,
                                                      SushiBLAS::Tensor& gradient,
                                                      SushiBLAS::Tensor& first_moment,
                                                      SushiBLAS::Tensor& second_moment,
                                                      const AdamWCaution& caution,
                                                      StepScalarView scalars,
                                                      const SushiBLAS::Tensor* overflow,
                                                      const SushiBLAS::Tensor* clip,
                                                      bool decays,
                                                      const char* task_name,
                                                      SushiRuntime::OperationID op_id);

        /** @brief Records the task that writes zero over each element that is not finite. */
        SA_DEVICE_API void record_gradient_zero(SushiBLAS::TaskRecorder& recorder,
                                                SushiBLAS::Tensor& gradient,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that holds each element inside [-bound, bound].
         * @param bound Points at the bound in the gradient's own scale; read at execution.
         */
        SA_DEVICE_API void record_gradient_clamp(SushiBLAS::TaskRecorder& recorder,
                                                 SushiBLAS::Tensor& gradient,
                                                 StepScalarView bound,
                                                 const char* task_name,
                                                 SushiRuntime::OperationID op_id);

        /**
         * @brief Records the task that scales a gradient whose root mean square is too large.
         * @param norm The one-element Euclidean norm of @p gradient before this task.
         * @param scalars Points at the threshold with 1 / the loss scale behind it.
         */
        SA_DEVICE_API void record_gradient_block_rms(SushiBLAS::TaskRecorder& recorder,
                                                     SushiBLAS::Tensor& gradient,
                                                     const SushiBLAS::Tensor& norm,
                                                     StepScalarView scalars,
                                                     const char* task_name,
                                                     SushiRuntime::OperationID op_id);

        /** @brief Indexes the scalars record_unit_clip reads. */
        namespace UnitClipScalar
        {
            inline constexpr std::size_t K_CLIPPING = 0;           /**< The ratio a unit keeps. */
            inline constexpr std::size_t K_FLOOR = 1;              /**< The least parameter norm. */
            inline constexpr std::size_t K_INVERSE_LOSS_SCALE = 2; /**< 1 / the loss scale. */
            inline constexpr std::size_t K_COUNT = 3;              /**< How many there are. */
        } // namespace UnitClipScalar

        /**
         * @brief Records the task that writes the Euclidean norm of each unit of @p values.
         * @param norms One element per unit, of the element type of @p values.
         * @param units The extent of the unit axis; @p inner elements lie behind each index of it.
         */
        SA_DEVICE_API void record_unit_norms(SushiBLAS::TaskRecorder& recorder,
                                             const SushiBLAS::Tensor& values,
                                             SushiBLAS::Tensor& norms,
                                             std::size_t units, std::size_t inner,
                                             const char* task_name);

        /**
         * @brief Records the task that writes the mean of each unit of @p values.
         * @param means One element per unit, of the element type of @p values.
         * @param units The extent of the unit axis; @p inner elements lie behind each index of it.
         */
        SA_DEVICE_API void record_unit_means(SushiBLAS::TaskRecorder& recorder,
                                             const SushiBLAS::Tensor& values,
                                             SushiBLAS::Tensor& means,
                                             std::size_t units, std::size_t inner,
                                             const char* task_name);

        /**
         * @brief Records the task that scales each unit whose norm is over its parameter's share.
         * @param gradient_norms The unit norms of @p gradient, which holds the loss scale.
         * @param scalars Points at the UnitClipScalar tuple; read at execution.
         */
        SA_DEVICE_API void record_unit_clip(SushiBLAS::TaskRecorder& recorder,
                                            SushiBLAS::Tensor& gradient,
                                            const SushiBLAS::Tensor& gradient_norms,
                                            const SushiBLAS::Tensor& parameter_norms,
                                            std::size_t units, std::size_t inner,
                                            StepScalarView scalars,
                                            const char* task_name);

        /** @brief Records the task that takes the mean of its unit off each element. */
        SA_DEVICE_API void record_unit_centre(SushiBLAS::TaskRecorder& recorder,
                                              SushiBLAS::Tensor& gradient,
                                              const SushiBLAS::Tensor& means,
                                              std::size_t units, std::size_t inner,
                                              const char* task_name);
    } // namespace DeviceKernels
} // namespace SushiAI
