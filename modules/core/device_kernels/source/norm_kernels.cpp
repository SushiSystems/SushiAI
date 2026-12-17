/**************************************************************************/
/* norm_kernels.cpp                                                       */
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
 * @file norm_kernels.cpp
 * @brief Implements batch-normalization and layer-normalization SYCL launchers for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>
#include <cstddef>
#include <SushiRuntime/core/determinism.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>
#include <SushiBLAS/reductions/centred_reduction.hpp>
#include <SushiBLAS/reductions/dispatch.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Normalises one NHWC element by its channel and writes the channel's inv_std. */
            struct NormaliseByChannel
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /** @brief Writes y[i] and, for the first element of each channel, inv_std[i]. */
                template<typename T>
                void operator()(std::size_t i, const T* x, const T* mean, const T* variance,
                                const T* gamma, const T* beta, T* y, T* inv_std,
                                T epsilon) const
                {
                    const std::size_t c = i % channels;
                    const T inverse = T(1) / SushiBLAS::Dispatch::safe_sqrt(variance[c] + epsilon);
                    const T centred = x[i] - mean[c];

                    y[i] = centred * (gamma[c] * inverse) + beta[c];
                    if (i < channels)
                        inv_std[i] = inverse;
                }
            };

            /** @brief Multiplies one NHWC element of dy by the normalised input at its place. */
            struct NormalisedProduct
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /** @brief Writes dy[i] * x_hat[i] into product[i]. */
                template<typename T>
                void operator()(std::size_t i, const T* dy, const T* x, const T* mean,
                                const T* inv_std, T* product) const
                {
                    const std::size_t c = i % channels;
                    const T shift = -(mean[c] * inv_std[c]);

                    product[i] = dy[i] * (x[i] * inv_std[c] + shift);
                }
            };

            /** @brief Computes one NHWC element of the input gradient of batch normalization. */
            struct InputGradient
            {
                std::size_t channels; /**< @brief The extent of the innermost axis. */

                /** @brief Writes dx[i] = gamma * inv_std * (dy - (dbeta + x_hat * dgamma) / rows). */
                template<typename T>
                void operator()(std::size_t i, const T* dy, const T* x, const T* gamma,
                                const T* mean, const T* inv_std, const T* dgamma,
                                const T* dbeta, T* dx, T negative_inverse_rows) const
                {
                    const std::size_t c = i % channels;
                    const T x_hat = x[i] * inv_std[c] + (-(mean[c] * inv_std[c]));
                    const T direct = gamma[c] * inv_std[c];
                    const T hat_term = (direct * dgamma[c]) * negative_inverse_rows;
                    const T mean_term = (direct * dbeta[c]) * negative_inverse_rows;

                    dx[i] = dy[i] * direct + (x_hat * hat_term + mean_term);
                }
            };
        } // namespace

        void record_batchnorm_channel_mean(SushiBLAS::TaskRecorder& recorder,
                                           const SushiBLAS::Tensor& rows,
                                           SushiBLAS::Tensor& result,
                                           const char* task_name,
                                           SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_folding_axis_reduction<
                SushiBLAS::Reduce::CompensatedSum>(
                recorder, rows, 0, result, task_name, op_id,
                SushiBLAS::Dispatch::ReduceIdentityTransform{},
                SushiBLAS::Dispatch::MeanOfSum{});
        }

        void record_batchnorm_squared_deviation(SushiBLAS::TaskRecorder& recorder,
                                                const SushiBLAS::Tensor& x,
                                                const SushiBLAS::Tensor& mean,
                                                SushiBLAS::Tensor& y,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 1> centre{
                {{&mean, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, x, centre, y, task_name, op_id,
                [](auto value, auto centre_value)
                {
                    const auto deviation = value - centre_value;
                    return deviation * deviation;
                });
        }

        void record_batchnorm_apply(SushiBLAS::TaskRecorder& recorder,
                                    const SushiBLAS::Tensor& x,
                                    const SushiBLAS::Tensor& mean,
                                    const SushiBLAS::Tensor& variance,
                                    const SushiBLAS::Tensor& gamma,
                                    const SushiBLAS::Tensor& beta,
                                    SushiBLAS::Tensor& y,
                                    SushiBLAS::Tensor& inv_std,
                                    std::size_t channels,
                                    double epsilon)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                static_cast<std::size_t>(x.num_elements),
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        SushiBLAS::Dispatch::bind_scalars(
                            NormaliseByChannel{channels},
                            SushiBLAS::Dispatch::ElementScalar(epsilon)),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(variance),
                        SushiBLAS::Dispatch::read_as_element(gamma),
                        SushiBLAS::Dispatch::read_as_element(beta)),
                    SushiBLAS::Dispatch::write_as_element(y),
                    SushiBLAS::Dispatch::write_as_element(inv_std)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d.apply",
                                            SushiRuntime::Determinism::Bitwise});
        }

        void record_batchnorm_backward_product(SushiBLAS::TaskRecorder& recorder,
                                               const SushiBLAS::Tensor& dy,
                                               const SushiBLAS::Tensor& x,
                                               const SushiBLAS::Tensor& mean,
                                               const SushiBLAS::Tensor& inv_std,
                                               SushiBLAS::Tensor& dx,
                                               std::size_t channels)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                static_cast<std::size_t>(x.num_elements),
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        NormalisedProduct{channels},
                        SushiBLAS::Dispatch::read_as_element(dy),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(inv_std)),
                    SushiBLAS::Dispatch::write_as_element(dx)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d_backward.product",
                                            SushiRuntime::Determinism::Bitwise});
        }

        void record_batchnorm_backward_dx(SushiBLAS::TaskRecorder& recorder,
                                          const SushiBLAS::Tensor& dy,
                                          const SushiBLAS::Tensor& x,
                                          const SushiBLAS::Tensor& gamma,
                                          const SushiBLAS::Tensor& mean,
                                          const SushiBLAS::Tensor& inv_std,
                                          const SushiBLAS::Tensor& dgamma,
                                          const SushiBLAS::Tensor& dbeta,
                                          SushiBLAS::Tensor& dx,
                                          std::size_t channels,
                                          double negative_inverse_rows)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                static_cast<std::size_t>(x.num_elements),
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        SushiBLAS::Dispatch::bind_scalars(
                            InputGradient{channels},
                            SushiBLAS::Dispatch::ElementScalar(negative_inverse_rows)),
                        SushiBLAS::Dispatch::read_as_element(dy),
                        SushiBLAS::Dispatch::read_as_element(x),
                        SushiBLAS::Dispatch::read_as_element(gamma),
                        SushiBLAS::Dispatch::read_as_element(mean),
                        SushiBLAS::Dispatch::read_as_element(inv_std),
                        SushiBLAS::Dispatch::read_as_element(dgamma),
                        SushiBLAS::Dispatch::read_as_element(dbeta)),
                    SushiBLAS::Dispatch::write_as_element(dx)),
                SushiBLAS::OperationOptions{"sushiai.batchnorm2d_backward.dx",
                                            SushiRuntime::Determinism::Bitwise});
        }

        void record_layer_norm_deviation(SushiBLAS::TaskRecorder& recorder,
                                         const SushiBLAS::Tensor& x,
                                         const SushiBLAS::Tensor& mean,
                                         SushiBLAS::Tensor& y,
                                         double epsilon,
                                         const char* task_name,
                                         SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 1> centre{
                {{&mean, SushiBLAS::BroadcastAxis::Leading}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, x, centre, y, task_name, op_id,
                SushiBLAS::Dispatch::bind_scalars(
                    [](auto value, auto centre_value, auto stabiliser)
                    {
                        const auto deviation = value - centre_value;
                        return deviation * deviation + stabiliser;
                    },
                    SushiBLAS::Dispatch::ElementScalar(epsilon)),
                {epsilon});
        }

        void record_layer_norm_apply(SushiBLAS::TaskRecorder& recorder,
                                     const SushiBLAS::Tensor& x,
                                     const SushiBLAS::Tensor& mean,
                                     const SushiBLAS::Tensor& inv_std,
                                     const SushiBLAS::Tensor& gamma,
                                     const SushiBLAS::Tensor& beta,
                                     SushiBLAS::Tensor& y,
                                     const char* task_name,
                                     SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::BroadcastOperand, 4> affine{
                {{&mean, SushiBLAS::BroadcastAxis::Leading},
                 {&inv_std, SushiBLAS::BroadcastAxis::Leading},
                 {&gamma, SushiBLAS::BroadcastAxis::Trailing},
                 {&beta, SushiBLAS::BroadcastAxis::Trailing}}};
            SushiBLAS::Dispatch::execute_broadcast(
                recorder, x, affine, y, task_name, op_id,
                [](auto value, auto centre_value, auto scale, auto gain, auto offset)
                {
                    return (value - centre_value) * scale * gain + offset;
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
