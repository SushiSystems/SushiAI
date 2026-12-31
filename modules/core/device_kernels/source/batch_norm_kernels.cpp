/**************************************************************************/
/* batch_norm_kernels.cpp                                                 */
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
 * @file batch_norm_kernels.cpp
 * @brief Implements the elementwise kernels of batch normalisation: its result and its gradient.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <cstddef>

#include <SushiRuntime/core/determinism.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>

#include "norm_activation.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            using SushiBLAS::Dispatch::bind_reads;
            using SushiBLAS::Dispatch::bind_scalars;
            using SushiBLAS::Dispatch::bind_writes;
            using SushiBLAS::Dispatch::ElementScalar;
            using SushiBLAS::Dispatch::read_as_element;
            using SushiBLAS::Dispatch::write_as_element;

            /** @brief Returns the channels of the NHWC tensor @p x. */
            [[nodiscard]] std::size_t channels_of(const SushiBLAS::Tensor& x)
            {
                return static_cast<std::size_t>(x.shape[x.rank - 1]);
            }

            /** @brief Returns the values each channel of the NHWC tensor @p x holds. */
            [[nodiscard]] std::size_t rows_of(const SushiBLAS::Tensor& x)
            {
                return static_cast<std::size_t>(x.num_elements) / channels_of(x);
            }

            /**
             * @brief Normalises one NHWC element by its channel and applies what follows.
             * @tparam Activation What follows the normalisation.
             */
            template<typename Activation>
            struct NormaliseByChannel
            {
                std::size_t channels;  /**< The extent of the innermost axis. */
                Activation activation; /**< What follows the normalisation. */

                /** @brief Writes y[i]. */
                template<typename T>
                void operator()(std::size_t i, const T* x, const T* mean, const T* inv_std,
                                const T* gamma, const T* beta, T* y) const
                {
                    const std::size_t c = i % channels;
                    const T centred = x[i] - mean[c];
                    y[i] = activation.value(T(centred * T(gamma[c] * inv_std[c]) + beta[c]));
                }
            };

            /** @brief Computes one NHWC element of the input gradient of a batch normalisation. */
            struct InputGradient
            {
                std::size_t channels; /**< The extent of the innermost axis. */

                /** @brief Writes gamma * inv_std * (dy - (dbeta + x_hat * dgamma) / rows) to dx. */
                template<typename T>
                void operator()(std::size_t i, const T* dy, const T* x, const T* gamma,
                                const T* mean, const T* inv_std, const T* dgamma,
                                const T* dbeta, T* dx, T negative_inverse_rows) const
                {
                    const std::size_t c = i % channels;
                    dx[i] = of(dy[i], T(x[i] - mean[c]), gamma[c], inv_std[c], dgamma[c], dbeta[c],
                               negative_inverse_rows);
                }

                /** @brief Returns the gradient of a value @p centred on the mean of its channel. */
                template<typename T>
                [[nodiscard]] static T of(T dy, T centred, T gamma, T inv_std, T dgamma, T dbeta,
                                          T negative_inverse_rows)
                {
                    const T direct = gamma * inv_std;
                    const T hat_term = (direct * dgamma) * negative_inverse_rows;
                    const T mean_term = (direct * dbeta) * negative_inverse_rows;
                    return dy * direct + ((centred * inv_std) * hat_term + mean_term);
                }
            };

            /**
             * @brief Computes one NHWC element of the input gradient behind an activation.
             * @tparam Activation What follows the normalisation.
             */
            template<typename Activation>
            struct ActivatedInputGradient
            {
                std::size_t channels;  /**< The extent of the innermost axis. */
                Activation activation; /**< What follows the normalisation. */

                /** @brief Writes dx[i] from the gradient dz of the activation's result. */
                template<typename T>
                void operator()(std::size_t i, const T* dz, const T* x, const T* gamma,
                                const T* beta, const T* mean, const T* inv_std, const T* dgamma,
                                const T* dbeta, T* dx, T negative_inverse_rows) const
                {
                    const std::size_t c = i % channels;
                    const T centred = x[i] - mean[c];
                    const T y = centred * T(gamma[c] * inv_std[c]) + beta[c];
                    dx[i] = InputGradient::of(T(dz[i] * activation.slope(y)), centred, gamma[c],
                                              inv_std[c], dgamma[c], dbeta[c],
                                              negative_inverse_rows);
                }
            };
        } // namespace

        void record_batchnorm_apply(SushiBLAS::TaskRecorder& recorder,
                                    const SushiBLAS::Tensor& x, const BatchNormTerms& terms,
                                    SushiBLAS::Tensor& y, const char* task_name)
        {
            with_activation(terms.activation, [&](auto activation)
            {
                const NormaliseByChannel<decltype(activation)> normalise{channels_of(x),
                                                                         activation};
                SushiBLAS::IndexOps index(recorder);
                index.for_each(
                    static_cast<std::size_t>(x.num_elements),
                    bind_writes(bind_reads(normalise, read_as_element(x),
                                           read_as_element(terms.mean),
                                           read_as_element(terms.inv_std),
                                           read_as_element(terms.gamma),
                                           read_as_element(*terms.beta)),
                                write_as_element(y)),
                    SushiBLAS::OperationOptions{task_name, SushiRuntime::Determinism::Bitwise});
            });
        }

        void record_batchnorm_backward_dx(SushiBLAS::TaskRecorder& recorder,
                                          const SushiBLAS::Tensor& dy,
                                          const SushiBLAS::Tensor& x, const BatchNormTerms& terms,
                                          const SushiBLAS::Tensor& dgamma,
                                          const SushiBLAS::Tensor& dbeta, SushiBLAS::Tensor& dx,
                                          const char* task_name)
        {
            const std::size_t elements = static_cast<std::size_t>(x.num_elements);
            const ElementScalar share(-1.0 / static_cast<double>(rows_of(x)));
            const SushiBLAS::OperationOptions options{task_name,
                                                      SushiRuntime::Determinism::Bitwise};
            SushiBLAS::IndexOps index(recorder);
            with_activation(terms.activation, [&](auto activation)
            {
                if constexpr (decltype(activation)::K_READS_INPUT)
                    index.for_each(
                        elements,
                        bind_writes(bind_reads(bind_scalars(
                                                   ActivatedInputGradient<decltype(activation)>{
                                                       channels_of(x), activation},
                                                   share),
                                               read_as_element(dy), read_as_element(x),
                                               read_as_element(terms.gamma),
                                               read_as_element(*terms.beta),
                                               read_as_element(terms.mean),
                                               read_as_element(terms.inv_std),
                                               read_as_element(dgamma), read_as_element(dbeta)),
                                    write_as_element(dx)),
                        options);
                else
                    index.for_each(
                        elements,
                        bind_writes(bind_reads(bind_scalars(InputGradient{channels_of(x)}, share),
                                               read_as_element(dy), read_as_element(x),
                                               read_as_element(terms.gamma),
                                               read_as_element(terms.mean),
                                               read_as_element(terms.inv_std),
                                               read_as_element(dgamma), read_as_element(dbeta)),
                                    write_as_element(dx)),
                        options);
            });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
