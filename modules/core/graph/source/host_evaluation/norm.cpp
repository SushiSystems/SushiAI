/**************************************************************************/
/* norm.cpp                                                               */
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
 * @file norm.cpp
 * @brief Defines the host rules of the row-wise log-softmax and the normalisations.
 * @author Mustafa Garip
 */

#include "rules.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
#include <SushiAI/shape/shape.hpp>

#include "mish_value.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Holds the slot of the slope of a leaky ReLU behind a batch normalisation. */
            constexpr std::size_t K_NORM_SLOPE_SLOT = 1;

            /** @brief Returns the derivative of the SiLU at @p x. */
            [[nodiscard]] double silu_slope(double x)
            {
                const double sigmoid = 1.0 / (1.0 + std::exp(-x));
                return sigmoid + x * sigmoid * (1.0 - sigmoid);
            }

            /** @brief Names the operands of the gradient of one batch normalisation. */
            struct NormGradientOperands
            {
                const std::vector<double>& mean;    /**< The mean of each channel. */
                const std::vector<double>& inv_std; /**< One over the deviation of each. */
                const std::vector<double>* beta;    /**< The shifts; null without an activation. */
            };

            /**
             * @brief Writes dx, dgamma and dbeta of the node's batch normalisation.
             * @param slope Callable `(double y) -> double`, the derivative of what follows it.
             */
            template<typename Slope>
            [[nodiscard]] Status write_norm_gradients(const Detail::HostNodeContext& context,
                                                      const NormGradientOperands& operands,
                                                      const Slope& slope)
            {
                const std::vector<double>& dz = context.input(0);
                const std::vector<double>& x = context.input(1);
                const std::vector<double>& gamma = context.input(2);
                const std::size_t channels = gamma.size();
                const std::size_t rows = x.size() / channels;
                std::vector<double>& dx = context.output(0);

                for (std::size_t c = 0; c < channels; ++c)
                {
                    const double shift = operands.beta != nullptr ? (*operands.beta)[c] : 0.0;
                    const double scale = gamma[c] * operands.inv_std[c];
                    const auto normalised = [&](std::size_t at)
                    { return (x[at] - operands.mean[c]) * operands.inv_std[c]; };
                    const auto gradient = [&](std::size_t at)
                    { return dz[at] * slope(normalised(at) * gamma[c] + shift); };

                    double sum = 0.0;
                    double product = 0.0;
                    for (std::size_t at = c; at < x.size(); at += channels)
                    {
                        sum += gradient(at);
                        product += gradient(at) * normalised(at);
                    }
                    for (std::size_t at = c; at < x.size(); at += channels)
                        dx[at] = scale
                               * (gradient(at)
                                  - (sum + normalised(at) * product) / static_cast<double>(rows));

                    context.output(1)[c] = product;
                    context.output(2)[c] = sum;
                }

                return Status();
            }
        } // namespace

        namespace Detail
        {
            Status host_log_softmax(const HostNodeContext& context) noexcept
            {
                const std::vector<double>& x = context.input(0);
                const std::size_t width = static_cast<std::size_t>(context.input_shape(0)[1]);
                std::vector<double>& y = context.output(0);

                for (std::size_t start = 0; start < x.size(); start += width)
                {
                    const auto row = x.begin() + static_cast<std::ptrdiff_t>(start);
                    const double largest =
                        *std::max_element(row, row + static_cast<std::ptrdiff_t>(width));
                    double sum = 0.0;
                    for (std::size_t c = 0; c < width; ++c)
                        sum += std::exp(x[start + c] - largest);

                    const double shift = largest + std::log(sum);
                    for (std::size_t c = 0; c < width; ++c)
                        y[start + c] = x[start + c] - shift;
                }

                return Status();
            }

            Status host_layer_norm(const HostNodeContext& context) noexcept
            {
                const std::vector<double>& x = context.input(0);
                const std::vector<double>& gamma = context.input(1);
                const std::vector<double>& beta = context.input(2);
                const double epsilon = context.node().attributes.get(0);
                const std::size_t width = gamma.size();
                std::vector<double>& y = context.output(0);
                std::vector<double>& means = context.output(1);
                std::vector<double>& inv_stds = context.output(2);

                for (std::size_t row = 0; row < means.size(); ++row)
                {
                    const std::size_t start = row * width;
                    double mean = 0.0;
                    for (std::size_t c = 0; c < width; ++c)
                        mean += x[start + c];

                    mean /= static_cast<double>(width);
                    double variance = 0.0;
                    for (std::size_t c = 0; c < width; ++c)
                        variance += (x[start + c] - mean) * (x[start + c] - mean);

                    variance /= static_cast<double>(width);
                    const double inv_std = 1.0 / std::sqrt(variance + epsilon);
                    for (std::size_t c = 0; c < width; ++c)
                        y[start + c] = (x[start + c] - mean) * inv_std * gamma[c] + beta[c];

                    means[row] = mean;
                    inv_stds[row] = inv_std;
                }

                return Status();
            }

            Status host_batchnorm2d(const HostNodeContext& context) noexcept
            {
                const std::vector<double>& x = context.input(0);
                const std::vector<double>& gamma = context.input(1);
                const std::vector<double>& beta = context.input(2);
                const double epsilon = context.node().attributes.get(0);
                const std::size_t channels = gamma.size();
                const std::size_t rows = x.size() / channels;
                std::vector<double>& y = context.output(0);
                std::vector<double>& means = context.output(1);
                std::vector<double>& inv_stds = context.output(2);
                std::vector<double>& variances = context.output(3);

                for (std::size_t c = 0; c < channels; ++c)
                {
                    double mean = 0.0;
                    for (std::size_t row = 0; row < rows; ++row)
                        mean += x[row * channels + c];

                    mean /= static_cast<double>(rows);
                    double variance = 0.0;
                    for (std::size_t row = 0; row < rows; ++row)
                    {
                        const double centred = x[row * channels + c] - mean;
                        variance += centred * centred;
                    }

                    // The variance is biased and has no epsilon; only inv_std carries it.
                    variance /= static_cast<double>(rows);
                    const double inv_std = 1.0 / std::sqrt(variance + epsilon);
                    for (std::size_t row = 0; row < rows; ++row)
                        y[row * channels + c] =
                            (x[row * channels + c] - mean) * inv_std * gamma[c] + beta[c];

                    means[c] = mean;
                    inv_stds[c] = inv_std;
                    variances[c] = variance;
                }

                return Status();
            }

            Status host_batchnorm2d_silu(const HostNodeContext& context) noexcept
            {
                SA_TRY(host_batchnorm2d(context));
                for (double& y : context.output(0))
                    y = y / (1.0 + std::exp(-y));
                return Status();
            }

            Status host_batchnorm2d_mish(const HostNodeContext& context) noexcept
            {
                SA_TRY(host_batchnorm2d(context));
                for (double& y : context.output(0))
                    y = mish_value(y);
                return Status();
            }

            Status host_batchnorm2d_leaky_relu(const HostNodeContext& context) noexcept
            {
                SA_TRY(host_batchnorm2d(context));
                const double below = context.node().attributes.get(K_NORM_SLOPE_SLOT);
                for (double& y : context.output(0))
                    y = y > 0.0 ? y : y * below;
                return Status();
            }

            Status host_batchnorm2d_backward(const HostNodeContext& context) noexcept
            {
                return write_norm_gradients(context, {context.input(3), context.input(4), nullptr},
                                            [](double) { return 1.0; });
            }

            Status host_batchnorm2d_silu_backward(const HostNodeContext& context) noexcept
            {
                return write_norm_gradients(
                    context, {context.input(4), context.input(5), &context.input(3)}, silu_slope);
            }

            Status host_batchnorm2d_mish_backward(const HostNodeContext& context) noexcept
            {
                return write_norm_gradients(
                    context, {context.input(4), context.input(5), &context.input(3)}, mish_slope);
            }

            Status host_batchnorm2d_leaky_relu_backward(const HostNodeContext& context) noexcept
            {
                const double below = context.node().attributes.get(K_NORM_SLOPE_SLOT);
                return write_norm_gradients(
                    context, {context.input(4), context.input(5), &context.input(3)},
                    [below](double y) { return y > 0.0 ? 1.0 : below; });
            }

            Status host_batchnorm_fold(const HostNodeContext& context) noexcept
            {
                const std::vector<double>& gamma = context.input(0);
                const std::vector<double>& beta = context.input(1);
                const std::vector<double>& mean = context.input(2);
                const std::vector<double>& variance = context.input(3);
                const double epsilon = context.node().attributes.get(0);
                std::vector<double>& scale = context.output(0);
                std::vector<double>& shift = context.output(1);

                for (std::size_t c = 0; c < gamma.size(); ++c)
                {
                    scale[c] = gamma[c] / std::sqrt(variance[c] + epsilon);
                    shift[c] = beta[c] - mean[c] * scale[c];
                }

                return Status();
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
