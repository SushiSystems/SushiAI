/**************************************************************************/
/* convolution.cpp                                                        */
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
 * @file convolution.cpp
 * @brief Implements the host rules of the fused convolutions, their gradients and COL2IM.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <SushiAI/shape/shape.hpp>

#include "rules.hpp"


#include "mish_value.hpp"

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds the rows and columns of windows over an image. */
                struct WindowGrid
                {
                    std::int64_t height = 0; /**< Rows of windows. */
                    std::int64_t width = 0;  /**< Columns of windows. */
                };

                /** @brief Returns the grid in slots 8 and 9 of the node. */
                WindowGrid grid_of(const HostNodeContext& context)
                {
                    return WindowGrid{context.attribute_int(8), context.attribute_int(9)};
                }

                /**
                 * @brief Calls @p visit(window, element, pixel) for each element of each window
                 *        that lies inside the NHWC @p image, in ascending order.
                 *
                 * `element` counts a window's taps by row, column and channel, and `pixel` is an
                 * index into the image.
                 */
                template<typename Visit>
                void visit_windows(const HostNodeContext& context, const Shape& image,
                                   const WindowGrid& grid, Visit&& visit)
                {
                    const std::int64_t kernel_h = context.attribute_int(0);
                    const std::int64_t kernel_w = context.attribute_int(1);
                    const std::int64_t channels = image[3];
                    std::int64_t window = 0;
                    for (std::int64_t n = 0; n < image[0]; ++n)
                        for (std::int64_t h = 0; h < grid.height; ++h)
                            for (std::int64_t w = 0; w < grid.width; ++w, ++window)
                                for (std::int64_t tap = 0; tap < kernel_h * kernel_w; ++tap)
                                {
                                    const std::int64_t row =
                                        h * context.attribute_int(2) - context.attribute_int(6)
                                        + tap / kernel_w * context.attribute_int(4);
                                    const std::int64_t column =
                                        w * context.attribute_int(3) - context.attribute_int(7)
                                        + tap % kernel_w * context.attribute_int(5);
                                    if (row < 0 || row >= image[1] || column < 0
                                        || column >= image[2])
                                        continue;

                                    for (std::int64_t c = 0; c < channels; ++c)
                                        visit(static_cast<std::size_t>(window),
                                              static_cast<std::size_t>(tap * channels + c),
                                              static_cast<std::size_t>(
                                                  ((n * image[1] + row) * image[2] + column)
                                                      * channels + c));
                                }
                }

                /** @brief Writes the convolution and its bias, each output through @p finish. */
                template<typename Finish>
                Status convolve(const HostNodeContext& context, Finish&& finish)
                {
                    const Shape& out = context.output_value(0).shape;
                    const std::size_t filters = static_cast<std::size_t>(out[3]);
                    const std::size_t taps = static_cast<std::size_t>(context.input_shape(1)[1]);
                    const std::vector<double>& x = context.input(0);
                    const std::vector<double>& bank = context.input(1);
                    std::vector<double>& y = context.output(0);

                    for (std::size_t at = 0; at < y.size(); ++at)
                        y[at] = context.input_count() > 2 ? context.input(2)[at % filters] : 0.0;

                    visit_windows(context, context.input_shape(0), WindowGrid{out[1], out[2]},
                                  [&](std::size_t window, std::size_t element, std::size_t pixel)
                                  {
                                      for (std::size_t f = 0; f < filters; ++f)
                                          y[window * filters + f] +=
                                              x[pixel] * bank[f * taps + element];
                                  });

                    for (double& value : y)
                        value = finish(value);
                    return Status();
                }
            } // namespace

            Status host_convolution(const HostNodeContext& context) noexcept
            {
                return convolve(context, [](double value) { return value; });
            }

            Status host_convolution_silu(const HostNodeContext& context) noexcept
            {
                return convolve(context,
                                [](double value) { return value / (1.0 + std::exp(-value)); });
            }

            Status host_convolution_mish(const HostNodeContext& context) noexcept
            {
                return convolve(context, mish_value);
            }

            Status host_convolution_leaky_relu(const HostNodeContext& context) noexcept
            {
                const double slope = context.node().attributes.get(8);
                return convolve(context, [slope](double value)
                                { return value > 0.0 ? value : slope * value; });
            }

            Status host_convolution_backward_input(const HostNodeContext& context) noexcept
            {
                const std::size_t filters = static_cast<std::size_t>(context.input_shape(1)[0]);
                const std::size_t taps = static_cast<std::size_t>(context.input_shape(1)[1]);
                const std::vector<double>& dy = context.input(0);
                const std::vector<double>& bank = context.input(1);
                std::vector<double>& dx = context.output(0);

                visit_windows(context, context.output_value(0).shape, grid_of(context),
                              [&](std::size_t window, std::size_t element, std::size_t pixel)
                              {
                                  for (std::size_t f = 0; f < filters; ++f)
                                      dx[pixel] += dy[window * filters + f]
                                                 * bank[f * taps + element];
                              });
                return Status();
            }

            Status host_convolution_backward_weight(const HostNodeContext& context) noexcept
            {
                const Shape& bank = context.output_value(0).shape;
                const std::size_t filters = static_cast<std::size_t>(bank[0]);
                const std::size_t taps = static_cast<std::size_t>(bank[1]);
                const std::vector<double>& dy = context.input(0);
                const std::vector<double>& x = context.input(1);
                std::vector<double>& dweights = context.output(0);

                visit_windows(context, context.input_shape(1), grid_of(context),
                              [&](std::size_t window, std::size_t element, std::size_t pixel)
                              {
                                  for (std::size_t f = 0; f < filters; ++f)
                                      dweights[f * taps + element] +=
                                          dy[window * filters + f] * x[pixel];
                              });
                return Status();
            }

            Status host_col2im(const HostNodeContext& context) noexcept
            {
                const std::size_t taps = static_cast<std::size_t>(context.input_shape(0)[1]);
                const std::vector<double>& cols = context.input(0);
                std::vector<double>& image = context.output(0);

                visit_windows(context, context.output_value(0).shape, grid_of(context),
                              [&](std::size_t window, std::size_t element, std::size_t pixel)
                              { image[pixel] += cols[window * taps + element]; });
                return Status();
            }
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
