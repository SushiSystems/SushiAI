/**************************************************************************/
/* window_attributes.cpp                                                  */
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

/**
 * @file window_attributes.cpp
 * @brief Implements the readers of the 2-D window a convolution or pooling row states.
 * @author Mustafa Garip
 */

#include "window_attributes.hpp"

#include <string>
#include <vector>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace Detail
        {
            namespace
            {
                /**
                 * @brief Reads a window setting spelled as an integer or as a [h, w] array.
                 * @param what Names the value in a diagnostic, "layer 3 'conv2d' 'kernel'".
                 * @return The pair, with an integer filling both axes; InvalidDescription for
                 *         any other spelling.
                 */
                Result<AxisPair> parse_axis_pair(const Config::Value& value,
                                                 const std::string& what)
                {
                    if (value.kind() == Config::Kind::Int)
                    {
                        SA_TRY_ASSIGN(const std::int64_t both, value.as_int(what));
                        return AxisPair{both, both};
                    }

                    SA_FAIL_IF(value.kind() != Config::Kind::Array,
                               StatusCode::InvalidDescription,
                               "{} must be an integer or a two-entry [h, w] array, but it is {}",
                               what, Config::kind_name(value.kind()));

                    SA_TRY_ASSIGN(const std::vector<Config::Value>& entries, value.as_array(what));
                    SA_FAIL_IF(entries.size() != 2, StatusCode::InvalidDescription,
                               "{} must be an integer or a two-entry [h, w] array, but its array "
                               "holds {} entries",
                               what, entries.size());

                    SA_TRY_ASSIGN(const std::int64_t height, entries[0].as_int(what + "[0]"));
                    SA_TRY_ASSIGN(const std::int64_t width, entries[1].as_int(what + "[1]"));
                    return AxisPair{height, width};
                }
            } // namespace

            Result<AxisPair> read_axis_pair(const Config::Value& attributes, std::string_view key,
                                            std::string_view context)
            {
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(key, context));
                return parse_axis_pair(stated, Config::member_of(context, key));
            }

            Result<AxisPair> read_axis_pair_or(const Config::Value& attributes,
                                               std::string_view key, std::string_view context,
                                               AxisPair fallback)
            {
                if (!attributes.has(key))
                    return fallback;

                return read_axis_pair(attributes, key, context);
            }

            Graph::ConvGeometry make_geometry(AxisPair kernel, AxisPair stride, AxisPair padding,
                                              AxisPair dilation) noexcept
            {
                Graph::ConvGeometry geometry;
                geometry.kernel_h = kernel.h;
                geometry.kernel_w = kernel.w;
                geometry.stride_h = stride.h;
                geometry.stride_w = stride.w;
                geometry.dilation_h = dilation.h;
                geometry.dilation_w = dilation.w;
                geometry.pad_top = padding.h;
                geometry.pad_left = padding.w;
                return geometry;
            }

            Result<Graph::ConvGeometry> read_pool_geometry(const Config::Value& attributes,
                                                           std::string_view context)
            {
                SA_TRY_ASSIGN(const AxisPair kernel, read_axis_pair(attributes, "kernel", context));
                SA_TRY_ASSIGN(const AxisPair stride,
                              read_axis_pair_or(attributes, "stride", context, kernel));
                SA_TRY_ASSIGN(const AxisPair padding,
                              read_axis_pair_or(attributes, "padding", context, AxisPair{0, 0}));

                return make_geometry(kernel, stride, padding, AxisPair{1, 1});
            }
        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
