/**************************************************************************/
/* unflatten.cpp                                                          */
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
 * @file unflatten.cpp
 * @brief Implements the trace and the shape rule of the Unflatten layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/unflatten.hpp>

#include <cstdint>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>

#include "layer_factory.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key an "unflatten" layer accepts. */
            constexpr std::string_view K_UNFLATTEN_KEYS[] = {"height", "width", "channels"};

            /** @brief Returns InvalidDescription unless every extent of @p layer is positive. */
            [[nodiscard]] Status check_extents(const Unflatten& layer) noexcept
            {
                SA_FAIL_IF(layer.height <= 0 || layer.width <= 0 || layer.channels <= 0,
                           StatusCode::InvalidDescription,
                           "Unflatten needs positive extents; got height={} width={} channels={}",
                           layer.height, layer.width, layer.channels);

                return Status();
            }

            /**
             * @brief Counts the elements of one sample of @p layer.
             * @param layer A layer whose extents are positive.
             * @return height * width * channels.
             */
            int64_t count_sample_elements(const Unflatten& layer)
            {
                return layer.height * layer.width * layer.channels;
            }
        } // namespace

        Graph::Traced Unflatten::forward(const Graph::GraphBuilder& builder,
                                         const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);
            SA_TRY(builder.observe(check_extents(*this)));
            const int64_t elements = count_sample_elements(*this);

            const Graph::Value& value = builder.graph().value(x);
            SA_REFUSE_IF(builder, value.shape.rank() != 2,
                         "Unflatten needs a rank-2 [N, {}] input; got {}",
                         elements, value.shape.to_string());
            SA_REFUSE_IF(builder, value.shape[1] != elements,
                         "Unflatten({}, {}, {}) needs an input whose inner extent is {}; got {}",
                         height, width, channels, elements, value.shape.to_string());
            SA_REFUSE_IF(builder, value.layout != Graph::TensorLayout::NHWC,
                         "Unflatten needs an NHWC input; got {} tagged NCHW. Cross with "
                         "layout_convert first (CV-3).",
                         value.shape.to_string());

            // reshape() copies its operand's layout tag, which the check above fixed at NHWC.
            return builder.reshape(x, Shape{value.shape[0], height, width, channels});
        }

        Result<Shape> Unflatten::output_shape(const Shape& input) const noexcept
        {
            SA_TRY(check_extents(*this));
            const int64_t elements = count_sample_elements(*this);

            SA_FAIL_IF(input.rank() != 1 || input[0] != elements, StatusCode::InvalidDescription,
                       "Unflatten({}, {}, {}) needs a per-sample shape of [{}]; got {}",
                       height, width, channels, elements, input.to_string());

            return Shape{height, width, channels};
        }

        Result<std::unique_ptr<Layer>> make_unflatten(const Shape& input,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_UNFLATTEN_KEYS));

            Unflatten layer{};
            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.read_required("height", layer.height));
            SA_TRY(reader.read_required("width", layer.width));
            SA_TRY(reader.read_required("channels", layer.channels));

            return Detail::adapt_layer(layer, input, context);
        }

    } // namespace NN
} // namespace SushiAI
