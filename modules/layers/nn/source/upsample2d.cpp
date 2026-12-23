/**************************************************************************/
/* upsample2d.cpp                                                         */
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
 * @file upsample2d.cpp
 * @brief Implements the tracing and shape rule of the upsampling layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/upsample2d.hpp>

#include <string>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>

#include "layer_factory.hpp"

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Lists every key an "upsample" layer accepts. */
            constexpr std::string_view K_UPSAMPLE_KEYS[] = {"scale", "mode"};

            /**
             * @brief Computes the extents the scale of @p layer yields over @p sample.
             * @param sample A per-sample shape.
             * @return The scaled height and width, or InvalidDescription for anything but an
             *         [H, W, C] shape that the scale can take.
             */
            [[nodiscard]] Result<Graph::SpatialExtents> scale_extents(const Upsample2d& layer,
                                                                      const Shape& sample) noexcept
            {
                SA_FAIL_IF(sample.rank() != 3, StatusCode::InvalidDescription,
                           "Upsample2d needs a per-sample shape of [H, W, C]; got {}",
                           sample.to_string());

                Result<Graph::SpatialExtents> extents =
                    Graph::upsampled_extents(sample[0], sample[1], layer.scale, layer.scale);
                if (!extents.has_value())
                    return SA_ANNOTATE(extents.status(),
                                       "Upsample2d needs a scale its per-sample shape can take; "
                                       "got {} with scale={}",
                                       sample.to_string(), layer.scale);

                return extents;
            }
        } // namespace

        Result<Upsample2d::Mode> Upsample2d::mode_from_name(std::string_view name) noexcept
        {
            if (name == K_NEAREST_NAME)
                return Mode::Nearest;

            SA_FAIL_IF(name != K_BILINEAR_NAME, StatusCode::InvalidDescription,
                       "Upsample2d knows the modes '{}' and '{}'; got '{}'", K_NEAREST_NAME,
                       K_BILINEAR_NAME, name);

            return Mode::Bilinear;
        }

        Graph::Traced Upsample2d::forward(const Graph::GraphBuilder& builder,
                                          const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            const Shape& image = builder.graph().value(x).shape;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "Upsample2d needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());
            SA_TRY(builder.observe(scale_extents(*this, Shape{image[1], image[2], image[3]})));

            if (mode == Mode::Bilinear)
                return builder.upsample2d_bilinear(x, scale, scale);

            return builder.upsample2d(x, scale, scale);
        }

        Result<Shape> Upsample2d::output_shape(const Shape& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::SpatialExtents scaled, scale_extents(*this, input));

            return Shape{scaled.height, scaled.width, input[2]};
        }

        Result<std::unique_ptr<Layer>> make_upsample(const Shape& input,
                                                     const Config::Value& attributes,
                                                     std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_UPSAMPLE_KEYS));

            Upsample2d layer{};
            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.read_optional("scale", layer.scale));

            if (reader.has("mode"))
            {
                std::string name;
                SA_TRY(reader.read_optional("mode", name));
                SA_TRY_ASSIGN(layer.mode, Upsample2d::mode_from_name(name));
            }

            return Detail::adapt_layer(layer, input, context);
        }

    } // namespace NN
} // namespace SushiAI
