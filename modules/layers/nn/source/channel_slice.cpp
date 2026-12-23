/**************************************************************************/
/* channel_slice.cpp                                                      */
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
 * @file channel_slice.cpp
 * @brief Implements the tracing and shape rule of the channel slicing layer.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/channel_slice.hpp>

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
            /** @brief Lists every key a "slice_channels" layer accepts. */
            constexpr std::string_view K_SLICE_CHANNELS_KEYS[] = {"offset", "count"};

            /**
             * @brief Checks that @p layer keeps a non-empty range of the channels of @p sample.
             * @param layer The layer whose offset and count are checked.
             * @param sample A per-sample shape.
             * @return InvalidDescription for anything but an [H, W, C] shape, or for a range
             *         that does not fit its channels.
             */
            [[nodiscard]] Status check_range(const ChannelSlice& layer,
                                             const Shape& sample) noexcept
            {
                SA_FAIL_IF(sample.rank() != 3, StatusCode::InvalidDescription,
                           "ChannelSlice needs a per-sample shape of [H, W, C]; got {}",
                           sample.to_string());

                const int64_t channels = sample[2];
                // offset <= channels is tested first, so channels - offset cannot overflow.
                SA_FAIL_IF(layer.offset < 0 || layer.count <= 0 || layer.offset > channels
                               || layer.count > channels - layer.offset,
                           StatusCode::InvalidDescription,
                           "ChannelSlice needs 0 <= offset and 0 < count inside the channels; "
                           "got offset={}, count={} for {} channels",
                           layer.offset, layer.count, channels);

                return Status();
            }
        } // namespace

        Graph::Traced ChannelSlice::forward(const Graph::GraphBuilder& builder,
                                            const Graph::Traced& input) const noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID x, input);

            const Shape& image = builder.graph().value(x).shape;
            SA_REFUSE_IF(builder, image.rank() != 4,
                         "ChannelSlice needs a rank-4 [N, H, W, C] input; got {}",
                         image.to_string());
            SA_TRY(builder.observe(check_range(*this, Shape{image[1], image[2], image[3]})));

            return builder.slice_channels(x, offset, count);
        }

        Result<Shape> ChannelSlice::output_shape(const Shape& input) const noexcept
        {
            SA_TRY(check_range(*this, input));

            return Shape{input[0], input[1], count};
        }

        Result<std::unique_ptr<Layer>> make_slice_channels(const Shape& input,
                                                           const Config::Value& attributes,
                                                           std::string_view context) noexcept
        {
            SA_TRY(attributes.reject_unknown_keys(context, K_SLICE_CHANNELS_KEYS));

            ChannelSlice layer{};
            const Config::SectionReader reader(attributes, context);
            SA_TRY(reader.read_required("offset", layer.offset));
            SA_TRY(reader.read_required("count", layer.count));

            return Detail::adapt_layer(layer, input, context);
        }

    } // namespace NN
} // namespace SushiAI
