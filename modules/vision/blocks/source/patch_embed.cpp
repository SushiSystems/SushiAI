/**************************************************************************/
/* patch_embed.cpp                                                        */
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
 * @file patch_embed.cpp
 * @brief Implements the trace, the shape rule and the model-file row of PatchEmbed.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/patch_embed.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "token_axes.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Names the keys only a "patch_embed" row holds. */
            constexpr std::string_view K_DIM_KEY = "dim";
            constexpr std::string_view K_PATCH_KEY = "patch";

            /** @brief Lists every key a "patch_embed" row accepts. */
            constexpr std::string_view K_PATCH_EMBED_KEYS[] = {
                K_DIM_KEY, K_PATCH_KEY, Detail::K_REGISTERS_KEY, Detail::K_NORM_KEY};

            /** @brief Returns [N, registers + T, D] with the register tokens before the patches. */
            [[nodiscard]] Result<Graph::ValueID> prepend_registers(PatchEmbed& layer,
                                                                   const NN::Trace& trace,
                                                                   Graph::ValueID tokens)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // Held by value: every emission below grows the value table.
                const Shape shape = builder.graph().value(tokens).shape;
                const DType dtype = builder.graph().value(tokens).dtype;
                const std::int64_t width = shape[2];

                SA_TRY_ASSIGN(const Graph::ValueID learnt,
                              layer.register_tokens.declare(
                                  builder, Shape{layer.registers, width},
                                  NN::ParameterRole::Embedding, Detail::projection_init(false),
                                  width, layer.registers, "register_tokens", dtype));
                const Graph::ValueID zeros =
                    builder.zeros(Shape{shape[0], layer.registers, width}, dtype);
                SA_TRY_ASSIGN(const Graph::ValueID copies,
                              builder.broadcast_add(zeros, learnt,
                                                    Graph::BroadcastSide::Trailing));
                SA_TRY_ASSIGN(const Graph::ValueID front, Detail::swap_token_axes(builder, copies));
                SA_TRY_ASSIGN(const Graph::ValueID back, Detail::swap_token_axes(builder, tokens));
                SA_TRY_ASSIGN(const Graph::ValueID joined,
                              Detail::join_columns(builder, front, back));
                SA_TRY_ASSIGN(const Graph::ValueID restored, Detail::swap_token_axes(builder, joined));

                return restored;
            }

            /** @brief Traces the tokens, or returns why the image does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_tokens(PatchEmbed& layer,
                                                              const NN::Trace& trace,
                                                              Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                const Shape shape = builder.graph().value(x).shape;
                const std::int64_t patch = layer.proj.geometry.kernel_h;
                SA_FAIL_IF(shape.rank() != 4 || shape[3] != layer.proj.in_channels ||
                               patch <= 0 || shape[1] % patch != 0 || shape[2] % patch != 0,
                           StatusCode::InvalidDescription,
                           "PatchEmbed needs a [N, H, W, {}] image with H and W multiples of {}; "
                           "got {}",
                           layer.proj.in_channels, patch, shape.to_string());

                const Graph::ValueID mapped = NN::trace_layer(layer.proj, trace, x);
                SA_TRY(trace.status());
                const std::int64_t count = (shape[1] / patch) * (shape[2] / patch);
                SA_TRY_ASSIGN(const Graph::ValueID flat,
                              builder.reshape(mapped, Shape{shape[0], count,
                                                            layer.proj.out_channels}));
                Graph::ValueID tokens = flat;
                if (layer.normalise)
                {
                    tokens = NN::trace_layer(layer.norm, trace, tokens);
                    SA_TRY(trace.status());
                }
                if (layer.registers == 0)
                    return tokens;

                return prepend_registers(layer, trace, tokens);
            }
        } // namespace

        PatchEmbed::PatchEmbed(const PatchEmbedOptions& options) noexcept
            : registers(options.registers),
              normalise(options.normalise),
              norm(options.dim, options.norm)
        {
            proj.in_channels = options.channels;
            proj.out_channels = options.dim;
            proj.geometry.kernel_h = options.patch;
            proj.geometry.kernel_w = options.patch;
            proj.geometry.stride_h = options.patch;
            proj.geometry.stride_w = options.patch;
        }

        Graph::ValueID PatchEmbed::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_tokens(*this, trace, x), x);
        }

        Result<Shape> PatchEmbed::output_shape(const Shape& input) const noexcept
        {
            const std::int64_t patch = proj.geometry.kernel_h;
            SA_FAIL_IF(input.rank() != 3 || input[2] != proj.in_channels || patch <= 0 ||
                           input[0] % patch != 0 || input[1] % patch != 0,
                       StatusCode::InvalidDescription,
                       "PatchEmbed needs a [H, W, {}] sample with H and W multiples of {}; got {}",
                       proj.in_channels, patch, input.to_string());

            const std::int64_t count = (input[0] / patch) * (input[1] / patch);

            return Shape{registers + count, proj.out_channels};
        }

        Result<std::unique_ptr<NN::Node>> make_patch_embed_node(NN::ShapeSpan inputs,
                                                                const Config::Value& attributes,
                                                                std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes,
                                               Detail::KeySpan(K_PATCH_EMBED_KEYS), context));
            SA_TRY_ASSIGN(const Shape input, Detail::read_feature_map(inputs, context));

            PatchEmbedOptions options;
            options.channels = input[2];
            SA_TRY_ASSIGN(options.dim,
                          Detail::read_positive_int(attributes, K_DIM_KEY, context));
            SA_TRY_ASSIGN(options.patch,
                          Detail::read_positive_int(attributes, K_PATCH_KEY, context));
            SA_TRY_ASSIGN(options.registers,
                          Detail::read_count_or(attributes, Detail::K_REGISTERS_KEY, context, 0));
            options.normalise = attributes.has(Detail::K_NORM_KEY);
            SA_TRY_ASSIGN(options.norm, Detail::read_norm_kind(attributes, context));

            return Detail::wrap_block(PatchEmbed(options), input);
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
