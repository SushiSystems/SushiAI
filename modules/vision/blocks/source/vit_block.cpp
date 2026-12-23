/**************************************************************************/
/* vit_block.cpp                                                          */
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
 * @file vit_block.cpp
 * @brief Implements the construction, the trace and the model-file row of ViTBlock.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/vit_block.hpp>

#include <string>
#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Names the keys only a "vit_block" row holds. */
            constexpr std::string_view K_HEADS_KEY = "heads";
            constexpr std::string_view K_HIDDEN_KEY = "hidden";
            constexpr std::string_view K_FEED_FORWARD_KEY = "feed_forward";
            constexpr std::string_view K_QKV_BIAS_KEY = "qkv_bias";
            constexpr std::string_view K_QK_NORM_KEY = "qk_norm";
            constexpr std::string_view K_ROTARY_KEY = "rotary";
            constexpr std::string_view K_GRID_WIDTH_KEY = "grid_width";

            /** @brief Lists every key a "vit_block" row accepts. */
            constexpr std::string_view K_VIT_KEYS[] = {
                K_HEADS_KEY,     K_HIDDEN_KEY,          K_FEED_FORWARD_KEY,
                Detail::K_NORM_KEY, K_QKV_BIAS_KEY,     K_QK_NORM_KEY,
                K_ROTARY_KEY,    Detail::K_REGISTERS_KEY, K_GRID_WIDTH_KEY,
                Detail::K_LAYER_SCALE_KEY, Detail::K_DROP_PATH_KEY};

            /** @brief Holds the MLP width over the token width of a row that states none. */
            constexpr std::int64_t K_MLP_RATIO = 4;

            /** @brief Returns the width a row without "hidden" reads: 4 * dim, or 8/3 for SwiGLU. */
            [[nodiscard]] std::int64_t default_hidden(std::int64_t dim, TokenFeedForwardKind kind)
            {
                if (kind == TokenFeedForwardKind::SwiGlu)
                    return (dim * 2 * K_MLP_RATIO) / 3;

                return dim * K_MLP_RATIO;
            }

            /** @brief Reads the feed-forward kind; InvalidDescription for another name. */
            [[nodiscard]] Result<TokenFeedForwardKind> read_feed_forward(
                const Config::Value& attributes, std::string_view context)
            {
                SA_TRY_ASSIGN(const std::string name,
                              Detail::read_name_or(attributes, K_FEED_FORWARD_KEY, context, "mlp"));
                if (name == "mlp")
                    return TokenFeedForwardKind::Gelu;

                SA_FAIL_IF(name != "swiglu", StatusCode::InvalidDescription,
                           "{} '{}' is \"mlp\" or \"swiglu\"; got \"{}\"", context,
                           K_FEED_FORWARD_KEY, name);

                return TokenFeedForwardKind::SwiGlu;
            }

            /** @brief Reads the widths, the heads and the two layer kinds of a row. */
            [[nodiscard]] Result<ViTBlockOptions> read_widths(const Config::Value& attributes,
                                                              std::string_view context,
                                                              std::int64_t dim)
            {
                ViTBlockOptions options;
                options.dim = dim;
                SA_TRY_ASSIGN(options.heads,
                              Detail::read_positive_int(attributes, K_HEADS_KEY, context));
                SA_TRY(check_token_heads(options.dim, options.heads));
                SA_TRY_ASSIGN(options.feed_forward, read_feed_forward(attributes, context));
                SA_TRY_ASSIGN(options.hidden,
                              Detail::read_positive_int_or(
                                  attributes, K_HIDDEN_KEY, context,
                                  default_hidden(dim, options.feed_forward)));
                SA_TRY_ASSIGN(options.norm, Detail::read_norm_kind(attributes, context));

                return options;
            }

            /** @brief Reads every key of a row into the options of its block. */
            [[nodiscard]] Result<ViTBlockOptions> read_options(const Config::Value& attributes,
                                                               std::string_view context,
                                                               std::int64_t dim)
            {
                SA_TRY_ASSIGN(ViTBlockOptions options, read_widths(attributes, context, dim));
                SA_TRY_ASSIGN(options.qkv_bias,
                              Detail::read_bool_or(attributes, K_QKV_BIAS_KEY, context, true));
                SA_TRY_ASSIGN(options.qk_norm,
                              Detail::read_bool_or(attributes, K_QK_NORM_KEY, context, false));
                SA_TRY_ASSIGN(options.rotary,
                              Detail::read_bool_or(attributes, K_ROTARY_KEY, context, true));
                SA_TRY_ASSIGN(options.registers,
                              Detail::read_count_or(attributes, Detail::K_REGISTERS_KEY, context,
                                                    0));
                SA_TRY_ASSIGN(options.grid_width,
                              Detail::read_count_or(attributes, K_GRID_WIDTH_KEY, context, 0));
                SA_TRY_ASSIGN(options.layer_scale,
                              Detail::read_real_or(attributes, Detail::K_LAYER_SCALE_KEY, context,
                                                   NN::K_LAYER_SCALE_INIT));
                SA_TRY_ASSIGN(options.drop_path, Detail::read_drop_rate(attributes, context));

                return options;
            }
        } // namespace

        ViTBlock::ViTBlock(const ViTBlockOptions& options) noexcept
            : norm1(options.dim, options.norm),
              attn(options.dim, options.heads, options.qkv_bias),
              norm2(options.dim, options.norm),
              mlp(options.dim, options.hidden, options.feed_forward)
        {
            attn.qk_norm = options.qk_norm;
            attn.rotary = options.rotary;
            attn.positions.registers = options.registers;
            attn.positions.grid_width = options.grid_width;
            ls1.dim = options.dim;
            ls1.init_value = options.layer_scale;
            ls2.dim = options.dim;
            ls2.init_value = options.layer_scale;
            drop_path.rate = options.drop_path;
        }

        Graph::ValueID ViTBlock::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            const Graph::GraphBuilder& builder = trace.builder();
            Graph::ValueID branch = NN::trace_layer(norm1, trace, x);
            branch = NN::trace_layer(attn, trace, branch);
            branch = NN::trace_layer(ls1, trace, branch);
            branch = NN::trace_layer(drop_path, trace, branch);
            const Graph::ValueID attended = trace.value_or_fail(builder.add(x, branch), x);

            branch = NN::trace_layer(norm2, trace, attended);
            branch = NN::trace_layer(mlp, trace, branch);
            branch = NN::trace_layer(ls2, trace, branch);
            branch = NN::trace_layer(drop_path, trace, branch);

            return trace.value_or_fail(builder.add(attended, branch), attended);
        }

        Result<Shape> ViTBlock::output_shape(const Shape& input) const noexcept
        {
            return attn.output_shape(input);
        }

        Result<std::unique_ptr<NN::Node>> make_vit_block_node(NN::ShapeSpan inputs,
                                                              const Config::Value& attributes,
                                                              std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_VIT_KEYS), context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() != 2, StatusCode::InvalidDescription,
                       "{} reads one [tokens, width] input, but it was given {} inputs of another "
                       "shape",
                       context, inputs.size());
            const Shape input = inputs[0];
            SA_TRY_ASSIGN(const ViTBlockOptions options,
                          read_options(attributes, context, input[1]));

            ViTBlock block(options);
            if (options.rotary)
            {
                SA_TRY(block.attn.positions
                           .columns_of(input[0], options.dim / options.heads)
                           .status());
            }

            return Detail::wrap_block(std::move(block), input);
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
