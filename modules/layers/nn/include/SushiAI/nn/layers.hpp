/**************************************************************************/
/* layers.hpp                                                             */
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
 * @file layers.hpp
 * @brief Declares core neural network layers that trace into graph IR.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace Config
    {
        class Value;
    } // namespace Config

    namespace NN
    {
        class Layer;

        /**
         * @struct Linear
         * @brief Represents an affine transformation: Y = X * W^T + b.
         */
        struct Linear
        {
            /** @brief Input features per sample. */
            int64_t in_features = 0;

            /** @brief Output features per sample. */
            int64_t out_features = 0;

            /** @brief Whether to add a learnable bias. */
            bool use_bias = true;

            /** @brief The [out_features, in_features] weight. */
            Parameter weight{};

            /** @brief The [out_features] bias; undeclared when use_bias is false. */
            Parameter bias{};

            /** @brief The fill of the weight; fan-scaled unless a model states another. */
            ParameterInit weight_init = ParameterInit::fan_scaled();

            /** @brief The weight adapter a training run attaches; empty otherwise. */
            AdapterSlot adapter{};

            /** @brief This layer's parameters, for the generic walk. */
            static constexpr auto fields() noexcept
            {
                return std::tuple{
                    field("weight", &Linear::weight),
                    field("bias", &Linear::bias),
                    inline_child(&Linear::adapter),
                };
            }

            /**
             * @brief Traces the layer, declaring its parameters on first call.
             * @param builder Where the nodes go.
             * @param input An [N, in_features] input.
             * @return The [N, out_features] result, the failure of @p input, or
             *         InvalidDescription for non-positive feature counts or an input whose
             *         inner extent is not in_features.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder, const Graph::Traced& input) noexcept;

            /**
             * @brief Traces the layer in the mode of @p trace, which its adapter reads.
             * @return The [N, out_features] result; meaningless once trace.status() fails.
             */
            Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept;

            /**
             * @brief Returns the per-sample shape forward() produces, [out_features].
             * @param input The per-sample input shape; must be [in_features].
             * @return [out_features], or InvalidDescription for non-positive feature counts or
             *         another @p input.
             */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        /**
         * @struct ReLU
         * @brief max(0, x), elementwise.
         */
        struct ReLU
        {
            /** @brief No parameters. */
            static constexpr auto fields() noexcept { return std::tuple<>{}; }

            /**
             * @brief Traces the activation.
             * @param builder Where the node goes.
             * @param input The input.
             * @return The result, or the failure of @p input.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept
            {
                return builder.relu(input);
            }

            /** @brief Returns the per-sample shape forward() produces, which is @p input. */
            Result<Shape> output_shape(const Shape& input) const noexcept
            {
                return input;
            }
        };

        /**
         * @struct GELU
         * @brief The Gaussian error linear unit, tanh approximation.
         */
        struct GELU
        {
            /** @brief No parameters. */
            static constexpr auto fields() noexcept { return std::tuple<>{}; }

            /**
             * @brief Traces the activation.
             * @param builder Where the node goes.
             * @param input The input.
             * @return The result, or the failure of @p input.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept
            {
                return builder.gelu(input);
            }

            /** @brief Returns the per-sample shape forward() produces, which is @p input. */
            Result<Shape> output_shape(const Shape& input) const noexcept
            {
                return input;
            }
        };

        /**
         * @struct Tanh
         * @brief The hyperbolic tangent, elementwise.
         */
        struct Tanh
        {
            /** @brief No parameters. */
            static constexpr auto fields() noexcept { return std::tuple<>{}; }

            /**
             * @brief Traces the activation.
             * @param builder Where the node goes.
             * @param input The input.
             * @return The result, or the failure of @p input.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept
            {
                return builder.tanh(input);
            }

            /** @brief Returns the per-sample shape forward() produces, which is @p input. */
            Result<Shape> output_shape(const Shape& input) const noexcept
            {
                return input;
            }
        };

        /**
         * @struct Sigmoid
         * @brief The logistic sigmoid, elementwise.
         */
        struct Sigmoid
        {
            /** @brief No parameters. */
            static constexpr auto fields() noexcept { return std::tuple<>{}; }

            /**
             * @brief Traces the activation.
             * @param builder Where the node goes.
             * @param input The input.
             * @return The result, or the failure of @p input.
             */
            Graph::Traced forward(const Graph::GraphBuilder& builder,
                                  const Graph::Traced& input) const noexcept
            {
                return builder.sigmoid(input);
            }

            /** @brief Returns the per-sample shape forward() produces, which is @p input. */
            Result<Shape> output_shape(const Shape& input) const noexcept
            {
                return input;
            }
        };

        /**
         * @class Sequential
         * @brief Applies layers in sequence and indexes parameter paths.
         * @tparam Ls Module types in forward application order.
         */
        template<typename... Ls>
        class Sequential
        {
            public:
                static_assert((!Detail::HasHalfModalPair<Ls> && ...),
                              "A type in a Sequential has one of trace_training and "
                              "trace_evaluation and lacks the other. A layer whose emission "
                              "depends on the mode states both. Check the layer named in the "
                              "instantiation below, not this line.");

                static_assert((!Detail::HasModalMemberAndForward<Ls> && ...),
                              "A type in a Sequential has trace_training or trace_evaluation "
                              "and a forward as well, so which of them traces it is unstated. "
                              "A modal layer has the pair and no forward. Check the layer named "
                              "in the instantiation below, not this line.");

                static_assert((Traceable<Ls> && ...),
                              "Every type in a Sequential needs a static fields() listing its "
                              "state and one of three forms: "
                              "forward(const Graph::GraphBuilder&, const Graph::Traced&) "
                              "returning exactly Graph::Traced, "
                              "forward(const Trace&, Graph::ValueID), or the pair "
                              "trace_training and trace_evaluation over "
                              "(const Trace&, Graph::ValueID), the last two returning exactly "
                              "Graph::ValueID. Check the layer named in the instantiation "
                              "below, not this line.");

                /**
                 * @brief Constructs from the layers themselves.
                 * @param layers The layers, in application order; moved in.
                 */
                constexpr explicit Sequential(Ls... layers) noexcept : layers_(std::move(layers)...)
                {

                }

                /** @brief No parameters of its own; the children own them all. */
                static constexpr auto fields() noexcept { return std::tuple<>{}; }

                /**
                 * @brief Traces every layer in order; exists only when every layer is a Module.
                 * @tparam Enabled Leave at its default; false removes the overload.
                 * @param builder Where the nodes go.
                 * @param input The input value.
                 * @return The last layer's result, or the first failure, which every later
                 *         layer passes on unchanged.
                 */
                template<bool Enabled = true,
                         std::enable_if_t<Enabled && (Module<Ls> && ...), int> = 0>
                Graph::Traced forward(const Graph::GraphBuilder& builder,
                                      const Graph::Traced& input) noexcept
                {
                    Graph::Traced x = input;
                    std::apply([&](auto&... layer) { ((x = layer.forward(builder, x)), ...); },
                               layers_);
                    return x;
                }

                /**
                 * @brief Traces every layer in order, each in the form trace_layer() picks.
                 * @param trace Passed to every layer; only its status is read here, never its mode.
                 * @param x The input value.
                 * @return The last layer's result; meaningless once trace.status() holds a
                 *         failure. The first refusing layer records it and no later layer runs.
                 */
                Graph::ValueID forward(const Trace& trace, Graph::ValueID x) noexcept
                {
                    std::apply([&](auto&... layer)
                    {
                        ((x = trace_child(layer, trace, x)), ...);
                    }, layers_);
                    return x;
                }

                /**
                 * @brief Returns the per-sample shape forward() produces over @p input.
                 * @tparam Enabled Leave at its default; false removes the overload.
                 * @param input The per-sample shape the first layer reads, batch axis excluded.
                 * @return The last layer's shape, or the first layer's failure.
                 */
                template<bool Enabled = true,
                         std::enable_if_t<
                             Enabled && (Detail::HasOutputShapeOfInput<Ls>::value && ...), int> = 0>
                Result<Shape> output_shape(const Shape& input) const noexcept
                {
                    return output_shape_from<0>(input);
                }

                /**
                 * @brief Applies @p visitor to each child with its index.
                 * @param visitor Called as visitor(std::size_t index, auto& child).
                 */
                template<typename Fn>
                void visit_children(Fn&& visitor) noexcept
                {
                    visit_children_impl(visitor, std::index_sequence_for<Ls...>{});
                }

                /** @brief How many layers this container holds. */
                static constexpr std::size_t size() noexcept { return sizeof...(Ls); }

                /** @brief Direct access to the @p Index-th layer. */
                template<std::size_t Index>
                auto& layer() noexcept { return std::get<Index>(layers_); }

            private:
                /**
                 * @brief Traces one child, or passes @p x on once @p trace holds a failure.
                 * @return The child's result, or @p x unchanged after an earlier failure.
                 */
                template<typename L>
                static Graph::ValueID trace_child(L& layer, const Trace& trace, Graph::ValueID x)
                {
                    if (!trace.status().is_ok())
                        return x;

                    return trace_layer(layer, trace, x);
                }

                /** @brief Returns the shape layers Index onward produce over @p input. */
                template<std::size_t Index>
                Result<Shape> output_shape_from(const Shape& input) const
                {
                    if constexpr (Index == sizeof...(Ls))
                    {
                        return input;
                    }
                    else
                    {
                        SA_TRY_ASSIGN(const Shape next,
                                      std::get<Index>(layers_).output_shape(input));
                        return output_shape_from<Index + 1>(next);
                    }
                }

                template<typename Fn, std::size_t... Indices>
                void visit_children_impl(Fn& visitor, std::index_sequence<Indices...>)
                {
                    (visitor(Indices, std::get<Indices>(layers_)), ...);
                }

                std::tuple<Ls...> layers_;
        };

        /** @brief Deduces Sequential's layer pack from its constructor arguments. */
        template<typename... Ls>
        Sequential(Ls...) -> Sequential<Ls...>;

        // Invariant: Module contracts are verified eagerly at declaration scope.
        static_assert(Module<Linear>, "Linear must satisfy the Module contract");
        static_assert(Module<ReLU>, "ReLU must satisfy the Module contract");
        static_assert(Module<GELU>, "GELU must satisfy the Module contract");
        static_assert(Module<Tanh>, "Tanh must satisfy the Module contract");
        static_assert(Module<Sigmoid>, "Sigmoid must satisfy the Module contract");
        static_assert(Module<Sequential<Linear, ReLU>>,
                      "Sequential must itself satisfy the Module contract so it can nest");
        static_assert(TraceModule<Sequential<Linear, ReLU>>,
                      "Sequential must take a trace whatever its layers are");
        static_assert(Detail::HasOutputShapeOfInput<Sequential<Linear, ReLU>>::value,
                      "Sequential must map an input shape to its output shape to be a node");
        static_assert(!ModalModule<Sequential<Linear, ReLU>>,
                      "Sequential never reads the mode, so it is not a modal layer");
        static_assert(Module<Sequential<Sequential<Linear, ReLU>, Linear>>,
                      "A Sequential of Modules must stay a Module when it nests");
        static_assert(TraceModule<Linear> && !ModalModule<Linear>,
                      "Linear takes a trace, so its adapter can read the mode");
        static_assert(!TraceModule<ReLU> && !ModalModule<ReLU>,
                      "A builder-only leaf must be traced through its builder forward");
        static_assert(ModuleContainer<Sequential<Linear, ReLU>>,
                      "Sequential must be walkable as a container");
        static_assert(!ModuleContainer<Linear>,
                      "A leaf layer must not look like a container");

        // Invariant: Compile-time layers use fields() or container visits rather than runtime walks.
        static_assert(!Detail::HasParameterWalk<Linear>::value,
                      "A compile-time leaf must be enumerated by its fields(), "
                      "not by a runtime walk");
        static_assert(!Detail::HasParameterWalk<Sequential<Linear, ReLU>>::value,
                      "Sequential must be enumerated as a container, not by a runtime walk");

        /**
         * @brief Builds a @c Linear from "units" and an optional "use_bias".
         * @param input The predecessor's per-sample shape; must be rank 1, [features].
         * @param context What to call this layer in a diagnostic.
         * @return The layer, or InvalidDescription when @p input is not rank 1, a key is
         *         unknown, "units" is absent, or it is not positive.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_linear(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;

        /**
         * @brief Builds a @c GELU, which takes no keys at all.
         * @param input The predecessor's per-sample shape; the activation preserves it.
         * @param attributes The layer's keys; any key whatsoever is an error.
         * @param context What to call this layer in a diagnostic.
         * @return The layer, or InvalidDescription when any key is present.
         */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_gelu(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;

        /** @brief Builds a @c ReLU, which takes no key. */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_relu(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;

        /** @brief Builds a @c Tanh, which takes no key. */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_tanh(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;

        /** @brief Builds a @c Sigmoid, which takes no key. */
        [[nodiscard]] Result<std::unique_ptr<Layer>> make_sigmoid(
            const Shape& input, const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace NN
} // namespace SushiAI
