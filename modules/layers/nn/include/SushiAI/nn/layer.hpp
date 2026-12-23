/**************************************************************************/
/* layer.hpp                                                              */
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
 * @file layer.hpp
 * @brief Declares runtime-polymorphic layer interfaces and adapters.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /**
         * @class Layer
         * @brief One layer of a model whose architecture came from a file.
         */
        class Layer
        {
            public:
                virtual ~Layer() = default;

                /**
                 * @brief Traces the layer, declaring its parameters on first call.
                 * @param builder Where the nodes go.
                 * @param input The input value.
                 * @return The result, the failure of @p input, or InvalidDescription for an
                 *         input the layer refuses.
                 */
                virtual Graph::Traced forward(const Graph::GraphBuilder& builder,
                                              const Graph::Traced& input) = 0;

                /**
                 * @brief Traces the layer in the mode and with the collections of @p trace.
                 *
                 * The default hands forward() the trace's builder, for a layer that reads
                 * neither.
                 */
                virtual Graph::Traced trace_forward(const Trace& trace, const Graph::Traced& input)
                {
                    return forward(trace.builder(), input);
                }

                /**
                 * @brief Applies @p visitor to every declared parameter this layer owns.
                 * @param prefix The name prefix this layer's parameters hang under.
                 * @param visitor Called once per declared parameter.
                 */
                virtual void walk_parameters(std::string_view prefix,
                                             const ParameterVisitor& visitor) = 0;

                /**
                 * @brief Applies @p visitor to every parameter and adapter slot of this layer.
                 *
                 * The default hands walk_parameters() on, for a layer that holds no slot.
                 */
                virtual void walk_state(std::string_view prefix, const StateVisitor& visitor)
                {
                    const auto hand_on = [&visitor](const std::string& name,
                                                    Parameter& parameter)
                    {
                        visitor.parameter(name, parameter);
                    };
                    const ParameterVisitor parameters(hand_on);
                    walk_parameters(prefix, parameters);
                }

                /** @brief Returns the per-sample shape after this layer, batch axis excluded. */
                virtual Shape output_shape() const noexcept = 0;

                /** @brief Returns the element count of output_shape(). */
                int64_t output_features() const noexcept { return output_shape().num_elements(); }
        };

        namespace Detail
        {
            /** @brief Reports whether the state tree of T lists a buffer. */
            template<typename T>
            struct HoldsBufferField;

            /** @brief Reports whether one fields() entry is a buffer or a child that lists one. */
            template<typename F>
            struct EntryHoldsBuffer : std::false_type
            {

            };

            /** @brief Holds for a buffer entry. */
            template<typename M>
            struct EntryHoldsBuffer<BufferField<M>> : std::true_type
            {

            };

            /** @brief Holds for a child entry whose type lists a buffer. */
            template<typename M, typename C>
            struct EntryHoldsBuffer<ChildField<M, C>> : HoldsBufferField<C>
            {

            };

            /** @brief Reports whether any entry of a fields() tuple holds a buffer. */
            template<typename Fields>
            struct AnyEntryHoldsBuffer : std::false_type
            {

            };

            /** @brief Holds when one of the entries Fs does. */
            template<typename... Fs>
            struct AnyEntryHoldsBuffer<std::tuple<Fs...>>
                : std::integral_constant<bool, (EntryHoldsBuffer<Fs>::value || ...)>
            {

            };

            /** @brief Reports whether the fields() list of T holds a buffer; false without one. */
            template<typename T, typename = void>
            struct FieldListHoldsBuffer : std::false_type
            {

            };

            /** @brief Reads the fields() list of a T that has one. */
            template<typename T>
            struct FieldListHoldsBuffer<T, std::void_t<decltype(T::fields())>>
                : AnyEntryHoldsBuffer<std::decay_t<decltype(T::fields())>>
            {

            };

            /** @brief Reports whether a child type of the container T lists a buffer. */
            template<typename T, bool = IsModuleContainer<T>::value>
            struct ChildTypesHoldBuffer : std::false_type
            {

            };

            /** @brief Reads the type arguments of a container, which are its child types. */
            template<template<typename...> class Container, typename... Children>
            struct ChildTypesHoldBuffer<Container<Children...>, true>
                : std::integral_constant<bool, (HoldsBufferField<Children>::value || ...)>
            {

            };

            template<typename T>
            struct HoldsBufferField
                : std::integral_constant<bool, FieldListHoldsBuffer<T>::value ||
                                                   ChildTypesHoldBuffer<T>::value>
            {

            };

        } // namespace Detail

        /**
         * @class LayerAdapter
         * @brief Adapts a compile-time Module to the runtime Layer interface.
         * @tparam L Wrapped layer type satisfying the Module contract.
         */
        template<typename L>
        class LayerAdapter final : public Layer
        {
            public:
                static_assert(Module<L>,
                              "LayerAdapter's argument must satisfy the Module contract: "
                              "a static fields() listing its parameters, and a "
                              "forward(const Graph::GraphBuilder&, const Graph::Traced&) "
                              "returning exactly Graph::Traced.");

                static_assert(!Detail::HoldsBufferField<L>::value,
                              "LayerAdapter's argument lists a buffer in its fields() tree. "
                              "A layer row holds no buffer, so it would reach no "
                              "checkpoint. Present the layer as a node instead "
                              "(nn/module_node.hpp). Check the layer named in the "
                              "instantiation below, not this line.");

                /**
                 * @brief Wraps a module instance with the per-sample shape it produces.
                 * @param output_shape Must equal what @p layer traces, batch axis excluded.
                 */
                LayerAdapter(L layer, Shape output_shape) noexcept
                    : layer_(std::move(layer)), output_shape_(output_shape)
                {

                }

                /**
                 * @brief Wraps a module instance that produces a rank-1 feature vector.
                 * @param output_features Must be positive; the shape becomes [output_features].
                 */
                LayerAdapter(L layer, int64_t output_features) noexcept
                    : LayerAdapter(std::move(layer), Shape{output_features})
                {

                }

                Graph::Traced forward(const Graph::GraphBuilder& builder,
                                      const Graph::Traced& input) override
                {
                    return layer_.forward(builder, input);
                }

                Graph::Traced trace_forward(const Trace& trace,
                                            const Graph::Traced& input) override
                {
                    SA_TRY_ASSIGN(const Graph::ValueID x, input);
                    const Graph::ValueID traced = NN::trace_layer(layer_, trace, x);
                    SA_TRY(trace.status());
                    return traced;
                }

                void walk_parameters(std::string_view prefix,
                                     const ParameterVisitor& visitor) override
                {
                    // Delegates to compile-time parameter traversal without recursion.
                    for_each_parameter(layer_, prefix, visitor);
                }

                void walk_state(std::string_view prefix, const StateVisitor& visitor) override
                {
                    NN::walk_state(layer_, prefix, visitor);
                }

                Shape output_shape() const noexcept override { return output_shape_; }

                /** @brief The wrapped layer, for a test that wants to inspect it. */
                L& layer() noexcept { return layer_; }

                /** @brief The wrapped layer, read-only. */
                const L& layer() const noexcept { return layer_; }

            private:
                L layer_;
                Shape output_shape_{};
        };

    } // namespace NN
} // namespace SushiAI
