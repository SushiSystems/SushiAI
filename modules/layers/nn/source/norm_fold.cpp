/**************************************************************************/
/* norm_fold.cpp                                                          */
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
 * @file norm_fold.cpp
 * @brief Implements the trace form of a folded normalisation and the rewrite of its state.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/norm_fold.hpp>

#include <cmath>
#include <cstddef>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Returns every element of the tensor of @p id in @p state, as doubles. */
            [[nodiscard]] Result<std::vector<double>> read_state(ModelState& state,
                                                                 Graph::StateID id)
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(id));
                return read_reals(*tensor);
            }

            /** @brief Writes @p values over the tensor of @p id in @p state. */
            [[nodiscard]] Status write_state(ModelState& state, Graph::StateID id,
                                             const std::vector<double>& values)
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(id));
                return write_reals(*tensor, values);
            }

            /** @brief Scales the filters of @p fold and replaces its shift by the folded bias. */
            [[nodiscard]] Status apply_one(ModelState& state, const NormFold& fold)
            {
                SA_TRY_ASSIGN(std::vector<double> weight, read_state(state, fold.weight));
                SA_TRY_ASSIGN(const std::vector<double> scale, read_state(state, fold.scale));
                SA_TRY_ASSIGN(std::vector<double> shift, read_state(state, fold.shift));
                SA_TRY_ASSIGN(const std::vector<double> mean, read_state(state, fold.mean));
                SA_TRY_ASSIGN(const std::vector<double> variance,
                              read_state(state, fold.variance));

                const std::size_t channels = shift.size();
                SA_FAIL_IF(channels == 0 || weight.size() % channels != 0
                               || scale.size() != channels || mean.size() != channels
                               || variance.size() != channels,
                           StatusCode::Incompatible,
                           "A batch normalisation of {} channels cannot fold into {} filter "
                           "elements",
                           channels, weight.size());

                // The filters are stored output channel first, so one filter is contiguous.
                const std::size_t taps = weight.size() / channels;
                for (std::size_t channel = 0; channel < channels; ++channel)
                {
                    const double factor = scale[channel] / std::sqrt(variance[channel] + fold.epsilon);
                    shift[channel] -= mean[channel] * factor;
                    for (std::size_t tap = 0; tap < taps; ++tap)
                        weight[channel * taps + tap] *= factor;
                }

                SA_TRY(write_state(state, fold.weight, weight));
                return write_state(state, fold.shift, shift);
            }

            /** @brief Traces the folded form, or returns why @p x or a layer does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_convolution_with_shift(
                Conv2d& convolution, BatchNorm2d& norm, const Trace& trace, Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                SA_TRY_ASSIGN(const Graph::ValueID shift, norm.declare_shift(builder, x));
                SA_TRY_ASSIGN(const Graph::ValueID y,
                              convolution.forward_with_offsets(builder, x, shift));

                trace.collection<NormFoldList>()->add(NormFold{convolution.weight.state(), norm.weight.state(),
                                            norm.bias.state(), norm.running_mean.state(),
                                            norm.running_var.state(), norm.options.epsilon});
                return y;
            }
        } // namespace

        void NormFoldList::add(const NormFold& fold)
        {
            for (const NormFold& held : folds_)
            {
                if (held.weight == fold.weight)
                    return;
            }

            folds_.push_back(fold);
        }

        SushiRuntime::span<const NormFold> NormFoldList::folds() const noexcept
        {
            return SushiRuntime::span<const NormFold>(folds_.data(), folds_.size());
        }

        bool folds_into(const Conv2d& convolution, const Trace& trace) noexcept
        {
            return trace.collection<NormFoldList>() != nullptr && trace.mode() == TraceMode::Evaluation
                && convolution.groups == 1 && !convolution.use_bias
                && !convolution.weight_standardization && !convolution.adapter.attached();
        }

        Graph::ValueID trace_folded(Conv2d& convolution, BatchNorm2d& norm, const Trace& trace,
                                    Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_convolution_with_shift(convolution, norm, trace, x),
                                       x);
        }

        Status apply_norm_folds(ModelState& state,
                                SushiRuntime::span<const NormFold> folds) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                for (const NormFold& fold : folds)
                    SA_TRY(apply_one(state, fold));

                return Status();
            });
        }

    } // namespace NN
} // namespace SushiAI
