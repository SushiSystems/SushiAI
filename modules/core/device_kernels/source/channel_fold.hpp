/**************************************************************************/
/* channel_fold.hpp                                                       */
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
 * @file channel_fold.hpp
 * @brief Declares record_channel_fold, which folds each channel of NHWC tensors into two sums.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include "twin_sum.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Holds the extents of a fold over the rows of an NHWC tensor. */
        struct ChannelExtents
        {
            std::size_t rows = 0;     /**< The positions of every image. */
            std::size_t channels = 0; /**< The sums of a kind, one per channel. */
        };

        /** @brief Returns the extents of the NHWC tensor @p x. */
        [[nodiscard]] inline ChannelExtents channel_extents(const SushiBLAS::Tensor& x)
        {
            const auto channels = static_cast<std::size_t>(x.shape[x.rank - 1]);
            return ChannelExtents{static_cast<std::size_t>(x.num_elements) / channels, channels};
        }

        /**
         * @brief Runs one channel fold, on the host or the device as its mode says.
         * @tparam T The element type of the operands.
         * @tparam Fold Has `open<T, W>(operands)`, a callable `(channel, row) -> Twin<W>`, and
         *         `store<T, W>(operands)`, a callable `(channel, Twin<W>)`.
         */
        template<typename T, typename Fold>
        class ChannelFoldTask final
        {
            public:
                /** @brief Takes what the body needs; @p lender is empty under ForceReference. */
                ChannelFoldTask(const ChannelExtents& extents, Fold fold,
                                std::optional<SushiBLAS::ScratchLender> lender)
                    : extents_(extents), fold_(std::move(fold)), lender_(std::move(lender))
                {

                }

                /** @brief Folds every channel in double on the host, or submits the kernels. */
                SushiBLAS::Device::SubmittedEvents operator()(
                    const SushiBLAS::KernelPairDispatcher& pair,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& operands) const
                {
                    using W = Twin<SushiBLAS::Reduce::AccumulationOf<T>>;
                    namespace Reduce = SushiBLAS::Reduce;

                    const Reduce::AxisSplit split =
                        lender_ ? Reduce::plan_axis_split(pair.profile(), extents_.channels,
                                                          extents_.rows)
                                : Reduce::AxisSplit{};
                    SushiBLAS::ScratchBuffer scratch;
                    if (split.splits >= 2)
                    {
                        const std::size_t slots =
                            split.partials(extents_.channels) + Reduce::K_COUNTER_SLOTS;
                        scratch = lender_->lease(slots * sizeof(W), pair);
                    }

                    SushiBLAS::Device::SubmittedEvents done = pair.run(deps,
                        [&] { fold_on_host(operands); },
                        [&](sycl::queue& queue, const std::vector<sycl::event>& after)
                        {
                            return submit<W>(queue, split, scratch, operands, after);
                        });
                    scratch.return_after(done.events());
                    return done;
                }

            private:
                /** @brief Folds every channel in row order, in double. */
                void fold_on_host(const SushiRuntime::BoundOperands& operands) const
                {
                    using W = Twin<double>;
                    const auto term = fold_.template open<T, W>(operands);
                    const auto store = fold_.template store<T, W>(operands);
                    for (std::size_t channel = 0; channel < extents_.channels; ++channel)
                    {
                        TwinSum<W> sums;
                        for (std::size_t row = 0; row < extents_.rows; ++row)
                            sums.accumulate(term(channel, row));
                        store(channel, sums.value());
                    }
                }

                /** @brief Submits the fold, cut into the splits when @p scratch holds some. */
                template<typename W>
                [[nodiscard]] SushiBLAS::Device::SubmittedEvents submit(
                    sycl::queue& queue, const SushiBLAS::Reduce::AxisSplit& split,
                    const SushiBLAS::ScratchBuffer& scratch,
                    const SushiRuntime::BoundOperands& operands,
                    const std::vector<sycl::event>& after) const
                {
                    namespace Reduce = SushiBLAS::Reduce;

                    const auto term = fold_.template open<T, W>(operands);
                    const auto store = fold_.template store<T, W>(operands);
                    const auto open = [term](std::size_t channel)
                    {
                        return [term, channel](std::size_t row) { return term(channel, row); };
                    };

                    const SushiBLAS::Device::Profile& profile =
                        SushiBLAS::Device::profile_for(queue);
                    if (!scratch.is_empty())
                        return Reduce::reduce_segments_split<TwinSum, W>(
                            queue, extents_.channels, extents_.rows, split, open, store,
                            static_cast<W*>(scratch.data()),
                            Reduce::FoldCounter{scratch.fold_counter()},
                            Reduce::staged_fold_for(profile), after);

                    return Reduce::reduce_segments<TwinSum, W>(
                        queue, extents_.channels, extents_.rows,
                        Reduce::plan_axis(profile, extents_.channels, extents_.rows, false), open,
                        store, after);
                }

                /// @brief The rows and the channels folded.
                ChannelExtents extents_;

                /// @brief Reads the terms and writes the results.
                Fold fold_;

                /// @brief Lends the partial sums of a split fold.
                std::optional<SushiBLAS::ScratchLender> lender_;
        };

        /**
         * @brief Records @p fold over @p extents, its operands of element type @p dtype.
         * @param operands Declares and binds everything @p fold reads and writes.
         */
        template<typename Fold>
        void record_fold(SushiBLAS::TaskRecorder& recorder, const ChannelExtents& extents,
                         SushiBLAS::Core::DataType dtype, const SushiBLAS::OperandSet& operands,
                         const Fold& fold, const char* name, SushiRuntime::OperationID op_id)
        {
            SushiBLAS::TaskDescription description;
            description.name = name;
            description.operation = op_id;
            description.shape = SushiBLAS::ReductionShape{
                2 * static_cast<std::int64_t>(extents.rows * extents.channels),
                2 * static_cast<std::int64_t>(extents.channels), dtype};
            description.submits_fixed_work = SushiBLAS::ScratchLender::K_KEEPS_RECORDED_LEASES;

            const std::optional<SushiBLAS::ScratchLender> lender =
                SushiBLAS::Dispatch::reduction_lender(recorder);
            SushiBLAS::Dispatch::with_element_type<SushiBLAS::Dispatch::Domain::Real>(
                dtype, "Channel fold", name, [&](auto tag)
            {
                using T = typename decltype(tag)::type;
                recorder.record_pair(description, operands, "Channel fold",
                                     ChannelFoldTask<T, Fold>(extents, fold, lender));
            });
        }

        /** @brief Records @p fold over the channels of the contiguous NHWC tensor @p x. */
        template<typename Fold>
        void record_channel_fold(SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& x,
                                 const SushiBLAS::OperandSet& operands, const Fold& fold,
                                 const char* name, SushiRuntime::OperationID op_id)
        {
            record_fold(recorder, channel_extents(x), x.dtype, operands, fold, name, op_id);
        }
    } // namespace DeviceKernels
} // namespace SushiAI
