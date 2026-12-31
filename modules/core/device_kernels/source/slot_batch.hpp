/**************************************************************************/
/* slot_batch.hpp                                                         */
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
 * @file slot_batch.hpp
 * @brief Declares SlotBatch, one kernel that updates the elements of several tensors in place.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/reductions/reduction_lender.hpp>
#include <SushiBLAS/reference/serial_1d.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/step_scalar_view.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /**
         * @brief Holds the most slots one kernel updates; a power of two whose table, with three
         *        operands a slot, stays under the 2048 argument bytes of an Intel GPU.
         */
        inline constexpr std::size_t K_SLOTS_PER_BATCH = 16;

        /** @brief Holds what a step says about every element it updates, as addresses. */
        template<typename T>
        struct StepReads
        {
            const T* clip = nullptr;                /**< The clip factor, or null for one. */
            const std::int64_t* overflow = nullptr; /**< The overflow count, or null for zero. */
            const T* scalars = nullptr;             /**< The slot's scalars, or null for none. */

            /** @brief Returns whether the step counted a non-finite gradient element. */
            [[nodiscard]] bool overflowed() const noexcept
            {
                return overflow != nullptr && overflow[0] != 0;
            }

            /** @brief Returns the factor the gradients of the step are scaled by. */
            [[nodiscard]] T factor() const noexcept
            {
                return clip == nullptr ? static_cast<T>(1) : clip[0];
            }
        };

        /**
         * @brief Holds one slot of a batch: its operands and how an element of it moves.
         * @tparam Update Names the scalars it reads of the step by `K_SCALARS`; when that is not 0,
         *         its field `scalars` views them.
         */
        template<std::size_t N, typename Update>
        struct BatchSlot
        {
            std::array<const SushiBLAS::Tensor*, N> operands; /**< Contiguous, of one extent. */
            Update update;                                    /**< Moves one element. */
        };

        /** @brief Names the operand of a slot its update writes; the others are read. */
        template<std::size_t N>
        using WrittenOperands = std::array<bool, N>;

        namespace Detail
        {
            /**
             * @brief Updates element i of a batch, whose slots lie one behind the other.
             * @tparam Update Callable `(T&..., const StepReads<T>&)` over one element an operand.
             */
            template<typename T, std::size_t N, typename Update>
            struct SlotBatchKernel
            {
                /** @brief Holds one slot with its addresses resolved. */
                struct Slot
                {
                    std::size_t first = 0;         /**< The element of the batch it starts at. */
                    std::array<T*, N> operands{}; /**< The first element of each operand. */
                    Update update{};               /**< Moves one element. */
                };

                std::array<Slot, K_SLOTS_PER_BATCH> slots{}; /**< The slots, by first element. */
                std::size_t count = 0;                       /**< The slots that are used. */
                StepReads<T> reads{};                        /**< What the step says. */

                /** @brief Moves element @p i of the batch. */
                void operator()(std::size_t i) const
                {
                    std::size_t found = 0;
                    for (std::size_t half = K_SLOTS_PER_BATCH / 2; half != 0; half /= 2)
                    {
                        if (found + half < count && slots[found + half].first <= i)
                            found += half;
                    }
                    StepReads<T> step = reads;
                    step.scalars += found * Update::K_SCALARS;
                    move(slots[found], i - slots[found].first, step, std::make_index_sequence<N>{});
                }

                /** @brief Moves element @p at of @p slot by what @p step says. */
                template<std::size_t... Operand>
                static void move(const Slot& slot, std::size_t at, const StepReads<T>& step,
                                 std::index_sequence<Operand...>)
                {
                    slot.update(slot.operands[Operand][at]..., step);
                }
            };

            /** @brief Holds one batch with its operands bound; it resolves the kernel of a run. */
            template<typename T, std::size_t N, typename Update>
            class BoundSlotBatch final
            {
                public:
                    /** @brief Holds one slot with its operands bound. */
                    struct Slot
                    {
                        std::size_t first;                             /**< Its first element. */
                        std::array<SushiBLAS::OperandBinding, N> operands; /**< Its operands. */
                        Update update;                                 /**< Moves one element. */
                    };

                    /** @brief Takes the bound slots, @p elements in all, and the reads. */
                    BoundSlotBatch(std::vector<Slot> slots, std::size_t elements,
                                   const SushiBLAS::OperandBinding& clip,
                                   const SushiBLAS::OperandBinding& overflow)
                        : slots_(std::move(slots)), elements_(elements), clip_(clip),
                          overflow_(overflow)
                    {

                    }

                    /** @brief Returns the slots, at most K_SLOTS_PER_BATCH. */
                    [[nodiscard]] const std::vector<Slot>& slots() const noexcept { return slots_; }

                    /** @brief Returns the elements of every slot together. */
                    [[nodiscard]] std::size_t elements() const noexcept { return elements_; }

                    /**
                     * @brief Returns the kernel over the addresses this run bound.
                     * @param scalars `Update::K_SCALARS` a slot, in slot order; null when it is 0.
                     */
                    [[nodiscard]] SlotBatchKernel<T, N, Update> resolve(
                        const SushiRuntime::BoundOperands& operands, const T* scalars) const
                    {
                        SlotBatchKernel<T, N, Update> kernel;
                        kernel.count = slots_.size();
                        for (std::size_t at = 0; at < slots_.size(); ++at)
                        {
                            kernel.slots[at].first = slots_[at].first;
                            kernel.slots[at].update = slots_[at].update;
                            for (std::size_t k = 0; k < N; ++k)
                                kernel.slots[at].operands[k] =
                                    SushiBLAS::operand_address<T>(operands, slots_[at].operands[k]);
                        }
                        kernel.reads = StepReads<T>{
                            SushiBLAS::operand_address<const T>(operands, clip_),
                            SushiBLAS::operand_address<const std::int64_t>(operands, overflow_),
                            scalars};
                        return kernel;
                    }

                private:
                    /// @brief The slots, at most K_SLOTS_PER_BATCH.
                    std::vector<Slot> slots_;

                    /// @brief The elements of every slot together.
                    std::size_t elements_;

                    /// @brief The clip factor, or an absent binding.
                    SushiBLAS::OperandBinding clip_;

                    /// @brief The overflow count, or an absent binding.
                    SushiBLAS::OperandBinding overflow_;
            };

            /** @brief Runs one batch without scalars, on the host or the device by its mode. */
            template<typename T, std::size_t N, typename Update>
            class SlotBatchTask final
            {
                public:
                    /** @brief Takes the batch. */
                    explicit SlotBatchTask(BoundSlotBatch<T, N, Update> batch)
                        : batch_(std::move(batch))
                    {

                    }

                    /** @brief Updates the elements in order on the host, or submits the kernel. */
                    sycl::event operator()(const SushiBLAS::KernelPairDispatcher& pair,
                                           const std::vector<sycl::event>& deps,
                                           const SushiRuntime::BoundOperands& operands) const
                    {
                        return pair.run(deps,
                            [&]
                            {
                                SushiBLAS::Serial::indexed(batch_.elements(),
                                                           batch_.resolve(operands, nullptr));
                            },
                            [&](sycl::queue& queue,
                                const std::vector<sycl::event>& after) -> sycl::event
                            {
                                return queue.submit([&](sycl::handler& handler)
                                {
                                    handler.depends_on(after);
                                    SushiBLAS::KernelRun run(
                                        handler, SushiBLAS::Device::profile_for(queue), operands);
                                    launch(run);
                                });
                            });
                    }

                    /** @brief Launches the kernel over the operands the run bound. */
                    void launch(SushiBLAS::KernelRun& run) const
                    {
                        SushiBLAS::Launch::indexed(run.handler(), run.profile(), batch_.elements(),
                                                   batch_.resolve(run.operands(), nullptr));
                    }

                private:
                    /// @brief The slots and what the step says.
                    BoundSlotBatch<T, N, Update> batch_;
            };

            /**
             * @brief Runs one batch whose update reads scalars the host rewrites every step: a
             *        first kernel loads them beside the elements, the second updates.
             */
            template<typename T, std::size_t N, typename Update>
            class ScalarSlotBatchTask final
            {
                public:
                    /** @brief Takes the batch; @p lender is empty under ForceReference. */
                    ScalarSlotBatchTask(BoundSlotBatch<T, N, Update> batch,
                                        std::optional<SushiBLAS::ScratchLender> lender)
                        : batch_(std::move(batch)), lender_(std::move(lender))
                    {

                    }

                    /** @brief Updates the elements in order on the host or submits both kernels. */
                    SushiBLAS::Device::SubmittedEvents operator()(
                        const SushiBLAS::KernelPairDispatcher& pair,
                        const std::vector<sycl::event>& deps,
                        const SushiRuntime::BoundOperands& operands) const
                    {
                        const ScalarLoad load = scalar_load();
                        SushiBLAS::ScratchBuffer scratch;
                        if (lender_)
                            scratch = lender_->lease(load.count() * sizeof(T), pair);

                        SushiBLAS::Device::SubmittedEvents done = pair.run(deps,
                            [&]
                            {
                                std::vector<T> scalars(load.count());
                                SushiBLAS::Serial::indexed(load.count(), load.into(scalars.data()));
                                SushiBLAS::Serial::indexed(
                                    batch_.elements(), batch_.resolve(operands, scalars.data()));
                            },
                            [&](sycl::queue& queue, const std::vector<sycl::event>& after)
                            {
                                T* const scalars = static_cast<T*>(scratch.data());
                                const sycl::event loaded =
                                    submit(queue, load.count(), load.into(scalars), after);
                                const sycl::event updated =
                                    submit(queue, batch_.elements(),
                                           batch_.resolve(operands, scalars), {loaded});
                                return SushiBLAS::Device::SubmittedEvents{{loaded, updated}};
                            });
                        scratch.return_after(done.events());
                        return done;
                    }

                private:
                    /** @brief Copies the scalars of every slot, one behind the other. */
                    struct ScalarLoad
                    {
                        std::array<StepScalarView, K_SLOTS_PER_BATCH> views{}; /**< By slot. */
                        std::size_t slots = 0;                                 /**< The used. */
                        T* target = nullptr; /**< Receives the scalars. */

                        /** @brief Returns the scalars of every slot together. */
                        [[nodiscard]] std::size_t count() const noexcept
                        {
                            return slots * Update::K_SCALARS;
                        }

                        /** @brief Returns the load that writes to @p memory. */
                        [[nodiscard]] ScalarLoad into(T* memory) const noexcept
                        {
                            ScalarLoad load = *this;
                            load.target = memory;
                            return load;
                        }

                        /** @brief Copies scalar @p i. */
                        void operator()(std::size_t i) const
                        {
                            target[i] =
                                views[i / Update::K_SCALARS].template at<T>(i % Update::K_SCALARS);
                        }
                    };

                    /** @brief Returns the load of the batch's slots. */
                    [[nodiscard]] ScalarLoad scalar_load() const
                    {
                        ScalarLoad load;
                        for (const auto& slot : batch_.slots())
                            load.views[load.slots++] = slot.update.scalars;
                        return load;
                    }

                    /** @brief Submits @p kernel over `[0, count)` behind @p after. */
                    template<typename Kernel>
                    [[nodiscard]] static sycl::event submit(sycl::queue& queue, std::size_t count,
                                                            const Kernel& kernel,
                                                            const std::vector<sycl::event>& after)
                    {
                        return queue.submit([&](sycl::handler& handler)
                        {
                            handler.depends_on(after);
                            SushiBLAS::Launch::indexed(handler, queue, count, kernel);
                        });
                    }

                    /// @brief The slots and what the step says.
                    BoundSlotBatch<T, N, Update> batch_;

                    /// @brief Lends the device memory the scalars are loaded into.
                    std::optional<SushiBLAS::ScratchLender> lender_;
            };

            /** @brief Refuses a slot whose operands differ in type or extent, or have gaps. */
            template<std::size_t N, typename Update>
            void require_batch_slot(const BatchSlot<N, Update>& slot, const char* name)
            {
                for (const SushiBLAS::Tensor* const operand : slot.operands)
                {
                    SushiBLAS::Dispatch::require_contiguous(*operand, name, "slot operand");
                    SushiBLAS::Dispatch::require_dtype(*operand, slot.operands[0]->dtype, name,
                                                       "slot operand");
                    SushiBLAS::Dispatch::require_same_shape(*operand, *slot.operands[0], name,
                                                            "slot operand", "operand 0");
                }
            }

            /** @brief Returns whether one of two slots writes memory the other one touches. */
            template<std::size_t N, typename Update>
            [[nodiscard]] bool slots_collide(const BatchSlot<N, Update>& one,
                                             const BatchSlot<N, Update>& other,
                                             const WrittenOperands<N>& written)
            {
                for (std::size_t a = 0; a < N; ++a)
                {
                    for (std::size_t b = 0; b < N; ++b)
                    {
                        if ((written[a] || written[b])
                            && one.operands[a]->region().overlaps(other.operands[b]->region()))
                            return true;
                    }
                }
                return false;
            }

            /** @brief Returns whether the kernel that updates @p batch may update @p slot. */
            template<std::size_t N, typename Update>
            [[nodiscard]] bool joins_batch(const BatchSlot<N, Update>& slot,
                                           const std::vector<BatchSlot<N, Update>>& batch,
                                           const WrittenOperands<N>& written)
            {
                if (batch.size() == K_SLOTS_PER_BATCH)
                    return false;

                return std::all_of(batch.begin(), batch.end(),
                                   [&](const BatchSlot<N, Update>& other)
                {
                    return other.operands[0]->dtype == slot.operands[0]->dtype
                        && !slots_collide(slot, other, written);
                });
            }

            /** @brief Records the slots of @p batch, which have one element type, as one task. */
            template<std::size_t N, typename Update>
            void record_slot_batch(SushiBLAS::TaskRecorder& recorder,
                                   const std::vector<BatchSlot<N, Update>>& batch,
                                   const WrittenOperands<N>& written,
                                   const SushiBLAS::Tensor* clip,
                                   const SushiBLAS::Tensor* overflow, const char* name,
                                   SushiRuntime::OperationID op_id)
            {
                const SushiBLAS::Core::DataType dtype = batch.front().operands[0]->dtype;
                SushiBLAS::Dispatch::with_element_type<SushiBLAS::Dispatch::Domain::Real>(
                    dtype, "Slot batch", name, [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Batch = BoundSlotBatch<T, N, Update>;

                    SushiBLAS::OperandSet operands;
                    std::vector<typename Batch::Slot> slots;
                    slots.reserve(batch.size());
                    std::size_t elements = 0;
                    for (const BatchSlot<N, Update>& slot : batch)
                    {
                        typename Batch::Slot bound{elements, {}, slot.update};
                        for (std::size_t k = 0; k < N; ++k)
                        {
                            const SushiBLAS::Tensor& operand = *slot.operands[k];
                            bound.operands[k] = operands.bind(operand);
                            written[k] ? operands.updates(operand) : operands.reads(operand);
                        }
                        elements += static_cast<std::size_t>(slot.operands[0]->num_elements);
                        slots.push_back(std::move(bound));
                    }

                    SushiBLAS::OperandBinding clip_factor;
                    SushiBLAS::OperandBinding overflow_count;
                    if (clip != nullptr)
                    {
                        SushiBLAS::Dispatch::require_dtype(*clip, dtype, name, "clip");
                        operands.reads(*clip);
                        clip_factor = operands.bind(*clip);
                    }
                    if (overflow != nullptr)
                    {
                        operands.reads(*overflow);
                        overflow_count = operands.bind(*overflow);
                    }

                    SushiBLAS::TaskDescription description;
                    description.name = name;
                    description.operation = op_id;
                    description.shape =
                        SushiBLAS::ElementwiseShape{static_cast<std::int64_t>(elements), dtype};
                    Batch bound(std::move(slots), elements, clip_factor, overflow_count);
                    if constexpr (Update::K_SCALARS == 0)
                    {
                        recorder.record_kernel(description, operands, "Slot batch",
                                               SlotBatchTask<T, N, Update>(std::move(bound)));
                    }
                    else
                    {
                        description.submits_fixed_work =
                            SushiBLAS::ScratchLender::K_KEEPS_RECORDED_LEASES;
                        recorder.record_pair(
                            description, operands, "Slot batch",
                            ScalarSlotBatchTask<T, N, Update>(
                                std::move(bound), SushiBLAS::Dispatch::reduction_lender(recorder)));
                    }
                });
            }
        } // namespace Detail

        /**
         * @brief Records the in-place update of every slot that has elements, up to
         *        K_SLOTS_PER_BATCH a task; slots of a task have one type and share no written byte.
         * @param clip The step's clip factor in the element type of the slots, or null.
         * @param overflow The step's one-element int64 overflow count, or null.
         * @return How many tasks were recorded.
         * @throws std::invalid_argument when the operands of a slot differ in type or extent.
         */
        template<std::size_t N, typename Update>
        std::size_t record_slot_batches(SushiBLAS::TaskRecorder& recorder,
                                        const std::vector<BatchSlot<N, Update>>& slots,
                                        const WrittenOperands<N>& written,
                                        const SushiBLAS::Tensor* clip,
                                        const SushiBLAS::Tensor* overflow, const char* name,
                                        SushiRuntime::OperationID op_id)
        {
            std::size_t recorded = 0;
            std::vector<BatchSlot<N, Update>> batch;
            const auto flush = [&]
            {
                if (batch.empty())
                    return;

                Detail::record_slot_batch(recorder, batch, written, clip, overflow, name, op_id);
                batch.clear();
                ++recorded;
            };

            for (const BatchSlot<N, Update>& slot : slots)
            {
                Detail::require_batch_slot(slot, name);
                if (slot.operands[0]->num_elements == 0)
                    continue;

                if (!Detail::joins_batch(slot, batch, written))
                    flush();
                batch.push_back(slot);
            }
            flush();
            return recorded;
        }
    } // namespace DeviceKernels
} // namespace SushiAI
