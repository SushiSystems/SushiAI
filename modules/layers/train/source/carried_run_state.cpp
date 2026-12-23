/**************************************************************************/
/* carried_run_state.cpp                                                  */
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
 * @file carried_run_state.cpp
 * @brief Implements CarriedRunState, the by-name copy of a run's state to and from the host.
 * @author Mustafa Garip
 */

#include <SushiAI/train/carried_run_state.hpp>

#include <unordered_map>
#include <utility>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/tensor_shape.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Lists what every keeper of @p keepers keeps, in their order. */
            [[nodiscard]] Result<Optim::RunState> list_kept(
                SushiRuntime::span<Optim::RunStateKeeper* const> keepers) noexcept
            {
                Optim::RunState run;
                for (Optim::RunStateKeeper* const keeper : keepers)
                {
                    SA_TRY(keeper->append_run_state(run));
                }

                return std::move(run);
            }
        } // namespace

        Result<CarriedRunState> CarriedRunState::take(
            NN::ModelState& state,
            SushiRuntime::span<Optim::RunStateKeeper* const> keepers) noexcept
        {
            SA_TRY_ASSIGN(Optim::RunState run, list_kept(keepers));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                [&]() -> Result<CarriedRunState>
            {
                const auto copy = [](std::string name,
                                     const SushiBLAS::Tensor& tensor) -> Result<Held>
                {
                    Held held;
                    held.name = std::move(name);
                    held.dtype = tensor.dtype;
                    held.elements = tensor.num_elements;
                    const std::size_t element = dtype_size(tensor.dtype);
                    held.bytes.resize(static_cast<std::size_t>(held.elements) * element);
                    SA_TRY(copy_to_host(tensor, 0, held.elements, element, held.bytes.data()));
                    return std::move(held);
                };

                CarriedRunState carried;
                for (const NN::StateEntry& entry : state.entries())
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(entry.name));
                    SA_TRY_ASSIGN(Held held, copy(entry.name, *tensor));
                    carried.model_.push_back(std::move(held));
                }

                for (const Optim::StateTensor& kept : run.tensors)
                {
                    SA_TRY_ASSIGN(Held held, copy(kept.name, kept.tensor));
                    carried.kept_.push_back(std::move(held));
                }

                carried.scalars_ = std::move(run.scalars);
                return std::move(carried);
            });
        }

        Status CarriedRunState::restore(
            NN::ModelState& state,
            SushiRuntime::span<Optim::RunStateKeeper* const> keepers) const noexcept
        {
            SA_TRY_ASSIGN(Optim::RunState run, list_kept(keepers));

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                std::unordered_map<std::string, const Held*> model;
                for (const Held& held : model_)
                    model.emplace(held.name, &held);

                std::unordered_map<std::string, const Held*> kept;
                for (const Held& held : kept_)
                    kept.emplace(held.name, &held);

                const auto write = [](const Held& held,
                                      const SushiBLAS::Tensor& tensor) -> Status
                {
                    SA_FAIL_IF(held.dtype != tensor.dtype
                                   || held.elements != tensor.num_elements,
                               StatusCode::Incompatible,
                               "'{}' is carried as {} of {} element(s), and the rebuilt step "
                               "holds {} of {}",
                               held.name, dtype_name(held.dtype), held.elements,
                               dtype_name(tensor.dtype), tensor.num_elements);
                    const std::size_t element = dtype_size(tensor.dtype);
                    return copy_from_host(tensor, 0, held.elements, element, held.bytes.data());
                };

                for (const NN::StateEntry& entry : state.entries())
                {
                    const auto found = model.find(entry.name);
                    SA_FAIL_IF(found == model.end(), StatusCode::InvalidDescription,
                               "the rebuilt model holds '{}', which the trained model did not",
                               entry.name);
                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(entry.name));
                    SA_TRY(write(*found->second, *tensor));
                }

                // A tensor the trained run did not keep is a new slot's and stays zero.
                for (const Optim::StateTensor& target : run.tensors)
                {
                    const auto found = kept.find(target.name);
                    if (found != kept.end())
                        SA_TRY(write(*found->second, target.tensor));
                }

                for (Optim::RunStateKeeper* const keeper : keepers)
                {
                    SA_TRY(keeper->restore_run_scalars(
                        SushiRuntime::span<const Optim::StateScalar>(scalars_.data(),
                                                                     scalars_.size())));
                }

                return Status();
            });
        }

    } // namespace Train
} // namespace SushiAI
