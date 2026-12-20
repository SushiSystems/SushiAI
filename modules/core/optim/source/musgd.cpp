/**************************************************************************/
/* musgd.cpp                                                              */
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
 * @file musgd.cpp
 * @brief Implements the optimizer that adds Muon's orthogonalised direction to SGD with momentum.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/musgd.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <SushiBLAS/random/random.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>

#include "attribute_reader.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of a tuple the SGD half reads. */
            namespace SGDTuple = DeviceKernels::SGDScalar;

            /** @brief Holds how many SGD tuples a group has: a matrix slot's, then any other's. */
            constexpr std::size_t K_TUPLES_PER_GROUP = 2;

            /** @brief The SGD half's task name; proved below to be the OpID's own string. */
            constexpr const char* K_SGD_TASK = "sushiai.optim.sgd";

            static_assert(Ops::K_SGD_UPDATE.name == std::string_view(K_SGD_TASK),
                          "the SGD half's task name must be the string its OpID hashes");

            /** @brief Returns where the SGD tuples of @p group start in the scalars. */
            constexpr std::size_t group_offset(std::size_t group) noexcept
            {
                return group * K_TUPLES_PER_GROUP * SGDTuple::K_COUNT;
            }
        } // namespace

        Status check_musgd_options(const MuSGDOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.momentum >= 0.0 && options.momentum < 1.0),
                       StatusCode::InvalidDescription,
                       "MuSGD momentum must lie in [0, 1); got {}", options.momentum);
            SA_FAIL_IF(options.nesterov && options.momentum <= 0.0,
                       StatusCode::InvalidDescription,
                       "Nesterov momentum needs a positive momentum coefficient; got {}",
                       options.momentum);
            SA_FAIL_IF(!(std::isfinite(options.muon_weight) && options.muon_weight > 0.0),
                       StatusCode::InvalidDescription,
                       "MuSGD weighs the orthogonalised direction by a positive finite factor; "
                       "got {}",
                       options.muon_weight);
            SA_FAIL_IF(!(std::isfinite(options.sgd_weight) && options.sgd_weight >= 0.0),
                       StatusCode::InvalidDescription,
                       "MuSGD weighs the SGD update of a matrix by a finite factor of at least "
                       "0; got {}",
                       options.sgd_weight);
            return Status();
        }

        Result<std::unique_ptr<MuSGD>> MuSGD::make(ExecutionBackend& backend,
                                                   std::vector<ParameterSlot> parameters,
                                                   MuSGDOptions options,
                                                   std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            SA_TRY(validate_slots(parameters));
            SA_TRY(check_musgd_options(options));
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));

            const std::size_t first_muon_tuple = group_offset(resolved.size());
            std::vector<State> state;
            std::size_t matrix_count = 0;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                state.reserve(parameters.size());
                for (const ParameterSlot& slot : parameters)
                {
                    State entry;
                    SA_TRY_ASSIGN(entry.buffer, allocate_like(engine, slot.parameter));
                    if (muon_matrix_extents(slot).has_value())
                    {
                        SA_TRY_ASSIGN(MuonDirection direction, MuonDirection::make(engine, slot));
                        entry.direction.emplace(std::move(direction));
                        entry.muon_offset = first_muon_tuple + matrix_count * K_MUON_SCALAR_COUNT;
                        ++matrix_count;
                    }
                    state.push_back(std::move(entry));
                }
                return Status();
            }));
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine,
                                            first_muon_tuple + matrix_count * K_MUON_SCALAR_COUNT));
            // Invariant: every buffer starts at zero, so the first step needs no special case.
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::RandomOps random(recorder, engine.rng());
                for (State& entry : state)
                {
                    random.constant(entry.buffer, 0.0);
                    if (entry.direction.has_value())
                        entry.direction->record_reset(recorder, engine);
                }
                return Status();
            }));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<MuSGD>(new MuSGD(backend, std::move(parameters),
                                                        std::move(resolved), options,
                                                        std::move(state), std::move(scalars),
                                                        matrix_count));
            });
        }

        MuSGD::MuSGD(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, MuSGDOptions options,
                     std::vector<State> state, StepScalars scalars,
                     std::size_t matrix_count) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              state_(std::move(state)), scalars_(std::move(scalars)), matrix_count_(matrix_count)
        {
        }

        void MuSGD::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            tensors.reserve(tensors.size() + parameters.size() + matrix_count_);
            for (std::size_t i = 0; i < parameters.size(); ++i)
            {
                tensors.push_back(StateTensor{parameters[i].name + std::string(K_MOMENTUM_ROLE),
                                              state_[i].buffer});
                if (state_[i].direction.has_value())
                    tensors.push_back(
                        StateTensor{parameters[i].name + std::string(K_MUON_MOMENTUM_ROLE),
                                    state_[i].direction->momentum()});
            }
        }

        void MuSGD::write_step_scalars()
        {
            const float momentum = static_cast<float>(options_.momentum);
            const float nesterov = options_.nesterov ? 1.0f : 0.0f;

            std::array<float, SGDTuple::K_COUNT> sgd{};
            sgd[SGDTuple::K_MOMENTUM] = momentum;
            sgd[SGDTuple::K_RETAINED] = 1.0f;
            sgd[SGDTuple::K_FIRST_STEP] = 0.0f;
            sgd[SGDTuple::K_NESTEROV] = nesterov;
            sgd[SGDTuple::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();
            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                const double rate = group_learning_rate(group);
                sgd[SGDTuple::K_WEIGHT_DECAY] =
                    static_cast<float>(group_weight_decay(group, options_.weight_decay));
                // The tuple of a matrix slot comes first, the tuple of any other slot second.
                sgd[SGDTuple::K_NEG_LEARNING_RATE] =
                    -static_cast<float>(rate * options_.sgd_weight);
                scalars_.write_at(group_offset(group),
                                  SushiRuntime::span<const float>(sgd.data(), sgd.size()));
                sgd[SGDTuple::K_NEG_LEARNING_RATE] = -static_cast<float>(rate);
                scalars_.write_at(group_offset(group) + SGDTuple::K_COUNT,
                                  SushiRuntime::span<const float>(sgd.data(), sgd.size()));
            }

            MuonStep step;
            step.momentum = options_.momentum;
            step.nesterov = options_.nesterov;
            step.inverse_loss_scale = inverse_loss_scale();
            for (std::size_t i = 0; i < state_.size(); ++i)
            {
                if (!state_[i].direction.has_value())
                    continue;
                step.rate = group_learning_rate(slots()[i].group_id) * options_.muon_weight;
                state_[i].direction->write_scalars(scalars_, state_[i].muon_offset, step);
            }
        }

        std::size_t MuSGD::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();
            // Null without a loss scaler, and then no task declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();
            // Null without a clip, and then no task declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();
            std::size_t recorded = 0;
            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];
                const bool is_matrix = state.direction.has_value();
                if (is_matrix)
                {
                    const float* const tuple = scalars + state.muon_offset;
                    recorded += state.direction->record(recorder, slot.gradient, tuple, overflow,
                                                        clip);
                    recorded += state.direction->record_apply(recorder, slot.parameter, tuple,
                                                              overflow);
                }
                // The decay of the SGD half reads the parameter the direction has moved.
                const float* const tuple = scalars + group_offset(slot.group_id)
                                         + (is_matrix ? 0 : SGDTuple::K_COUNT);
                DeviceKernels::record_sgd_fused_momentum(
                    recorder, slot.parameter, slot.gradient, state.buffer, tuple, overflow, clip,
                    slot_decays(slot, options_.decay_all), K_SGD_TASK, Ops::K_SGD_UPDATE.id);
                ++recorded;
            }
            return recorded;
        }

        Result<std::unique_ptr<Optimizer>> make_musgd(ExecutionBackend& backend,
                                                      std::vector<ParameterSlot> parameters,
                                                      const Config::Value& attributes,
                                                      std::string_view context,
                                                      std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "momentum", "weight_decay", "nesterov", "muon", "sgd",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, as_span(keys)));

            const std::string prefix(context);
            MuSGDOptions options;
            SA_TRY_ASSIGN(options.learning_rate,
                          read_real_or(attributes, "learning_rate", prefix, options.learning_rate));
            SA_TRY_ASSIGN(options.momentum,
                          read_real_or(attributes, "momentum", prefix, options.momentum));
            SA_TRY_ASSIGN(options.weight_decay,
                          read_real_or(attributes, "weight_decay", prefix, options.weight_decay));
            SA_TRY_ASSIGN(options.nesterov,
                          read_bool_or(attributes, "nesterov", prefix, options.nesterov));
            SA_TRY_ASSIGN(options.muon_weight,
                          read_real_or(attributes, "muon", prefix, options.muon_weight));
            SA_TRY_ASSIGN(options.sgd_weight,
                          read_real_or(attributes, "sgd", prefix, options.sgd_weight));
            SA_TRY_ASSIGN(options.decay_all,
                          read_bool_or(attributes, K_DECAY_ALL_KEY, prefix, options.decay_all));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<MuSGD> made,
                          MuSGD::make(backend, std::move(parameters), options,
                                      std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
