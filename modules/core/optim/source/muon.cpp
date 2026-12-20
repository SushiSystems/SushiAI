/**************************************************************************/
/* muon.cpp                                                               */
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
 * @file muon.cpp
 * @brief Implements Muon over the directions of its matrix slots.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/muon.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/registry.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the key that states the coefficient schedule of the rounds. */
            constexpr std::string_view K_ORTHOGONALIZER_KEY = "orthogonalizer";

            /** @brief Names the key that states how many rounds run. */
            constexpr std::string_view K_ROUNDS_KEY = "ns_steps";

            /** @brief Names the key that states what scales the direction. */
            constexpr std::string_view K_SCALE_KEY = "scale";

            /**
             * @brief Reads the optional name @p key of @p attributes.
             * @param prefix What to call the object in a diagnostic.
             * @return The name, @p fallback for an absent key, or InvalidDescription for no
             *         string.
             */
            [[nodiscard]] Result<std::string> read_name_or(const Config::Value& attributes,
                                                           std::string_view key,
                                                           std::string_view prefix,
                                                           std::string_view fallback)
            {
                if (!attributes.has(key))
                    return std::string(fallback);

                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(key, prefix));
                SA_TRY_ASSIGN(const std::string& name,
                              stated.as_string(Config::member_of(prefix, key)));

                return std::string(name);
            }

            /**
             * @brief Reads how many rounds @p attributes states.
             * @param prefix What to call the object in a diagnostic.
             * @return The count, @p fallback for an absent key, or InvalidDescription for a
             *         value that is no integer or is below 1.
             */
            [[nodiscard]] Result<std::size_t> read_rounds_or(const Config::Value& attributes,
                                                             std::string_view prefix,
                                                             std::size_t fallback)
            {
                if (!attributes.has(K_ROUNDS_KEY))
                    return fallback;

                const std::string where = Config::member_of(prefix, K_ROUNDS_KEY);
                SA_TRY_ASSIGN(const Config::Value& stated, attributes.at(K_ROUNDS_KEY, prefix));
                SA_TRY_ASSIGN(const std::int64_t rounds, stated.as_int(where));
                SA_FAIL_IF(rounds < 1, StatusCode::InvalidDescription,
                           "{} must be at least 1, but it is {}", where, rounds);

                return static_cast<std::size_t>(rounds);
            }
        } // namespace

        Status check_muon_options(const MuonOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.momentum >= 0.0 && options.momentum < 1.0),
                       StatusCode::InvalidDescription,
                       "Muon momentum must lie in [0, 1); got {}", options.momentum);
            SA_FAIL_IF(options.nesterov && options.momentum <= 0.0,
                       StatusCode::InvalidDescription,
                       "Nesterov momentum needs a positive momentum coefficient; got {}",
                       options.momentum);
            SA_FAIL_IF(!(std::isfinite(options.weight_decay) && options.weight_decay >= 0.0),
                       StatusCode::InvalidDescription,
                       "Muon weight decay must be finite and at least 0; got {}",
                       options.weight_decay);
            SA_FAIL_IF(options.rounds == 0, StatusCode::InvalidDescription,
                       "Muon runs at least one round of its orthogonalizer; got 0");

            return Status();
        }

        double muon_update_scale(MuonScale rule, const MatrixExtents& extents) noexcept
        {
            const double rows = static_cast<double>(extents.rows);
            const double columns = static_cast<double>(extents.columns);

            if (rule == MuonScale::Rms)
                return K_MUON_RMS_FACTOR * std::sqrt(std::max(rows, columns));

            return std::sqrt(std::max(1.0, rows / columns));
        }

        Result<std::unique_ptr<Muon>> Muon::make(ExecutionBackend& backend,
                                                 std::vector<ParameterSlot> parameters,
                                                 MuonOptions options,
                                                 std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();

            SA_TRY(validate_slots(parameters));
            SA_TRY(check_muon_options(options));
            SA_TRY_ASSIGN(const OrthogonalizerEntry& orthogonalizer,
                          Config::find_entry(K_ORTHOGONALIZER_REGISTRY, options.orthogonalizer,
                                             "orthogonalizer"));
            // The row's name is in static storage; the caller's string may not outlive this.
            options.orthogonalizer = orthogonalizer.type;
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));

            std::vector<MuonDirection> directions;

            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                directions.reserve(parameters.size());

                for (const ParameterSlot& slot : parameters)
                {
                    const std::optional<MatrixExtents> extents = muon_matrix_extents(slot);
                    SA_FAIL_IF(!extents.has_value(), StatusCode::InvalidDescription,
                               "Muon orthogonalises matrices of at least two rows and two "
                               "columns, and '{}' is none; a 'composite' optimizer gives it to "
                               "another optimizer",
                               slot.name);

                    MuonDirectionOptions stated;
                    SA_TRY_ASSIGN(stated.schedule,
                                  make_orthogonalizer_schedule(options.orthogonalizer,
                                                               options.rounds));
                    stated.scale = muon_update_scale(options.scale, *extents);

                    SA_TRY_ASSIGN(MuonDirection direction,
                                  MuonDirection::make(engine, slot, std::move(stated)));
                    directions.push_back(std::move(direction));
                }

                return Status();
            }));

            // A Muon over no slot still holds one tuple, since a scalar buffer is never empty.
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine, std::max<std::size_t>(directions.size(), 1)
                                                        * K_MUON_SCALAR_COUNT));

            // Invariant: every momentum starts at zero, so the first step needs no special case.
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                for (MuonDirection& direction : directions)
                    direction.record_reset(recorder, engine);

                return Status();
            }));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<Muon>(new Muon(backend, std::move(parameters),
                                                      std::move(resolved), options,
                                                      std::move(directions),
                                                      std::move(scalars)));
            });
        }

        Muon::Muon(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                   std::vector<ParameterGroup> groups, MuonOptions options,
                   std::vector<MuonDirection> directions, StepScalars scalars) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              directions_(std::move(directions)), scalars_(std::move(scalars))
        {

        }

        void Muon::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            tensors.reserve(tensors.size() + parameters.size());

            for (std::size_t i = 0; i < parameters.size(); ++i)
            {
                tensors.push_back(StateTensor{parameters[i].name + std::string(K_MOMENTUM_ROLE),
                                              directions_[i].momentum()});
            }
        }

        void Muon::write_step_scalars()
        {
            MuonStep step;
            step.momentum = options_.momentum;
            step.nesterov = options_.nesterov;
            step.inverse_loss_scale = inverse_loss_scale();

            for (std::size_t i = 0; i < directions_.size(); ++i)
            {
                const ParameterSlot& slot = slots()[i];
                const double decay = group_weight_decay(slot.group_id, options_.weight_decay);

                step.rate = group_learning_rate(slot.group_id);
                step.decay_factor =
                    slot_decays(slot, options_.decay_all) ? 1.0 - step.rate * decay : 1.0;
                directions_[i].write_scalars(scalars_, i * K_MUON_SCALAR_COUNT, step);
            }
        }

        std::size_t Muon::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();
            // Null without a loss scaler, and then no task declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();
            // Null without a clip, and then no task declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();
            std::size_t recorded = 0;

            for (std::size_t i = 0; i < directions_.size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                const float* const tuple = scalars + i * K_MUON_SCALAR_COUNT;

                recorded += directions_[i].record(recorder, slot.gradient, tuple, overflow, clip);
                recorded += directions_[i].record_apply(recorder, slot.parameter, tuple,
                                                        overflow);
            }

            return recorded;
        }

        Result<std::unique_ptr<Optimizer>> make_muon(ExecutionBackend& backend,
                                                     std::vector<ParameterSlot> parameters,
                                                     const Config::Value& attributes,
                                                     std::string_view context,
                                                     std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "momentum", "nesterov", "weight_decay",
                K_ORTHOGONALIZER_KEY, K_ROUNDS_KEY, K_SCALE_KEY,
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, as_span(keys)));

            const std::string prefix(context);
            MuonOptions options;
            SA_TRY_ASSIGN(options.learning_rate,
                          read_real_or(attributes, "learning_rate", prefix, options.learning_rate));
            SA_TRY_ASSIGN(options.momentum,
                          read_real_or(attributes, "momentum", prefix, options.momentum));
            SA_TRY_ASSIGN(options.nesterov,
                          read_bool_or(attributes, "nesterov", prefix, options.nesterov));
            SA_TRY_ASSIGN(options.weight_decay,
                          read_real_or(attributes, "weight_decay", prefix, options.weight_decay));
            SA_TRY_ASSIGN(options.decay_all,
                          read_bool_or(attributes, K_DECAY_ALL_KEY, prefix, options.decay_all));
            SA_TRY_ASSIGN(options.rounds, read_rounds_or(attributes, prefix, options.rounds));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(const std::string orthogonalizer,
                          read_name_or(attributes, K_ORTHOGONALIZER_KEY, prefix,
                                       options.orthogonalizer));
            const Result<const OrthogonalizerEntry&> rounds_of =
                Config::find_entry(K_ORTHOGONALIZER_REGISTRY, orthogonalizer, "orthogonalizer");
            SA_TRY(SA_ANNOTATE(rounds_of.status(), "{}",
                               Config::member_of(prefix, K_ORTHOGONALIZER_KEY)));
            options.orthogonalizer = rounds_of.value().type;

            SA_TRY_ASSIGN(const std::string scale,
                          read_name_or(attributes, K_SCALE_KEY, prefix, K_MUON_ASPECT_SCALE));
            const Result<const MuonScaleEntry&> scaled_by =
                Config::find_entry(K_MUON_SCALE_REGISTRY, scale, "Muon scale");
            SA_TRY(SA_ANNOTATE(scaled_by.status(), "{}", Config::member_of(prefix, K_SCALE_KEY)));
            options.scale = scaled_by.value().scale;

            SA_TRY_ASSIGN(std::unique_ptr<Muon> made,
                          Muon::make(backend, std::move(parameters), options,
                                     std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
