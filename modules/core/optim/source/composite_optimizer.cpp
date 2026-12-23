/**************************************************************************/
/* composite_optimizer.cpp                                                */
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
 * @file composite_optimizer.cpp
 * @brief Implements the optimizer that steps its parts as one.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/composite_optimizer.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/optim/slot_router.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"
#include "composite_evaluation_weights.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the key of a part's optimizer section that states its type. */
            constexpr std::string_view K_TYPE_KEY = "type";

            /** @brief Holds the offset basis of the 64-bit FNV-1a hash. */
            constexpr std::uint64_t K_HASH_BASIS = 14695981039346656037ull;

            /** @brief Holds the prime of the 64-bit FNV-1a hash. */
            constexpr std::uint64_t K_HASH_PRIME = 1099511628211ull;

            /** @brief Holds how many hex digits spell a 64-bit digest. */
            constexpr int K_DIGEST_DIGITS = 16;

            /** @brief Holds how many characters of part types and slot counts a name spells. */
            constexpr std::size_t K_SPELLED_LIMIT = 96;

            /** @brief Holds the most decimal digits a count of parts takes. */
            constexpr std::size_t K_COUNT_DIGITS = 20;

            // "composite(", the spelled parts, ",+" and a count, ")@" and the digest.
            static_assert(K_COMPOSITE_TYPE.size() + 1 + K_SPELLED_LIMIT + 2 + K_COUNT_DIGITS + 2
                                  + static_cast<std::size_t>(K_DIGEST_DIGITS)
                              <= K_COMPOSITE_NAME_LIMIT,
                          "the name of a composite outgrows the limit its header states");

            /** @brief Folds the bytes of @p text and one zero byte into @p digest. */
            [[nodiscard]] std::uint64_t fold(std::uint64_t digest, std::string_view text) noexcept
            {
                for (const char byte : text)
                    digest = (digest ^ static_cast<unsigned char>(byte)) * K_HASH_PRIME;

                return digest * K_HASH_PRIME;
            }

            /**
             * @brief Returns how a part is spelled in the name of a composite.
             * @return The type of @p part up to a parenthesis, a colon and its slot count; may
             *         throw when the string cannot grow.
             */
            [[nodiscard]] std::string spell_part(const Optimizer& part)
            {
                const std::string_view type = part.type_name();
                std::string spelled(type.substr(0, type.find('(')));
                spelled += ':';
                spelled += std::to_string(part.parameter_count());

                return spelled;
            }

            /**
             * @brief Spells the composition of @p parts.
             * @return "composite(", the parts spell_part() spells within K_SPELLED_LIMIT
             *         characters and "+N" for the N left, ")@" and the digest of every part's
             *         type, slot count and slot names in order; may throw when the string
             *         cannot grow.
             */
            [[nodiscard]] std::string spell_signature(
                const std::vector<std::unique_ptr<Optimizer>>& parts)
            {
                std::string spelled;
                std::size_t left = 0;
                std::uint64_t digest = K_HASH_BASIS;

                for (const std::unique_ptr<Optimizer>& held : parts)
                {
                    const Optimizer& part = *held;
                    const std::string entry = spell_part(part);

                    // Once a part is left out, every later one is, so the list stays a prefix.
                    if (left == 0 && spelled.size() + entry.size() + 1 <= K_SPELLED_LIMIT)
                        spelled += (spelled.empty() ? "" : ",") + entry;
                    else
                        ++left;

                    digest = fold(digest, part.type_name());
                    digest = fold(digest, std::to_string(part.parameter_count()));

                    for (const ParameterSlot& slot : part.parameters())
                        digest = fold(digest, slot.name);
                }

                if (left != 0)
                    spelled += (spelled.empty() ? "+" : ",+") + std::to_string(left);

                std::string signature(K_COMPOSITE_TYPE);
                signature += '(';
                signature += spelled;
                signature += ")@";

                for (int digit = K_DIGEST_DIGITS - 1; digit >= 0; --digit)
                    signature += "0123456789abcdef"[(digest >> (digit * 4)) & 0xF];

                return signature;
            }

            /** @brief Returns whether @p left and @p right share one storage at one offset. */
            [[nodiscard]] bool is_same_tensor(const SushiBLAS::Tensor& left,
                                              const SushiBLAS::Tensor& right) noexcept
            {
                return left.storage == right.storage
                    && left.storage_offset == right.storage_offset;
            }

            /**
             * @brief Checks that the parts between them hold every slot exactly once.
             * @return Success, or InvalidDescription naming the slot that no part or more than
             *         one part holds, the slot a part holds as other tensors than
             *         @p parameters, or the slot of a part that @p parameters lacks.
             */
            [[nodiscard]] Status check_coverage(
                const std::vector<ParameterSlot>& parameters,
                const std::vector<std::unique_ptr<Optimizer>>& parts)
            {
                std::size_t held = 0;

                for (const ParameterSlot& slot : parameters)
                {
                    std::size_t holders = 0;

                    for (const std::unique_ptr<Optimizer>& part : parts)
                    {
                        for (const ParameterSlot& taken : part->parameters())
                        {
                            if (taken.name != slot.name)
                                continue;

                            SA_FAIL_IF(!is_same_tensor(taken.parameter, slot.parameter)
                                           || !is_same_tensor(taken.gradient, slot.gradient),
                                       StatusCode::InvalidDescription,
                                       "A part of the composite optimizer holds parameter '{}' "
                                       "as another tensor than the composite was given; a part "
                                       "updates the tensors of the composite",
                                       slot.name);
                            ++holders;
                        }
                    }

                    SA_FAIL_IF(holders != 1, StatusCode::InvalidDescription,
                               "Parameter '{}' is held by {} parts of the composite optimizer; "
                               "each parameter is updated by exactly one",
                               slot.name, holders);
                    ++held;
                }

                std::size_t stated = 0;

                for (const std::unique_ptr<Optimizer>& part : parts)
                    stated += part->parameter_count();

                SA_FAIL_IF(stated != held, StatusCode::InvalidDescription,
                           "The parts of the composite optimizer hold {} parameters, but it "
                           "was given {}; a part holds a parameter the composite lacks",
                           stated, held);

                return Status();
            }

            /**
             * @struct PartSection
             * @brief What one entry of the parts list states.
             */
            struct PartSection
            {
                /** @brief Which slots the part takes. */
                SlotRule rule;

                /** @brief The type its optimizer section names. */
                std::string type;

                /** @brief The keys of its optimizer section, the type left out. */
                Config::Value attributes;

                /** @brief What to call its optimizer section in a diagnostic. */
                std::string where;
            };

            /**
             * @brief Reads one entry of the parts list.
             * @param where What to call the entry in a diagnostic.
             * @return The section, or InvalidDescription for an unknown key, a rule
             *         read_slot_rule() refuses, and no optimizer section or no type in it.
             */
            [[nodiscard]] Result<PartSection> read_part(const Config::Value& entry,
                                                        const std::string& where)
            {
                static constexpr std::string_view keys[] = {
                    K_SLOT_MATCH_KEY, K_SLOT_EXCLUDE_KEY, K_SLOT_MIN_RANK_KEY,
                    K_PART_OPTIMIZER_KEY,
                };

                SA_TRY(entry.reject_unknown_keys(where, keys));

                PartSection part;
                SA_TRY_ASSIGN(part.rule, read_slot_rule(entry, where));
                part.where = Config::member_of(where, K_PART_OPTIMIZER_KEY);

                SA_TRY_ASSIGN(const Config::Value& section,
                              entry.at(K_PART_OPTIMIZER_KEY, where));
                SA_TRY_ASSIGN(const Config::Value& stated, section.at(K_TYPE_KEY, part.where));
                SA_TRY_ASSIGN(const std::string& type,
                              stated.as_string(Config::member_of(part.where, K_TYPE_KEY)));
                part.type = type;
                part.attributes = section.without(K_TYPE_KEY);

                return part;
            }

            /**
             * @brief Reads every entry of the parts list of @p attributes.
             * @param prefix What to call the composite in a diagnostic.
             * @return The sections in order, or InvalidDescription for no list, an empty one
             *         and what read_part() refuses.
             */
            [[nodiscard]] Result<std::vector<PartSection>> read_parts(
                const Config::Value& attributes, const std::string& prefix)
            {
                const std::string where = Config::member_of(prefix, K_PARTS_KEY);
                SA_TRY_ASSIGN(const Config::Value& list, attributes.at(K_PARTS_KEY, prefix));
                SA_TRY_ASSIGN(const std::vector<Config::Value>& entries, list.as_array(where));
                SA_FAIL_IF(entries.empty(), StatusCode::InvalidDescription,
                           "{} lists no part; a composite optimizer has at least one", where);

                std::vector<PartSection> parts;
                parts.reserve(entries.size());

                for (std::size_t index = 0; index < entries.size(); ++index)
                {
                    SA_TRY_ASSIGN(PartSection part,
                                  read_part(entries[index], Config::entry_of(where, index)));
                    parts.push_back(std::move(part));
                }

                return parts;
            }

            /** @brief Lists the slots of @p parameters that @p rule_of_slot gives to @p part. */
            [[nodiscard]] std::vector<ParameterSlot> slots_of_part(
                const std::vector<ParameterSlot>& parameters,
                const std::vector<std::size_t>& rule_of_slot, std::size_t part)
            {
                std::vector<ParameterSlot> slots;

                for (std::size_t index = 0; index < parameters.size(); ++index)
                {
                    if (rule_of_slot[index] == part)
                        slots.push_back(parameters[index]);
                }

                return slots;
            }
            /** @brief Returns what names the host scalars of part @p index in a run state. */
            [[nodiscard]] std::string part_scalar_prefix(std::size_t index)
            {
                return "part" + std::to_string(index) + ".";
            }
        } // namespace

        Result<std::unique_ptr<CompositeOptimizer>> CompositeOptimizer::make(
            ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
            std::vector<std::unique_ptr<Optimizer>> parts,
            std::vector<ParameterGroup> groups) noexcept
        {
            SA_FAIL_IF(parts.empty(), StatusCode::InvalidDescription,
                       "A composite optimizer has at least one part, and none was given");

            for (const std::unique_ptr<Optimizer>& part : parts)
            {
                SA_FAIL_IF(part == nullptr, StatusCode::InvalidDescription,
                           "A composite optimizer takes no null part");
            }

            SA_TRY(validate_slots(parameters));
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));
            SA_TRY(check_coverage(parameters, parts));

            SA_TRY_ASSIGN(std::unique_ptr<CompositeOptimizer> made,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<double> base_rates;
                base_rates.reserve(parts.size());

                for (const std::unique_ptr<Optimizer>& part : parts)
                    base_rates.push_back(part->learning_rate());

                std::string signature = spell_signature(parts);

                return std::unique_ptr<CompositeOptimizer>(
                    new CompositeOptimizer(backend, std::move(parameters), std::move(resolved),
                                           std::move(parts), std::move(base_rates),
                                           std::move(signature)));
            }));

            SA_TRY(made->attach_parts());

            return std::move(made);
        }

        CompositeOptimizer::CompositeOptimizer(ExecutionBackend& backend,
                                               std::vector<ParameterSlot> parameters,
                                               std::vector<ParameterGroup> groups,
                                               std::vector<std::unique_ptr<Optimizer>> parts,
                                               std::vector<double> base_rates,
                                               std::string signature) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)),
              parts_(std::move(parts)), base_rates_(std::move(base_rates)),
              signature_(std::move(signature))
        {

        }

        Status CompositeOptimizer::attach_parts() noexcept
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
            {
                SA_TRY(attach_part(*part));
            }

            return Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<EvaluationWeights*> kept;
                for (const std::unique_ptr<Optimizer>& part : parts_)
                {
                    if (EvaluationWeights* const weights = part->evaluation_weights())
                        kept.push_back(weights);
                }

                if (!kept.empty())
                    evaluation_ = std::make_unique<CompositeEvaluationWeights>(std::move(kept));
                return Status();
            });
        }

        CompositeOptimizer::~CompositeOptimizer() = default;

        EvaluationWeights* CompositeOptimizer::evaluation_weights() noexcept
        {
            return evaluation_.get();
        }

        void CompositeOptimizer::append_state_scalars(std::vector<StateScalar>& scalars) const
        {
            for (std::size_t index = 0; index < parts_.size(); ++index)
            {
                std::vector<StateScalar> own;
                append_part_scalars(*parts_[index], own);
                for (StateScalar& scalar : own)
                {
                    scalar.name = part_scalar_prefix(index) + scalar.name;
                    scalars.push_back(std::move(scalar));
                }
            }
        }

        void CompositeOptimizer::restore_state_scalars(
            SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            for (std::size_t index = 0; index < parts_.size(); ++index)
            {
                const std::string prefix = part_scalar_prefix(index);
                std::vector<StateScalar> own;
                for (const StateScalar& scalar : scalars)
                {
                    if (scalar.name.compare(0, prefix.size(), prefix) == 0)
                        own.push_back(
                            StateScalar{scalar.name.substr(prefix.size()), scalar.value});
                }

                restore_part_scalars(*parts_[index], SushiRuntime::span<const StateScalar>(
                                                         own.data(), own.size()));
            }
        }

        void CompositeOptimizer::commit_step() noexcept
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
                commit_part(*part);
        }

        bool CompositeOptimizer::is_replay_invariant() const noexcept
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
            {
                if (!part->is_replay_invariant())
                    return false;
            }

            return true;
        }

        bool CompositeOptimizer::takes_momentum_warmup() const noexcept
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
            {
                if (!part->takes_momentum_warmup())
                    return false;
            }

            return true;
        }

        const Optimizer& CompositeOptimizer::part(std::size_t index) const noexcept
        {
            SA_FATAL_IF(index >= parts_.size(),
                        "A composite optimizer of {} part(s) was asked for part {}",
                        parts_.size(), index);

            return *parts_[index];
        }

        void CompositeOptimizer::store_learning_rate(double rate) noexcept
        {
            factor_ = rate;

            for (std::size_t index = 0; index < parts_.size(); ++index)
                parts_[index]->set_learning_rate(base_rates_[index] * rate);
        }

        void CompositeOptimizer::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
                append_part_state(*part, tensors);
        }

        std::size_t CompositeOptimizer::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            std::size_t recorded = 0;

            for (const std::unique_ptr<Optimizer>& part : parts_)
                recorded += record_part(*part, recorder);

            return recorded;
        }

        void CompositeOptimizer::write_step_scalars()
        {
            for (const std::unique_ptr<Optimizer>& part : parts_)
                write_part_scalars(*part);
        }

        Result<std::unique_ptr<Optimizer>> make_composite(ExecutionBackend& backend,
                                                          std::vector<ParameterSlot> parameters,
                                                          const Config::Value& attributes,
                                                          std::string_view context,
                                                          std::vector<ParameterGroup> groups,
                                                          PartFactory make_part) noexcept
        {
            static constexpr std::string_view keys[] = {
                K_PARTS_KEY, "learning_rate", K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, keys));

            const std::string prefix(context);
            double factor = 1.0;
            SA_TRY(Config::SectionReader(attributes, prefix).read_optional("learning_rate",
                                                                           factor));
            SA_TRY(check_learning_rate(prefix, factor));

            std::vector<std::unique_ptr<Optimizer>> parts;

            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                SA_TRY_ASSIGN(const std::vector<PartSection> sections,
                              read_parts(attributes, prefix));

                std::vector<SlotRule> rules;
                rules.reserve(sections.size());

                for (const PartSection& section : sections)
                    rules.push_back(section.rule);

                const Result<std::vector<std::size_t>> routed = route_slots(
                    SushiRuntime::span<const ParameterSlot>(parameters.data(), parameters.size()),
                    SushiRuntime::span<const SlotRule>(rules.data(), rules.size()));
                SA_TRY(SA_ANNOTATE(routed.status(), "{}",
                                   Config::member_of(prefix, K_PARTS_KEY)));

                parts.reserve(sections.size());

                for (std::size_t index = 0; index < sections.size(); ++index)
                {
                    const PartSection& section = sections[index];
                    SA_TRY_ASSIGN(std::unique_ptr<Optimizer> part,
                                  make_part(backend, section.type,
                                            slots_of_part(parameters, routed.value(), index),
                                            section.attributes, section.where, groups));
                    parts.push_back(std::move(part));
                }

                return Status();
            }));

            Result<std::unique_ptr<CompositeOptimizer>> composed = CompositeOptimizer::make(
                backend, std::move(parameters), std::move(parts), std::move(groups));
            SA_TRY(SA_ANNOTATE(composed.status(), "{}", prefix));

            std::unique_ptr<CompositeOptimizer> made = std::move(composed).value();
            made->set_learning_rate(factor);
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
