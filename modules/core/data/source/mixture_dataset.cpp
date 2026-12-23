/**************************************************************************/
/* mixture_dataset.cpp                                                    */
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
 * @file mixture_dataset.cpp
 * @brief Implements the pick of a source per batch, its copy and the mixture section.
 * @author Mustafa Garip
 */

#include <SushiAI/data/mixture_dataset.hpp>

#include <cmath>
#include <cstring>
#include <string>
#include <utility>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/batch_transform_config.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/dataset_wrappers.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/weighted_sampler.hpp>

#include "section_numbers.hpp"

namespace SushiAI
{
    namespace Data
    {
        namespace
        {
            /** @brief Returns whether two sources publish the same target. */
            [[nodiscard]] bool is_same(const TargetDescription& a,
                                       const TargetDescription& b) noexcept
            {
                return a.role == b.role && a.sample_shape == b.sample_shape &&
                       a.dtype == b.dtype && a.classes == b.classes &&
                       a.ignored_class == b.ignored_class && a.valid_role == b.valid_role &&
                       a.is_counted == b.is_counted;
            }

            /** @brief Returns the targets of @p source without its sample weight. */
            [[nodiscard]] std::vector<TargetDescription> unweighted(const Dataset& source)
            {
                std::vector<TargetDescription> targets;
                for (const TargetDescription& target : source.targets())
                {
                    if (target.role != K_ROLE_SAMPLE_WEIGHT)
                        targets.push_back(target);
                }
                return targets;
            }

            /** @brief Refuses a source whose batches differ from the first one's. */
            [[nodiscard]] Status check_source(const Dataset& first, const Dataset& source,
                                              std::size_t index) noexcept
            {
                bool is_compatible = false;
                SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    const std::vector<TargetDescription> wanted = unweighted(first);
                    const std::vector<TargetDescription> held = unweighted(source);
                    is_compatible = source.batch_size() == first.batch_size() &&
                                    source.sample_shape() == first.sample_shape() &&
                                    source.sample_dtype() == first.sample_dtype() &&
                                    held.size() == wanted.size();
                    for (std::size_t t = 0; is_compatible && t < wanted.size(); ++t)
                        is_compatible = is_same(wanted[t], held[t]);
                    return Status();
                }));

                SA_FAIL_IF(!is_compatible || source.batch_count() == 0,
                           StatusCode::InvalidDescription,
                           "mixture: source {} publishes other batches than source 0, or none",
                           index);
                return Status();
            }

            /** @brief Copies the bytes of @p source into @p target, of one layout. */
            void copy_tensor(const SushiBLAS::Tensor& source, SushiBLAS::Tensor& target) noexcept
            {
                std::memcpy(target.data_as<std::uint8_t>(), source.data_as<std::uint8_t>(),
                            static_cast<std::size_t>(source.num_elements) *
                                dtype_size(source.dtype));
            }

            /** @brief Writes @p scale times each row's weight in @p held, or @p scale. */
            void write_weights(const BatchTarget* held, float scale,
                               SushiBLAS::Tensor& out) noexcept
            {
                float* const written = out.data_as<float>();
                const float* const stated =
                    held != nullptr ? held->values.data_as<float>() : nullptr;
                for (std::int64_t row = 0; row < out.num_elements; ++row)
                    written[row] = stated != nullptr ? scale * stated[row] : scale;
            }

            /** @brief Returns @p source with every key of @p defaults it lacks. */
            [[nodiscard]] Config::Value with_defaults(const Config::Value& source,
                                                      const Config::Value& defaults)
            {
                std::vector<std::string> keys = source.keys();
                std::vector<Config::Value> values = source.values();
                for (std::size_t i = 0; i < defaults.keys().size(); ++i)
                {
                    if (source.has(defaults.keys()[i]))
                        continue;
                    keys.push_back(defaults.keys()[i]);
                    values.push_back(defaults.values()[i]);
                }
                return Config::Value::object(std::move(keys), std::move(values));
            }

            /** @brief Returns the section of one listed source, as the mixture builds it. */
            [[nodiscard]] Result<DatasetSource> describe_source(const Config::Value& stated,
                                                                const Config::Value& defaults,
                                                                std::string where) noexcept
            {
                SA_FAIL_IF(stated.kind() != Config::Kind::Object, StatusCode::InvalidDescription,
                           "{} must be an object", where);
                SA_FAIL_IF(stated.has(K_WORKERS_KEY) || stated.has(K_PREFETCH_KEY),
                           StatusCode::InvalidDescription,
                           "{} states workers; the mixture reads ahead as a whole", where);

                SA_TRY_ASSIGN(const Config::Value section,
                              SushiAI::Detail::guard_value(
                                  SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    return with_defaults(
                        stated.without("weight").without(K_ROLE_SAMPLE_WEIGHT), defaults);
                }));

                std::string type;
                if (!section.has("type") && section.has(Config::K_READER_DATA_TYPE))
                    type = std::string(Config::K_READER_DATA_TYPE);
                else
                {
                    const std::string at = Config::member_of(where, "type");
                    SA_TRY_ASSIGN(const Config::Value& named, section.at("type", at));
                    SA_TRY_ASSIGN(type, named.as_string(at));
                }
                SA_FAIL_IF(type == K_MIXTURE_TYPE, StatusCode::InvalidDescription,
                           "{} is a mixture inside a mixture", where);

                return DatasetSource{std::move(type), section.without("type"), std::move(where)};
            }
        } // namespace

        Result<std::unique_ptr<MixtureDataset>> MixtureDataset::make(
            std::vector<std::unique_ptr<Dataset>> sources, const std::vector<double>& weights,
            const std::vector<double>& loss_weights, std::size_t batches,
            SushiBLAS::Engine& engine, std::uint64_t seed) noexcept
        {
            SA_FAIL_IF(!loss_weights.empty() && loss_weights.size() != sources.size(),
                       StatusCode::InvalidDescription,
                       "mixture: {} sources and {} sample weights", sources.size(),
                       loss_weights.size());
            for (const double scale : loss_weights)
            {
                SA_FAIL_IF(!std::isfinite(scale) || scale < 0.0, StatusCode::InvalidDescription,
                           "mixture: a sample weight of {} is not finite and at least 0", scale);
            }
            SA_FAIL_IF(sources.empty() || sources.size() != weights.size(),
                       StatusCode::InvalidDescription,
                       "mixture: {} sources and {} weights", sources.size(), weights.size());
            for (std::size_t i = 0; i < sources.size(); ++i)
            {
                SA_FAIL_IF(sources[i] == nullptr, StatusCode::InvalidDescription,
                           "mixture: source {} is null", i);
                SA_TRY(check_source(*sources.front(), *sources[i], i));
            }
            SA_TRY_ASSIGN(std::unique_ptr<WeightedSampler> order,
                          WeightedSampler::make(weights, batches, seed));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                bool is_weighted = !loss_weights.empty();
                for (const std::unique_ptr<Dataset>& source : sources)
                {
                    is_weighted = is_weighted || find_target(source->targets(),
                                                             K_ROLE_SAMPLE_WEIGHT) != nullptr;
                }
                std::vector<TargetDescription> targets = unweighted(*sources.front());
                std::vector<float> scales;
                if (is_weighted)
                {
                    targets.push_back(TargetDescription{std::string(K_ROLE_SAMPLE_WEIGHT),
                                                        Shape{}, DType::Float32, 0});
                    scales.assign(sources.size(), 1.0f);
                    for (std::size_t i = 0; i < loss_weights.size(); ++i)
                        scales[i] = static_cast<float>(loss_weights[i]);
                }
                return std::unique_ptr<MixtureDataset>(
                    new MixtureDataset(std::move(sources), std::move(order), std::move(targets),
                                       std::move(scales), engine));
            });
        }

        MixtureDataset::MixtureDataset(std::vector<std::unique_ptr<Dataset>> sources,
                                       std::unique_ptr<const WeightedSampler> order,
                                       std::vector<TargetDescription> targets,
                                       std::vector<float> scales,
                                       SushiBLAS::Engine& engine) noexcept
            : sources_(std::move(sources)), targets_(std::move(targets)),
              scales_(std::move(scales)), order_(std::move(order)), engine_(&engine),
              idle_(sources_.size())
        {

        }

        MixtureDataset::~MixtureDataset() = default;

        int64_t MixtureDataset::batch_size() const noexcept
        {
            return sources_.front()->batch_size();
        }

        Shape MixtureDataset::sample_shape() const
        {
            return sources_.front()->sample_shape();
        }

        DType MixtureDataset::sample_dtype() const noexcept
        {
            return sources_.front()->sample_dtype();
        }

        const std::vector<TargetDescription>& MixtureDataset::targets() const noexcept
        {
            return targets_;
        }

        std::size_t MixtureDataset::batch_count() const noexcept
        {
            return order_->size();
        }

        Status MixtureDataset::read(std::size_t index, Batch& batch) const
        {
            SA_FATAL_IF(index >= batch_count(), "mixture: batch {} is outside {}", index,
                        batch_count());

            const SampleSlot slot = order_->at(epoch_.load(), index);
            const Dataset& source = *sources_[slot.sample];

            std::unique_ptr<Batch> own;
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                std::vector<std::unique_ptr<Batch>>& idle = idle_[slot.sample];
                if (!idle.empty())
                {
                    own = std::move(idle.back());
                    idle.pop_back();
                }
            }
            if (own == nullptr)
                own = std::make_unique<Batch>();

            SA_TRY(source.read(slot.copy % source.batch_count(), *own));
            SA_TRY(prepare_batch(*engine_, own->inputs.shape[0], describe_input(*this),
                                 targets(), batch));
            copy_tensor(own->inputs, batch.inputs);
            for (BatchTarget& target : batch.targets)
            {
                const BatchTarget* const held = find_target(own->targets, target.role);
                if (target.role == K_ROLE_SAMPLE_WEIGHT)
                {
                    write_weights(held, scales_[slot.sample], target.values);
                    continue;
                }
                SA_FAIL_IF(held == nullptr, StatusCode::Incompatible,
                           "mixture: source {} read no '{}'", slot.sample, target.role);
                copy_tensor(held->values, target.values);
            }

            const std::lock_guard<std::mutex> lock(mutex_);
            idle_[slot.sample].push_back(std::move(own));
            return Status();
        }

        Status MixtureDataset::read_rows(std::size_t index, RowRange rows, Batch& batch) const
        {
            SA_TRY(check_rows(*this, index, rows));

            Batch whole;
            SA_TRY(read(index, whole));
            return share_rows(whole, rows, batch);
        }

        void MixtureDataset::begin_epoch(std::int64_t epoch) const noexcept
        {
            epoch_.store(epoch);
            for (const std::unique_ptr<Dataset>& source : sources_)
                Data::begin_epoch(*source, epoch);
        }

        void MixtureDataset::begin_run(std::int64_t epochs) const noexcept
        {
            for (const std::unique_ptr<Dataset>& source : sources_)
                Data::begin_run(*source, epochs);
        }

        Result<std::vector<DatasetSource>> list_mixture_sources(const Config::Value& attributes,
                                                                std::string_view context) noexcept
        {
            const std::string where = Config::member_of(context, "sources");
            SA_TRY_ASSIGN(const Config::Value& stated, attributes.at("sources", context));
            SA_TRY_ASSIGN(const std::vector<Config::Value>* const listed,
                          Config::read_array(stated, where));
            SA_FAIL_IF(listed->empty(), StatusCode::InvalidDescription, "{} is empty", where);

            const Config::Value defaults = attributes.without("sources")
                                               .without("alpha")
                                               .without("batches")
                                               .without("type")
                                               .without(K_WORKERS_KEY)
                                               .without(K_PREFETCH_KEY)
                                               .without(K_BATCH_TRANSFORMS_KEY);

            std::vector<DatasetSource> sources;
            for (std::size_t i = 0; i < listed->size(); ++i)
            {
                SA_TRY_ASSIGN(DatasetSource source,
                              describe_source((*listed)[i], defaults,
                                              Config::entry_of(where, i)));
                SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    sources.push_back(std::move(source));
                    return Status();
                }));
            }

            return Result<std::vector<DatasetSource>>(std::move(sources));
        }

        Result<std::unique_ptr<Dataset>> make_mixture(const DatasetRegistry& registry,
                                                      SushiBLAS::Engine& engine,
                                                      const Config::Value& attributes,
                                                      std::string_view context) noexcept
        {
            SA_TRY_ASSIGN(DatasetWrappers wrappers, read_wrappers(attributes, context));

            SA_TRY_ASSIGN(const std::vector<DatasetSource> sections,
                          list_mixture_sources(attributes, context));
            SA_TRY_ASSIGN(const Config::Value& stated, attributes.at("sources", context));
            SA_TRY_ASSIGN(const std::vector<Config::Value>* const listed,
                          Config::read_array(stated, Config::member_of(context, "sources")));

            SA_TRY_ASSIGN(const double alpha, Sections::real_or(attributes, "alpha", 1.0, context));
            SA_FAIL_IF(!(alpha >= 0.0), StatusCode::InvalidDescription,
                       "{}: an alpha of {} is negative", context, alpha);

            std::vector<std::unique_ptr<Dataset>> sources;
            std::vector<double> weights;
            std::vector<double> loss_weights;
            bool states_loss_weight = false;
            std::size_t total = 0;
            for (std::size_t i = 0; i < sections.size(); ++i)
            {
                const DatasetSource& section = sections[i];
                const Config::Value& entry = (*listed)[i];
                SA_TRY_ASSIGN(const double weight,
                              Sections::real_or(entry, "weight", 1.0, section.context));
                SA_TRY_ASSIGN(const double loss_weight,
                              Sections::real_or(entry, K_ROLE_SAMPLE_WEIGHT, 1.0,
                                                section.context));
                SA_TRY_ASSIGN(std::unique_ptr<Dataset> source,
                              make_dataset(registry, engine, section.type, section.section,
                                           section.context));
                states_loss_weight = states_loss_weight || entry.has(K_ROLE_SAMPLE_WEIGHT);
                total += source->batch_count();
                SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
                {
                    weights.push_back(weight * std::pow(static_cast<double>(source->batch_count()),
                                                        alpha));
                    sources.push_back(std::move(source));
                    loss_weights.push_back(loss_weight);
                    return Status();
                }));
            }

            std::size_t batches = total;
            if (attributes.has("batches"))
            {
                const std::string at = Config::member_of(context, "batches");
                SA_TRY_ASSIGN(const Config::Value& wanted, attributes.at("batches", at));
                SA_TRY_ASSIGN(const std::int64_t count, wanted.as_int(at));
                SA_FAIL_IF(count < 1, StatusCode::InvalidDescription, "{} must be at least 1",
                           at);
                batches = static_cast<std::size_t>(count);
            }

            if (!states_loss_weight)
                loss_weights.clear();

            const Config::Value zero = Config::Value::integer(0);
            SA_TRY_ASSIGN(const std::int64_t seed,
                          attributes.at_or("seed", zero)
                              .as_int(Config::member_of(context, "seed")));
            SA_TRY_ASSIGN(std::unique_ptr<MixtureDataset> mixture,
                          MixtureDataset::make(std::move(sources), weights, loss_weights,
                                               batches, engine,
                                               static_cast<std::uint64_t>(seed)));
            return apply_wrappers(std::move(wrappers), std::move(mixture), engine);
        }
    } // namespace Data
} // namespace SushiAI
