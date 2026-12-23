/**************************************************************************/
/* adapter_checkpoint.cpp                                                 */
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
 * @file adapter_checkpoint.cpp
 * @brief Implements the adapter files and the merge of adapters into weights.
 * @author Mustafa Garip
 */

#include <SushiAI/io/adapter_checkpoint.hpp>

#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/seam/seam.hpp>

#include "committed_file.hpp"
#include "model_records.hpp"

namespace SushiAI
{
    namespace IO
    {
        namespace
        {
            /** @brief One attached adapter and the name of the layer that holds it. */
            using Attached = std::pair<std::string, const NN::WeightAdapter*>;

            /** @brief Returns the attached adapters of @p model, in walk order. */
            [[nodiscard]] std::vector<Attached> list_attached(NN::ModelGraph& model)
            {
                std::vector<Attached> found;
                auto ignore = [](const std::string&, auto&)
                {

                };
                auto on_slot = [&found](const std::string& name, NN::AdapterSlot& slot)
                {
                    if (slot.attached())
                        found.emplace_back(name, slot.adapter());
                };
                const NN::StateVisitor visitor(ignore, ignore, on_slot);
                model.walk_state({}, visitor);
                return found;
            }

            /** @brief Returns the state id of the entry named @p name. */
            [[nodiscard]] Result<Graph::StateID> find_state(const NN::ModelState& state,
                                                            const std::string& name)
            {
                Graph::StateID found = Graph::K_NO_STATE;
                for (const NN::StateEntry& entry : state.entries())
                {
                    if (entry.name == name)
                        found = entry.state;
                }

                SA_FAIL_IF(found == Graph::K_NO_STATE, StatusCode::InvalidDescription,
                           "the model state holds no '{}' for its adapter", name);
                return found;
            }

            /** @brief Writes @p count records of @p scope of @p state to @p path. */
            [[nodiscard]] Status write_scope(const std::filesystem::path& path,
                                             NN::ModelState& state, Detail::RecordScope scope,
                                             std::uint32_t count)
            {
                return Detail::write_committed(path, [&](std::ofstream& out) -> Status
                {
                    SA_TRY_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, count));
                    SA_TRY(Detail::write_model_records(writer, state, scope));
                    writer.finish();
                    return Status();
                });
            }
        } // namespace

        Status save_adapter_checkpoint(const std::filesystem::path& path,
                                       NN::ModelState& state) noexcept
        {
            const std::uint32_t count = Detail::count_records(state, Detail::RecordScope::Adapter);
            SA_FAIL_IF(count == 0, StatusCode::InvalidDescription,
                       "'{}' would be empty; the model holds no adapter parameter", path.string());

            return write_scope(path, state, Detail::RecordScope::Adapter, count);
        }

        Status save_base_checkpoint(const std::filesystem::path& path,
                                    NN::ModelState& state) noexcept
        {
            return write_scope(path, state, Detail::RecordScope::Base,
                               Detail::count_records(state, Detail::RecordScope::Base));
        }

        Status load_adapter_checkpoint(const std::filesystem::path& path,
                                       NN::ModelState& state) noexcept
        {
            std::ifstream in(path, std::ios::binary);
            SA_FAIL_IF(!in, StatusCode::FileNotFound, "could not open '{}' for reading",
                       path.string());
            SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

            return Detail::read_model_records(reader, path, state, {},
                                              Detail::RecordScope::Adapter);
        }

        Status merge_adapters(NN::ModelGraph& model, NN::ModelState& state) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                const std::vector<Attached> attached = list_attached(model);
                SA_FAIL_IF(attached.empty(), StatusCode::InvalidDescription,
                           "the model has no attached adapter to merge");

                for (const auto& [layer, adapter] : attached)
                {
                    SA_TRY_ASSIGN(const Graph::StateID weight,
                                  find_state(state, layer + ".weight"));
                    SA_TRY(adapter->merge_into(state, weight));
                }

                return Status();
            });
        }

    } // namespace IO
} // namespace SushiAI
