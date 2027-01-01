/**************************************************************************/
/* host_readback.cpp                                                      */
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
 * @file host_readback.cpp
 * @brief Implements HostReadback.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/host_readback.hpp>

#include <cstddef>
#include <utility>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Inference
{
    HostReadback::HostReadback(ExecutionBackend& backend) noexcept : backend_(&backend)
    {

    }

    Result<SushiRuntime::span<const float>> HostReadback::bind(
        const SushiBLAS::Tensor& tensor) noexcept
    {
        SushiBLAS::Tensor pinned;
        if (backend_ != nullptr)
        {
            SA_FAIL_IF(tensor.dtype != DType::Float32, StatusCode::InvalidDescription,
                       "a read-back holds float32 outputs; got {}", dtype_name(tensor.dtype));
            SA_TRY_ASSIGN(pinned,
                          allocate_like(backend_->engine(), tensor, TensorAccess::Host));
        }

        return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
        {
            auto entry = std::make_unique<Entry>();
            entry->tensor = &tensor;
            if (backend_ != nullptr)
            {
                entry->pinned = std::move(pinned);
                const SushiRuntime::span<const float> mapped(
                    entry->pinned.data_as<float>(), static_cast<std::size_t>(tensor.num_elements));
                entries_.push_back(std::move(entry));
                return mapped;
            }

            entry->values.resize(static_cast<std::size_t>(tensor.num_elements));
            const SushiRuntime::span<const float> view(entry->values.data(), entry->values.size());
            entries_.push_back(std::move(entry));
            return view;
        });
    }

    Status HostReadback::refresh() const noexcept
    {
        if (backend_ != nullptr)
        {
            return Detail::record_and_run(
                *backend_, [this](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    SushiBLAS::BLASOps blas(recorder);
                    for (const std::unique_ptr<Entry>& entry : entries_)
                        blas.copy(*entry->tensor, entry->pinned);

                    return Status();
                });
        }

        for (const std::unique_ptr<Entry>& entry : entries_)
        {
            SA_TRY(read_elements(*entry->tensor, 0,
                                 SushiRuntime::span<float>(entry->values.data(),
                                                           entry->values.size())));
        }
        return Status();
    }

    void HostReadback::clear() noexcept
    {
        entries_.clear();
    }

} // namespace SushiAI::Vision::Inference
