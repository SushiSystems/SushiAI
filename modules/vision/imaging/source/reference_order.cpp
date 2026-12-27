/**************************************************************************/
/* reference_order.cpp                                                    */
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
 * @file reference_order.cpp
 * @brief Implements the order of the default detection pipeline's stages.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/reference_order.hpp>

#include <utility>

namespace SushiAI::Vision::Imaging
{
    Status add_reference_stages(TransformChain& chain, ReferenceStages stages) noexcept
    {
        SA_TRY(chain.add(std::move(stages.mosaic), stages.mosaic_gate));
        SA_TRY(chain.add(std::move(stages.affine)));
        SA_TRY(chain.add(std::move(stages.colour)));
        if (stages.vertical_flip != nullptr)
            SA_TRY(chain.add(std::move(stages.vertical_flip)));

        return chain.add(std::move(stages.flip));
    }
} // namespace SushiAI::Vision::Imaging
