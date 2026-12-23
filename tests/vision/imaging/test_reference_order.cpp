/**************************************************************************/
/* test_reference_order.cpp                                               */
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
 * @file test_reference_order.cpp
 * @brief Tests the order add_reference_stages appends the reference augmentation's stages in.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/in_memory_partner_source.hpp>
#include <SushiAI/vision/imaging/in_memory_sample_source.hpp>
#include <SushiAI/vision/imaging/reference_order.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;

namespace
{
    /** @brief Records the name of each stage a chain runs, in the order it runs them. */
    using Journal = std::vector<std::string>;

    /** @brief Writes its name into a journal in place of composing a sample. */
    class NamedPartner final : public PartnerTransform
    {
        public:
            explicit NamedPartner(Journal& journal) noexcept : journal_(journal)
            {

            }

            [[nodiscard]] Status apply(SampleCanvas& canvas, const PartnerContext& context,
                                       Random& random) noexcept override
            {
                static_cast<void>(canvas);
                static_cast<void>(context);
                static_cast<void>(random);
                journal_.push_back("mosaic");
                return Status();
            }

            [[nodiscard]] Status check_content(const SampleContent&) const noexcept override
            {
                return Status();
            }

        private:
            /** @brief The journal of the chain. */
            Journal& journal_;
    };

    /** @brief Writes its name into a journal in place of moving a sample. */
    class NamedSpatial final : public SpatialTransform
    {
        public:
            NamedSpatial(Journal& journal, std::string name)
                : journal_(journal), name_(std::move(name))
            {

            }

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override
            {
                static_cast<void>(canvas);
                static_cast<void>(random);
                journal_.push_back(name_);
                return Status();
            }

            [[nodiscard]] Status check_content(const SampleContent&) const noexcept override
            {
                return Status();
            }

        private:
            /** @brief The journal of the chain. */
            Journal& journal_;

            /** @brief The name it writes. */
            std::string name_;
    };

    /** @brief Writes its name into a journal in place of changing colours. */
    class NamedPixel final : public PixelTransform
    {
        public:
            explicit NamedPixel(Journal& journal) noexcept : journal_(journal)
            {

            }

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override
            {
                static_cast<void>(image);
                static_cast<void>(random);
                journal_.push_back("colour");
                return Status();
            }

        private:
            /** @brief The journal of the chain. */
            Journal& journal_;
    };

    /** @brief Returns the reference stages, each writing into @p journal, without a vertical flip. */
    ReferenceStages named_stages(Journal& journal)
    {
        ReferenceStages stages;
        stages.mosaic = std::make_unique<NamedPartner>(journal);
        stages.affine =
            std::unique_ptr<SpatialTransform>(std::make_unique<NamedSpatial>(journal, "affine"));
        stages.colour = std::make_unique<NamedPixel>(journal);
        stages.flip = std::make_unique<NamedSpatial>(journal, "flip");
        return stages;
    }

    /** @brief Runs @p chain over an empty canvas with one in-memory partner. */
    Status run_once(TransformChain& chain)
    {
        InMemorySampleSource samples;
        InMemoryPartnerSource partners({MosaicPartners{}});
        const PartnerContext context{samples, nullptr, partners, 0};
        SampleCanvas canvas;

        return chain.apply(canvas, &context, SampleDraw{});
    }
} // namespace

/** @brief Tests that mosaic, affine, colour, vertical flip and flip run in that order. */
TEST(Small_ReferenceOrder, TheStagesRunInTheReferenceOrder)
{
    Journal journal;
    ReferenceStages stages = named_stages(journal);
    stages.vertical_flip = std::make_unique<NamedSpatial>(journal, "vertical flip");
    TransformChain chain(StreamPolicy::PerStage);

    SA_EXPECT_OK(add_reference_stages(chain, std::move(stages)));
    SA_EXPECT_OK(run_once(chain));

    EXPECT_EQ(journal, (Journal{"mosaic", "affine", "colour", "vertical flip", "flip"}));
}

/** @brief Tests that a null vertical flip leaves the stage out. */
TEST(Small_ReferenceOrder, ANullVerticalFlipLeavesTheStageOut)
{
    Journal journal;
    TransformChain chain(StreamPolicy::PerStage);

    SA_EXPECT_OK(add_reference_stages(chain, named_stages(journal)));
    SA_EXPECT_OK(run_once(chain));

    EXPECT_EQ(chain.size(), 4u);
    EXPECT_EQ(journal, (Journal{"mosaic", "affine", "colour", "flip"}));
}
