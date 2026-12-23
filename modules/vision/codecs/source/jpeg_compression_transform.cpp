/**************************************************************************/
/* jpeg_compression_transform.cpp                                         */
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
 * @file jpeg_compression_transform.cpp
 * @brief Implements the libjpeg round trip of an image through a memory buffer.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/codecs/jpeg_compression_transform.hpp>

#include <csetjmp>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <jpeglib.h>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Vision::Codecs
{
    namespace
    {
        /** @brief Holds everything a round trip and its error handler read and write. */
        struct RoundTrip
        {
            jpeg_compress_struct writer;        /**< The encoder. */
            jpeg_decompress_struct reader;      /**< The decoder. */
            jpeg_error_mgr errors;              /**< Shared by both. */
            std::jmp_buf resume;                /**< Where a fatal error returns. */
            char message[JMSG_LENGTH_MAX];      /**< The library's text for it. */
            unsigned char* bytes;               /**< The compressed buffer, possibly new. */
            unsigned long size;                 /**< Its used size. */
        };

        extern "C"
        {
            /** @brief Records the library's text and returns to the guarded call. */
            [[noreturn]] void abandon_round_trip(j_common_ptr common)
            {
                RoundTrip* trip = static_cast<RoundTrip*>(common->client_data);
                (*common->err->format_message)(common, trip->message);
                std::longjmp(trip->resume, 1);
            }

            /** @brief Writes nothing where the library would print to the standard error. */
            void discard_output(j_common_ptr)
            {

            }
        }

        /** @brief Encodes rows into the session's buffer; false after a fatal error. */
        [[nodiscard]] bool encode(RoundTrip& trip, unsigned char* pixels, JDIMENSION width,
                                  JDIMENSION height, int channels, int quality)
        {
            if (setjmp(trip.resume) != 0)
                return false;

            jpeg_create_compress(&trip.writer);
            jpeg_mem_dest(&trip.writer, &trip.bytes, &trip.size);
            trip.writer.image_width = width;
            trip.writer.image_height = height;
            trip.writer.input_components = channels;
            trip.writer.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            jpeg_set_defaults(&trip.writer);
            jpeg_set_quality(&trip.writer, quality, TRUE);
            jpeg_start_compress(&trip.writer, TRUE);

            const std::size_t stride = static_cast<std::size_t>(width) * channels;
            while (trip.writer.next_scanline < trip.writer.image_height)
            {
                JSAMPROW row = pixels + trip.writer.next_scanline * stride;
                (void)jpeg_write_scanlines(&trip.writer, &row, 1);
            }

            jpeg_finish_compress(&trip.writer);
            return true;
        }

        /** @brief Decodes the session's buffer back into rows; false after a fatal error. */
        [[nodiscard]] bool decode(RoundTrip& trip, unsigned char* pixels, std::size_t stride)
        {
            if (setjmp(trip.resume) != 0)
                return false;

            jpeg_create_decompress(&trip.reader);
            jpeg_mem_src(&trip.reader, trip.bytes, trip.size);
            (void)jpeg_read_header(&trip.reader, TRUE);
            (void)jpeg_start_decompress(&trip.reader);

            while (trip.reader.output_scanline < trip.reader.output_height)
            {
                JSAMPROW row = pixels + trip.reader.output_scanline * stride;
                (void)jpeg_read_scanlines(&trip.reader, &row, 1);
            }

            (void)jpeg_finish_decompress(&trip.reader);
            return true;
        }
    } // namespace

    Result<std::unique_ptr<JpegCompressionTransform>> JpegCompressionTransform::make(
        const JpegCompressionSettings& settings) noexcept
    {
        SA_FAIL_IF(settings.quality_min < 1 || settings.quality_max > 100 ||
                       settings.quality_min > settings.quality_max,
                   StatusCode::InvalidDescription,
                   "JpegCompression: a quality range of [{}, {}] is not inside [1, 100]",
                   settings.quality_min, settings.quality_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<JpegCompressionTransform>(
                new JpegCompressionTransform(settings));
        });
    }

    Status JpegCompressionTransform::apply(Imaging::Image& image,
                                           Imaging::Random& random) noexcept
    {
        const std::int32_t channels = image.channels();
        SA_FAIL_IF(channels != 1 && channels != Imaging::K_RGB_CHANNELS,
                   StatusCode::Incompatible,
                   "JpegCompression: the image has {} channels; JPEG holds 1 or {}", channels,
                   Imaging::K_RGB_CHANNELS);

        const std::int32_t quality =
            settings_.quality_min +
            static_cast<std::int32_t>(random.index(
                static_cast<std::uint32_t>(settings_.quality_max - settings_.quality_min + 1)));

        SA_TRY(SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            compressed_.resize(image.byte_count() + 65536);
            return Status();
        }));

        RoundTrip trip{};
        trip.writer.err = jpeg_std_error(&trip.errors);
        trip.reader.err = trip.writer.err;
        trip.errors.error_exit = &abandon_round_trip;
        trip.errors.output_message = &discard_output;
        trip.writer.client_data = &trip;
        trip.reader.client_data = &trip;
        trip.bytes = compressed_.data();
        trip.size = static_cast<unsigned long>(compressed_.size());

        const bool is_done =
            encode(trip, image.data(), static_cast<JDIMENSION>(image.width()),
                   static_cast<JDIMENSION>(image.height()), channels, quality) &&
            decode(trip, image.data(), image.row_bytes());

        jpeg_destroy_compress(&trip.writer);
        jpeg_destroy_decompress(&trip.reader);
        if (trip.bytes != compressed_.data())
            std::free(trip.bytes);

        SA_FAIL_IF(!is_done, StatusCode::InvalidFile, "JpegCompression: {}", trip.message);
        return Status();
    }
} // namespace SushiAI::Vision::Codecs
