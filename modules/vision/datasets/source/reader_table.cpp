/**************************************************************************/
/* reader_table.cpp                                                       */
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
 * @file reader_table.cpp
 * @brief Implements the table of the format readers a data section may name.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/datasets/reader_table.hpp>

#include <cstddef>
#include <iterator>
#include <vector>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/cifar.hpp>
#include <SushiAI/vision/datasets/coco_json.hpp>
#include <SushiAI/vision/datasets/csv.hpp>
#include <SushiAI/vision/datasets/idx.hpp>
#include <SushiAI/vision/datasets/image_file.hpp>
#include <SushiAI/vision/datasets/image_folder.hpp>
#include <SushiAI/vision/datasets/mask_png.hpp>
#include <SushiAI/vision/datasets/voc_xml.hpp>
#include <SushiAI/vision/datasets/yolo_txt.hpp>

#include "disk.hpp"

namespace SushiAI::Vision::Datasets
{
    namespace
    {
        /** @brief Names this unit in a message. */
        constexpr std::string_view K_TABLE = "reader table";

        /** @brief Names the key of the annotation file of coco_json. */
        constexpr std::string_view K_ANNOTATIONS_KEY = "annotations";

        /** @brief Names the key of the image folder of coco_json and of mask_png. */
        constexpr std::string_view K_IMAGES_KEY = "images";

        /** @brief Names the key that makes coco_json keep polygons. */
        constexpr std::string_view K_POLYGONS_KEY = "polygons";

        /** @brief Names the key of the class list of voc_xml. */
        constexpr std::string_view K_CLASS_NAMES_KEY = "class_names";

        /** @brief Names the key that makes voc_xml keep objects marked as difficult. */
        constexpr std::string_view K_KEEP_DIFFICULT_KEY = "keep_difficult";

        /** @brief Names the key of the mask folder of mask_png. */
        constexpr std::string_view K_MASKS_KEY = "masks";

        /** @brief Names the key of what the stem of an image of mask_png ends in. */
        constexpr std::string_view K_IMAGE_SUFFIX_KEY = "image_suffix";

        /** @brief Names the key of what the stem of a mask of mask_png ends in. */
        constexpr std::string_view K_MASK_SUFFIX_KEY = "mask_suffix";

        /** @brief Names the key of the image file of idx. */
        constexpr std::string_view K_IDX_IMAGE_FILE_KEY = "image_file";

        /** @brief Names the key of the label file of idx. */
        constexpr std::string_view K_IDX_LABEL_FILE_KEY = "label_file";

        /** @brief Names the key of the file of csv. */
        constexpr std::string_view K_FILE_KEY = "file";

        /** @brief Names the key of the feature columns of csv. */
        constexpr std::string_view K_FEATURES_KEY = "features";

        /** @brief Names the key of the loss weight column of csv. */
        constexpr std::string_view K_WEIGHT_COLUMN_KEY = "weight_column";

        /** @brief Names the key of the target columns of csv. */
        constexpr std::string_view K_TARGETS_KEY = "targets";

        /** @brief Pairs a class count with the CIFAR labels that have it. */
        struct CIFARLabels
        {
            std::int32_t classes; /**< Classes the labels span. */
            CIFARVariant variant; /**< Record form and label that span them. */
        };

        /** @brief Holds the labels the cifar reader can take; the first is the default. */
        constexpr CIFARLabels K_CIFAR_LABELS[] = {
            CIFARLabels{10, CIFARVariant::CIFAR10},
            CIFARLabels{100, CIFARVariant::CIFAR100Fine},
            CIFARLabels{20, CIFARVariant::CIFAR100Coarse},
        };

        /** @brief Returns the labels of @p classes, the default for 0, or null for neither. */
        [[nodiscard]] const CIFARLabels* find_cifar_labels(std::int32_t classes) noexcept
        {
            if (classes == 0)
                return &K_CIFAR_LABELS[0];

            for (const CIFARLabels& labels : K_CIFAR_LABELS)
            {
                if (labels.classes == classes)
                    return &labels;
            }

            return nullptr;
        }

        /** @brief Reads a split of images with one label text file per image. */
        [[nodiscard]] Result<SampleList> read_yolo_txt_request(const ReaderRequest& request)
        {
            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                YOLOTxtOptions options;
                options.root = request.root;
                options.split = request.split;
                options.class_count = request.class_count;
                return request.storage.source != nullptr ? read_yolo_txt(options, *request.storage.source)
                                                 : read_yolo_txt(options);
            });
        }

        /** @brief Reads a split kept as one folder of images per class. */
        [[nodiscard]] Result<SampleList> read_image_folder_request(const ReaderRequest& request)
        {
            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                ImageFolderOptions options;
                options.root = request.root;
                options.split = request.split;
                return request.storage.source != nullptr ? read_image_folder(options, *request.storage.source)
                                                 : read_image_folder(options);
            });
        }

        /**
         * @brief Reads a split of CIFAR binary files; the class count selects the labels.
         * @return The list of CIFAR-10 for 0 or 10 classes, of the fine CIFAR-100 labels for
         *         100 and of the coarse ones for 20; InvalidDescription for another count.
         */
        [[nodiscard]] Result<SampleList> read_cifar_request(const ReaderRequest& request)
        {
            const CIFARLabels* const labels = find_cifar_labels(request.class_count);
            SA_FAIL_IF(labels == nullptr, StatusCode::InvalidDescription,
                       "the cifar reader has no labels of {} classes; it reads 10 (CIFAR-10), "
                       "100 (CIFAR-100, fine) or 20 (CIFAR-100, coarse)",
                       request.class_count);

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                CIFAROptions options;
                options.root = request.root;
                options.split = request.split;
                options.variant = labels->variant;
                return request.storage.source != nullptr ? read_cifar(options, *request.storage.source)
                                                 : read_cifar(options);
            });
        }

        /** @brief Returns "<context> '<key>'", what a diagnostic calls a value of a request. */
        [[nodiscard]] std::string named(const ReaderRequest& request, std::string_view key)
        {
            return request.context + " '" + std::string(key) + "'";
        }

        /**
         * @brief Returns the string a request's section holds under a key; none when absent.
         * @return The string, or InvalidDescription when the value is no string.
         */
        [[nodiscard]] Result<std::string> text_of(const ReaderRequest& request,
                                                  std::string_view key)
        {
            const Config::Value absent = Config::Value::string(std::string());
            SA_TRY_ASSIGN(const std::string& text,
                          request.section.at_or(key, absent).as_string(named(request, key)));
            return text;
        }

        /**
         * @brief Returns the boolean a request's section holds under a key; false when absent.
         * @return The boolean, or InvalidDescription when the value is no boolean.
         */
        [[nodiscard]] Result<bool> flag_of(const ReaderRequest& request, std::string_view key)
        {
            const Config::Value absent = Config::Value::boolean(false);
            return request.section.at_or(key, absent).as_bool(named(request, key));
        }

        /**
         * @brief Returns the strings a request's section lists under a key; none when absent.
         * @return The strings, or InvalidDescription when the value is no array of strings.
         */
        [[nodiscard]] Result<std::vector<std::string>> names_of(const ReaderRequest& request,
                                                                std::string_view key)
        {
            const Config::Value absent = Config::Value::array({});
            const std::string name = named(request, key);
            std::vector<std::string> names;

            SA_TRY_ASSIGN(const std::vector<Config::Value>& entries,
                          request.section.at_or(key, absent).as_array(name));
            for (const Config::Value& entry : entries)
            {
                SA_TRY_ASSIGN(const std::string& text, entry.as_string(name));
                names.push_back(text);
            }

            return names;
        }

        /** @brief Lists the keys the coco_json row reads. */
        constexpr std::string_view K_COCO_JSON_KEYS[] = {K_ANNOTATIONS_KEY, K_IMAGES_KEY,
                                                         K_POLYGONS_KEY};

        /** @brief Lists the keys the voc_xml row reads. */
        constexpr std::string_view K_VOC_XML_KEYS[] = {K_CLASS_NAMES_KEY, K_KEEP_DIFFICULT_KEY};

        /** @brief Lists the keys the mask_png row reads. */
        constexpr std::string_view K_MASK_PNG_KEYS[] = {K_IMAGES_KEY, K_MASKS_KEY,
                                                       K_IMAGE_SUFFIX_KEY, K_MASK_SUFFIX_KEY};

        /** @brief Lists the keys the idx row reads. */
        constexpr std::string_view K_IDX_KEYS[] = {K_IDX_IMAGE_FILE_KEY, K_IDX_LABEL_FILE_KEY};

        /**
         * @brief Reads a split kept as an IDX image file and an IDX label file.
         * @return The list; InvalidDescription when "image_file" or "label_file" is no string.
         */
        [[nodiscard]] Result<SampleList> read_idx_request(const ReaderRequest& request)
        {
            IDXOptions options;
            options.root = request.root;
            options.split = request.split;
            SA_TRY_ASSIGN(options.image_file, text_of(request, K_IDX_IMAGE_FILE_KEY));
            SA_TRY_ASSIGN(options.label_file, text_of(request, K_IDX_LABEL_FILE_KEY));

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_idx(options, *request.storage.source)
                                                 : read_idx(options);
            });
        }

        /** @brief Lists the keys the image_file row reads. */
        constexpr std::string_view K_IMAGE_FILE_KEYS[] = {K_FILE_KEY};

        /**
         * @brief Reads the one image file the section names below the root.
         * @return The list, or InvalidDescription when "file" is no string.
         */
        [[nodiscard]] Result<SampleList> read_image_file_request(const ReaderRequest& request)
        {
            ImageFileOptions options;
            options.root = request.root;
            options.class_count = request.class_count;
            SA_TRY_ASSIGN(options.file, text_of(request, K_FILE_KEY));

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_image_file(options, *request.storage.source)
                                                 : read_image_file(options);
            });
        }

        /** @brief Lists the keys the csv row reads. */
        constexpr std::string_view K_CSV_KEYS[] = {K_FILE_KEY, K_FEATURES_KEY, K_TARGETS_KEY,
                                                   K_WEIGHT_COLUMN_KEY};

        /**
         * @brief Reads one annotation JSON and its image folder.
         * @return The list, or InvalidDescription when "annotations" or "images" is no string, or
         *         "polygons" no boolean.
         */
        [[nodiscard]] Result<SampleList> read_coco_json_request(const ReaderRequest& request)
        {
            COCOJSONOptions options;
            options.root = request.root;
            options.split = request.split;
            SA_TRY_ASSIGN(options.annotation_file, text_of(request, K_ANNOTATIONS_KEY));
            SA_TRY_ASSIGN(options.image_folder, text_of(request, K_IMAGES_KEY));
            SA_TRY_ASSIGN(const bool polygons, flag_of(request, K_POLYGONS_KEY));
            options.segmentation = polygons ? COCOSegmentation::Polygons
                                            : COCOSegmentation::Ignored;

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_coco_json(options, *request.storage.source)
                                                 : read_coco_json(options);
            });
        }

        /**
         * @brief Reads a split of images with one XML annotation per image.
         * @return The list, or InvalidDescription when "class_names" is no array of strings or
         *         "keep_difficult" no boolean.
         */
        [[nodiscard]] Result<SampleList> read_voc_xml_request(const ReaderRequest& request)
        {
            VOCXMLOptions options;
            options.root = request.root;
            options.split = request.split;
            SA_TRY_ASSIGN(options.class_names, names_of(request, K_CLASS_NAMES_KEY));
            SA_TRY_ASSIGN(const bool keep_difficult, flag_of(request, K_KEEP_DIFFICULT_KEY));
            options.difficult = keep_difficult ? VOCDifficult::Kept : VOCDifficult::Dropped;

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_voc_xml(options, *request.storage.source)
                                                 : read_voc_xml(options);
            });
        }

        /**
         * @brief Reads a split of images with one PNG mask per image; the class count is read.
         * @return The list, or InvalidDescription when "images", "masks", "image_suffix" or
         *         "mask_suffix" is no string.
         */
        [[nodiscard]] Result<SampleList> read_mask_png_request(const ReaderRequest& request)
        {
            SA_TRY_ASSIGN(const std::string images, text_of(request, K_IMAGES_KEY));
            SA_TRY_ASSIGN(const std::string masks, text_of(request, K_MASKS_KEY));

            MaskPNGOptions options;
            options.root = request.root;
            options.split = request.split;
            options.class_count = request.class_count;
            SA_TRY_ASSIGN(options.image_suffix, text_of(request, K_IMAGE_SUFFIX_KEY));
            SA_TRY_ASSIGN(options.mask_suffix, text_of(request, K_MASK_SUFFIX_KEY));
            if (!images.empty())
                options.image_folder = images;
            if (!masks.empty())
                options.mask_folder = masks;

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_mask_png(options, *request.storage.source)
                                                 : read_mask_png(options);
            });
        }

        /**
         * @brief Reads the feature and the target columns of one CSV file.
         * @return The list, or InvalidDescription when "file" is no string, or "features" or
         *         "targets" no array of strings.
         */
        [[nodiscard]] Result<SampleList> read_csv_request(const ReaderRequest& request)
        {
            CSVOptions options;
            options.root = request.root;
            options.split = request.split;
            SA_TRY_ASSIGN(options.file, text_of(request, K_FILE_KEY));
            SA_TRY_ASSIGN(options.features, names_of(request, K_FEATURES_KEY));
            SA_TRY_ASSIGN(options.targets, names_of(request, K_TARGETS_KEY));
            SA_TRY_ASSIGN(options.weight_column, text_of(request, K_WEIGHT_COLUMN_KEY));

            return Detail::at_boundary(K_TABLE, [&]() -> Result<SampleList>
            {
                return request.storage.source != nullptr ? read_csv(options, *request.storage.source)
                                                 : read_csv(options);
            });
        }

        /** @brief Returns the keys of a row as the span a ReaderEntry holds. */
        template <std::size_t Count>
        [[nodiscard]] SushiRuntime::span<const std::string_view> keys_of(
            const std::string_view (&keys)[Count]) noexcept
        {
            return SushiRuntime::span<const std::string_view>(keys, Count);
        }
    } // namespace

    SushiRuntime::span<const ReaderEntry> reader_table() noexcept
    {
        // The rows hold spans, so they are built on the first call and not at compile time.
        static const ReaderEntry K_READERS[] = {
            ReaderEntry{"yolo_txt", &read_yolo_txt_request, {}},
            ReaderEntry{"image_folder", &read_image_folder_request, {}},
            ReaderEntry{"image_file", &read_image_file_request, keys_of(K_IMAGE_FILE_KEYS)},
            ReaderEntry{"idx", &read_idx_request, keys_of(K_IDX_KEYS)},
            ReaderEntry{"cifar", &read_cifar_request, {}},
            ReaderEntry{"coco_json", &read_coco_json_request, keys_of(K_COCO_JSON_KEYS)},
            ReaderEntry{"voc_xml", &read_voc_xml_request, keys_of(K_VOC_XML_KEYS)},
            ReaderEntry{"mask_png", &read_mask_png_request, keys_of(K_MASK_PNG_KEYS)},
            ReaderEntry{"csv", &read_csv_request, keys_of(K_CSV_KEYS)},
        };

        return SushiRuntime::span<const ReaderEntry>(K_READERS, std::size(K_READERS));
    }

    const ReaderEntry* find_reader(std::string_view name) noexcept
    {
        for (const ReaderEntry& row : reader_table())
        {
            if (row.name == name)
                return &row;
        }

        return nullptr;
    }
} // namespace SushiAI::Vision::Datasets
