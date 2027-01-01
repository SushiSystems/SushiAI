# registration

## Owns

The five functions that fill the registries with vision rows. `register_nodes` adds the seventeen block
node types, conv, bottleneck, c3k, c3k2, c2f, c3, sppf, c2psa, detect, segment_head, focus,
decoupled_head, patch_embed, vit_block, token_pool, convnext_block and squeeze_excite, to an
`NN::NodeRegistry`, in that order. `register_datasets`
adds the mnist row and the reader row to a `Data::DatasetRegistry`; the reader row's factory is
`Datasets::make_reader_dataset`, its file auditor `Datasets::audit_vision_split`, and its type is `Config::K_READER_DATA_TYPE`, which a data block
with `reader` and no `type` is given. `register_objectives` adds six rows to a
`Train::ObjectiveRegistry`, in this order: `anchor`, whose factory is
`Training::make_anchor_objective`; `anchor_free`, whose factory is
`Training::make_free_objective`; `yolox`, whose factory is
`Training::make_yolox_objective`; `pixel_cross_entropy`, whose factory is
`Training::make_pixel_cross_entropy_objective`; `dice`, whose factory is
`Training::make_dice_objective`; and `focal_tversky`, whose factory is
`Training::make_focal_tversky_objective`.
`register_importers` adds the `darknet` row, whose function is
`Importers::import_darknet_files`, the `ultralytics` row, whose function is
`Importers::import_ultralytics_files`, the `onnx` row, whose function is
`Importers::import_onnx_files`, and the `caffe` row, whose function is
`Importers::import_caffe_files`, to an `IO::ImporterRegistry`. `register_exporters` adds the
`onnx` row, whose function is `Exporters::export_onnx_files`, the `onnx_primitive` row, whose
function is `Exporters::export_onnx_primitive_files`, the `caffe` row, whose
function is `Exporters::export_caffe_files`, and the `darknet` row, whose function is
`Exporters::export_darknet_files`, to an `IO::ExporterRegistry`. Each
returns a `Status`:
success, or the first failure of the registry's `add()`. The header forward-declares the five
registries; their declarations live in `node_registry.hpp`, `dataset_registry.hpp`,
`objective_registry.hpp`, `importer_registry.hpp` and `exporter_registry.hpp`.

## Depends on

- `failure` (`PUBLIC_DEPENDS`).
- `config`, `data`, `nn`, `train`, `vision/blocks`, `vision/datasets`, `vision/detect` and
  `vision/training` (`PRIVATE_DEPENDS`). `config` holds `Config::K_READER_DATA_TYPE` of
  `train_config.hpp`.
- `io` and `vision/importers` (`PRIVATE_DEPENDS`), for the importer rows.
- `vision/exporters` (`PRIVATE_DEPENDS`), for the exporter rows.

## Public entry points

| Header | Declares |
| --- | --- |
| `<SushiAI/vision/registration/registration.hpp>` | `register_nodes`, `register_datasets`, `register_objectives`, `register_importers`, `register_exporters` |
