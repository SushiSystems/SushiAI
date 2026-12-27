# Design map

Each topic maps to one design document.

## Topics

<!-- topics:begin -->
| Topic | State | About |
| --- | --- | --- |
| [ADAPTATION](ADAPTATION/README.md) | Open | How SushiAI adapts, regularises, distils and quantises a model of any domain: parameter freezing, initialisers, shared layers, adapters, objectives and quantisation-aware training. |
| [BUILD_THROUGHPUT](BUILD_THROUGHPUT/README.md) | Open | Single shared-library SYCL device link, SushiBuild adoption, single-pass runtime deployment, shared PCH and host test unity batching |
| [DATASETS](DATASETS/README.md) | Open | How SushiAI reads training data for more than one kind of task, from the layouts data is commonly kept in, without a class per named dataset. |
| [DOMAIN_MODULES](DOMAIN_MODULES/README.md) | Open | How SushiAI keeps each field of use apart from the library every field shares, so that a field can be added, built and removed without an edit to another. |
| [EAGER_FRONT_END](EAGER_FRONT_END/README.md) | Open | How a SushiAI program traces its model again on every step and compiles and records again only the regions whose structure changed. |
| [GRAPH_CAPABILITIES](GRAPH_CAPABILITIES/README.md) | Open | The changes below SushiAI's layers tier that lift the limits found while the language, dataset, model-import and Darknet work was written in October 2026. |
| [LANGUAGE](LANGUAGE/README.md) | Open | How SushiAI trains and runs a decoder-only transformer on text and an encoder that answers typed questions, as the second domain after vision. |
| [LAYERED_EXECUTION](LAYERED_EXECUTION/README.md) | Open | SushiAI's share of the stack's layered execution: it leaves SushiBLAS's engine graph and trains one model over the owner's five machines. |
| [MODEL_IMPORT](MODEL_IMPORT/README.md) | Open | How a model of another framework enters SushiAI once, through one door, and is trained and run afterwards from SushiAI's own files; and how a SushiAI model leaves as another framework's files. |
| [PROFILING](PROFILING/README.md) | Open | How SushiAI measures where a training step and an inference batch spend their time, through SushiProfiler alone, down to the IR node each kernel belongs to. |
| [PROGRAMME](PROGRAMME/README.md) | Open | What SushiAI is being built towards, in what order, and the owner's rulings that fix the shape of the work. |
| [TRAINING_ENGINE](TRAINING_ENGINE/README.md) | Shipped | How SushiAI trains a model: its optimizers, rate schedules, parameter groups, gradient accumulation, weight averaging, update gate and the life of a training run. |
| [VISION](VISION/README.md) | Open | How SushiAI trains and runs detection, segmentation and classification models on images, as the first domain. |
<!-- topics:end -->
