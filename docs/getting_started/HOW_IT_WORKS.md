# How it works

Below is a whole training run: a small classifier with 32 inputs and 6 classes, trained on
synthetic data. Skim the code first. The four things that matter are explained under it. If you'd
rather type along from an empty folder, use the [tutorial](TUTORIAL.md).

```cpp
#include <SushiAI/SushiAI.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiBLAS/SushiBLAS.hpp>

namespace sb = SushiBLAS;

sa::Status train()
{
    SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime());
    sb::Engine engine(runtime);
    sa::RuntimeExecutionBackend backend(runtime, engine);

    // 32 inputs, one hidden layer of 128, 6 classes.
    sa::NN::Sequential model{
        sa::NN::Linear{32, 128}, sa::NN::ReLU{}, sa::NN::Linear{128, 6},
    };

    // Trace, add cross-entropy, differentiate, insert casts, fuse: all IR-to-IR,
    // no device work yet. The trailing arguments default to float32, every
    // fusion and one element type everywhere; pass a pointer to a
    // sa::Graph::MixedPrecisionPolicy as `precision` for fp16 products.
    SA_TRY_ASSIGN(sa::Train::TrainingGraph built,
                  sa::Train::build_classifier(model, 32, 32, 6));

    SA_TRY_ASSIGN(sa::NN::ModelState state, sa::NN::ModelState::create(engine, model));
    sa::Graph::TensorPool pool(engine);
    SA_TRY_ASSIGN(std::vector<sa::Optim::ParameterSlot> parameters,
                  sa::Train::bind_parameters(backend, built, state, pool));
    SA_TRY(sa::NN::initialize(backend, state));

    SA_TRY_ASSIGN(std::unique_ptr<sa::Optim::AdamW> optimizer,
                  sa::Optim::AdamW::make(backend, std::move(parameters)));

    // The objective build_classifier traced; it feeds and measures every step.
    const sa::Train::CrossEntropyObjective objective(32, 6, sa::DType::Float32);

    // Trainer::make lowers and compiles; it is the only compile of the run.
    SA_TRY_ASSIGN(std::unique_ptr<sa::Train::Trainer> trainer,
                  sa::Train::Trainer::make(backend, built, pool, objective, *optimizer));

    sa::Data::SyntheticOptions synthetic;
    synthetic.features = 32;
    synthetic.classes = 6;
    SA_TRY_ASSIGN(std::unique_ptr<sa::Data::SyntheticClassification> data,
                  sa::Data::SyntheticClassification::make(backend, synthetic));

    SA_TRY_ASSIGN(const sa::Train::RunReport report, trainer->fit(*data));
    std::cout << report.to_string();   // reports compiles: 1
    return sa::Status();
}
```
Source: not compiled

1. `Sequential` is the model. You list the layers in order and that's the definition.
2. `build_classifier` records the forward pass, the loss and the gradients as one graph. Nothing
   has run on the GPU yet.
3. `Trainer::make` compiles that graph. This is the only compile in the whole run.
4. `fit` replays the compiled graph for every batch.

Anything that can fail returns a `Result` or a `Status`. `SA_TRY` and `SA_TRY_ASSIGN` hand the
error back to your caller, so you don't write the `if` each time.

You never write GPU code. SushiAI turns the graph into SushiBLAS calls and SushiBLAS runs them on
the device. [The architecture page](../architecture/ARCHITECTURE.md) shows how that works.

To run this for real, use `sa run sushiai_example`. Its source is
`applications/examples/source/example.cpp`, the same program, and it trains on MNIST if you have
the files.
