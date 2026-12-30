# cli.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""SushiAI developer CLI (`sa`).

Thin Typer layer: commands only parse arguments and delegate to the service
layer in ``sushiai.services``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import typer
from sushicore.build_purpose import Purpose, runs_on_option
from sushicore.clean_command import ToolchainTrees, register_clean_command
from sushicore.command_surface import (K_KEEP_GOING_HELP, register_devices_command,
                                       register_records_commands)
from sushicore.command_surface.toolchain_command import register_toolchain_command
from sushicore.diag_commands import register_diagnostic_commands
from sushicore.docs_bundle import ApiSource, register_docs_commands
from sushicore.entry import run as run_entry
from sushicore.machine_device_chooser import machine_device_chooser
from sushicore.provision.commands import ModuleProvision, register_provision_commands
from sushicore.provision.package_command import register_package_command
from sushicore.provision.toolchains.registry import DEFAULT_REGISTRY
from sushicore.root_options import register_root_options
from sushicore.toolchain_chooser import ToolchainChooser
from sushicore.toolchain_tree import toolchain_base
from sushicore.typer_help import help_group

try:
    from click import get_current_context
except ImportError:  # typer 0.27 and later carry their own copy of click
    from typer._click.globals import get_current_context

from . import console
from .aliases import K_ALIASES
from .config import PROFILE, config_dir, find_project_root, load_config
from .services import build_trees
from .services import profiler as profiler_svc
from .services import api_docs as docs_svc
from .services import build as build_svc
from .services.build_request import BuildRequest
from .services import clean_target as clean_svc
from .services import demo as demo_svc
from .services.diag import DIAGNOSTICS
from .services import run as run_svc
from .services import testing as test_svc
from .services.build_trees import TreeChoice
from .services.build_type import K_DEFAULT_TYPE, BuildType
from .services.suite import Suite
from .services.sanitizer import Sanitizer
from .services.toolbox import Toolbox, default_toolbox

K_DISTRIBUTION = "sushiai-cli"
K_PROJECT = "Project"
K_MODELS = "Models"
K_DIAGNOSTICS = "Diagnostics"
K_TOOLCHAIN = "Toolchain"
K_HELP_FLAG = "--help"
K_TRAIN_TARGET = "sushiai_train"
K_INFERENCE_TARGET = "sushiai_inference"
K_IMPORT_TARGET = "sushiai_import"
K_EXPORT_TARGET = "sushiai_export"
K_TOKENIZE_TARGET = "sushiai_tokenize"
K_LR_FIND_TARGET = "sushiai_lr_find"
K_INSPECT_TARGET = "sushiai_inspect"
K_AUDIT_TARGET = "sushiai_audit"
K_PRUNE_TARGET = "sushiai_prune"
K_QUANTIZE_TARGET = "sushiai_quantize"
K_API_XML = "build/docs/api-site/xml"
K_FORWARDING = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "help_option_names": [],
}
K_DEMO_MLP_EXAMPLES = (
    "sa demo mlp  # Train with the defaults\n"
    "sa demo mlp --epochs 4 --optimizer sgd  # Flags go to the demo unchanged"
)

_help_group = help_group(console.current)

app = typer.Typer(
    name="sa",
    cls=_help_group,
    help="SushiAI developer CLI — build, test, and run SushiAI.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

register_root_options(app, distribution=K_DISTRIBUTION)


def _show_page_while_unbuilt(ctx: typer.Context, target: str) -> None:
    """Prints the command's own help page when help was asked for and *target* is not built."""
    if K_HELP_FLAG in ctx.args and not run_svc.is_built(_toolbox(), target):
        typer.echo(ctx.get_help())


def _distributed_option(what: str) -> bool:
    """Returns the --distributed option of a command that *what* from a build tree."""
    return typer.Option(False, "--distributed", help=f"{what} the tree built with --distributed.")


def _toolbox() -> Toolbox:
    """Returns the toolbox the running command was given, else the one of a real run."""
    context = get_current_context(silent=True)
    given = context.find_object(Toolbox) if context is not None else None
    return given if given is not None else default_toolbox()


def _print_error(message: str) -> None:
    """Prints one error line through the console, which is built only now."""
    console.error(message)


@app.command(
    "build",
    rich_help_panel=K_PROJECT,
    epilog="sa build  # Build the debug configuration, in build/default-debug\n"
           "sa build --type release  # Its own tree, build/default-release\n"
           "sa build --sanitize address-undefined  # build/asan-debug\n"
           "sa build --report  # Measure time and memory per kind of edge\n"
           "sa build --keep-going  # Show the errors of independent sources in one run\n"
           "sa build --distributed  # Also build the distributed layer and sushiai_worker\n"
           "sa build --type release --runs-on any-machine  # The tree `sa package` archives\n"
           "sa build --sycl-targets \"spir64;nvidia_gpu_sm_86\"  # AOT device targets\n"
           "sa build -D SA_BUILD_TESTS=OFF  # Pass a CMake cache variable through",
)
def build(
    type: BuildType = typer.Option(
        K_DEFAULT_TYPE, "--type", "-t", case_sensitive=False,
        help="Build type: release | debug | relwithdebinfo. Each type has its own tree, "
             "build/<name>-<type>."),
    define: Optional[list[str]] = typer.Option(
        None, "--define", "-D", metavar="VAR=VALUE",
        help="Pass a CMake cache variable through to configure. Repeatable. "
             "Quote values containing ';', e.g. -D SA_SANITIZE=\"address;undefined\"."),
    sanitize: Optional[Sanitizer] = typer.Option(
        None, "--sanitize", case_sensitive=False,
        help="Sanitizers for host code: none | address-undefined | thread. "
             "A set builds in a tree of its own, build/asan-<type> or build/tsan-<type>."),
    sycl_targets: Optional[str] = typer.Option(
        None, "--sycl-targets", metavar="LIST",
        help="Ahead-of-time device targets, e.g. \"spir64;nvidia_gpu_sm_86\". They go to the "
             "SushiBLAS package, so another list is another package. Left out, the list of "
             "the last build stays; an empty string clears it."),
    distributed: bool = typer.Option(
        False, "--distributed/--no-distributed",
        help="Build the distributed layer of the stack, modules/core/distribution and "
             "sushiai_worker, in a tree of its own: build/distributed-<type>."),
    runs_on: Optional[Purpose] = runs_on_option("build"),
    report: bool = typer.Option(
        False, "--report",
        help="After the build, print the count and wall time per kind of edge, the peak "
             "memory and the slowest edges, and write build_report.json into the tree."),
    jobs: Optional[int] = typer.Option(
        None, "--jobs", "-j", min=1,
        help="Compile jobs. When omitted, the build_jobs config key, else the hardware threads "
             "(CMAKE_BUILD_PARALLEL_LEVEL when it is set)."),
    keep_going: bool = typer.Option(False, "--keep-going", help=K_KEEP_GOING_HELP),
    build_dir: Optional[str] = typer.Option(
        None, "--build-dir", metavar="PATH",
        help="Build in this tree, below the checkout, instead of build/<name>-<type>."),
    lean: bool = typer.Option(
        False, "--lean",
        help="Build what a consumer package ships: the libraries, sushiai_import and the "
             "shared libraries they load. No tests, other programs or examples."),
) -> None:
    """Configure and build the project.

    Cache variables set with -D persist in the build tree, so dropping the
    flag on a later run does not unset them; pass VAR= to clear one, or
    remove the tree with `sa clean --yes` to start over.
    """
    raise typer.Exit(build_svc.build(_toolbox(), BuildRequest(
        TreeChoice(type, sanitize, distributed, runs_on=runs_on), build_dir=build_dir,
        defines=define or (), lean=lean, sycl_targets=sycl_targets, jobs=jobs,
        keep_going=keep_going, report=report)))


@app.command(
    "test",
    rich_help_panel=K_PROJECT,
    epilog="sa test  # Run the small and medium tests\n"
           "sa test --label small\n"
           "sa test --type release  # Test build/default-release\n"
           "sa test --filter 'Small_Version.*' --repeat 5  # Hunt a flaky test",
)
def test(
    suite: Suite = typer.Option(
        Suite.gating, "--label", "-l", case_sensitive=False,
        help="Which size to run: small, medium or large; 'gating' runs small and medium "
             "without the quarantined, 'all' runs every CTest test, and 'package' runs "
             "none of them and builds tests/package/ against a fresh install prefix."),
    filter: Optional[str] = typer.Option(
        None, "--filter", "-f", help="GoogleTest filter over 'Suite.Case' names, such as 'Small_Version.*'."),
    repeat: int = typer.Option(
        0, "--repeat", "-r", min=0,
        help="Re-run each test up to N times, stopping on the first failure "
             "(ctest --repeat until-fail). Handy for hunting flaky tests."),
    jobs: Optional[int] = typer.Option(
        None, "--jobs", "-j", min=1,
        help="Tests run at once. When omitted, the build_jobs config key, else the hardware "
             "threads less four, lowered to fit the free memory."),
    memory_limit: Optional[float] = typer.Option(
        None, "--memory-limit", min=0.0, metavar="GB",
        help="Ceiling on the memory the run may commit, in gigabytes; 0 applies none. "
             "Defaults to SA_MEMORY_LIMIT_GB, or half of the machine's memory."),
    cli: bool = typer.Option(
        False, "--cli", help="Run this CLI's own pytest tests of the label instead."),
    type: BuildType = typer.Option(
        K_DEFAULT_TYPE, "--type", "-t", case_sensitive=False,
        help="The build type whose tree runs the tests: release | debug | relwithdebinfo."),
    sanitize: Optional[Sanitizer] = typer.Option(
        None, "--sanitize", case_sensitive=False,
        help="Run the tests of the sanitizer tree: address-undefined | thread."),
    distributed: bool = _distributed_option("Run the tests of"),
    runs_on: Optional[Purpose] = runs_on_option("test"),
) -> None:
    """Run the test suite via CTest labels.

    For GTest-level knobs (per-case filtering, shuffle, break-on-failure) run
    a tier's program directly: sa run sushiai_core_tests -- --gtest_filter=Small_Version.*

    --label package is the exception: it runs no CTest at all, so --filter,
    --repeat and --jobs are rejected there.
    """
    raise typer.Exit(test_svc.test(
        _toolbox(), suite, filter, repeat, memory_limit, cli, jobs,
        TreeChoice(type, sanitize, distributed, runs_on=runs_on)))


@app.command(
    "run",
    rich_help_panel=K_PROJECT,
    epilog="sa run  # Run the configured default target\n"
           "sa run sushiai_example\n"
           "sa run --type release sushiai_example  # Run from build/default-release\n"
           "sa run --pick  # Pick an example from a list\n"
           "sa run --pick --all  # Pick from every program, tests and benchmarks included\n"
           "sa run sushiai_core_tests -- --gtest_filter=Small_Version.*  # Pass the rest on",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run(
    ctx: typer.Context,
    target: Optional[str] = typer.Argument(
        None, help="Executable name to run (exact, then substring match)."),
    pick: bool = typer.Option(
        False, "--pick", help="Interactively pick an example."),
    sort: bool = typer.Option(
        False, "--sort", hidden=True, callback=K_ALIASES.flag_announcer("sa run --sort"),
        help="The old spelling of --pick."),
    list_all: bool = typer.Option(
        False, "--all", help="With --pick, also list the test and benchmark programs."),
    memory_limit: Optional[float] = typer.Option(
        None, "--memory-limit", min=0.0, metavar="GB",
        help="Ceiling on the memory the run may commit, in gigabytes; 0 applies none. "
             "Defaults to SA_MEMORY_LIMIT_GB, or half of the machine's memory."),
    type: BuildType = typer.Option(
        K_DEFAULT_TYPE, "--type", "-t", case_sensitive=False,
        help="The build type whose tree holds the executable: release | debug | relwithdebinfo."),
    sanitize: Optional[Sanitizer] = typer.Option(
        None, "--sanitize", case_sensitive=False,
        help="Run from the sanitizer tree: address-undefined | thread."),
    distributed: bool = _distributed_option("Run from"),
    runs_on: Optional[Purpose] = runs_on_option("run"),
) -> None:
    """Run a built executable. Args after `--` are forwarded to it."""
    raise typer.Exit(run_svc.run(
        _toolbox(), target=target, sort=pick or sort, app_args=list(ctx.args),
        memory_limit_gb=memory_limit, list_all=list_all,
        choice=TreeChoice(type, sanitize, distributed, runs_on=runs_on)))


register_clean_command(
    app, lambda ctx: clean_svc.clean_target(_toolbox()), program="sa", panel=K_PROJECT,
    variants=build_trees.K_TREE_VARIANTS,
    names={None: build_trees.K_DEFAULT_TREE,
           **{sanitizer.value: name for sanitizer, name in build_trees.K_SANITIZER_TREES.items()}},
    build_types=[build_type.value for build_type in BuildType],
    toolchains=ToolchainTrees(DEFAULT_REGISTRY.names(), lambda target: target.toolchain))

register_toolchain_command(
    app,
    ToolchainChooser(program=PROFILE.program, console=console, load_config=load_config,
                     find_root=find_project_root, config_dir=config_dir),
    program=PROFILE.program, names=DEFAULT_REGISTRY.names(), panel=K_TOOLCHAIN)

register_devices_command(app, machine_device_chooser(PROFILE.program, console, settings=load_config),
                         program=PROFILE.program, panel=K_TOOLCHAIN)


def _api_source() -> ApiSource:
    """Returns how `sa` builds the API reference and where Doxygen leaves its XML."""
    return ApiSource(
        build=lambda: docs_svc.docs(_toolbox()), xml_dir=find_project_root() / K_API_XML)


def _docs_alias() -> None:
    """Builds the API reference; the callback behind the old spelling `sa doxygen`."""
    raise typer.Exit(docs_svc.docs(_toolbox()))


register_docs_commands(
    app,
    program=PROFILE.program,
    panel=K_PROJECT,
    project_root=find_project_root,
    api=_api_source,
    report=lambda line: _toolbox().console.success(line),
    group_cls=_help_group,
)

register_records_commands(
    app,
    program=PROFILE.program,
    project_root=find_project_root,
    report=lambda line: _toolbox().console.success(line),
    group_cls=_help_group,
)

K_ALIASES.command(app, "doxygen", _docs_alias, "sa doxygen")


demo_app = typer.Typer(
    cls=_help_group,
    help="Run a SushiAI showcase demo.",
    no_args_is_help=True,
    epilog=K_DEMO_MLP_EXAMPLES,
)
app.add_typer(demo_app, name="demo", rich_help_panel=K_MODELS)


@demo_app.command("mlp", epilog=K_DEMO_MLP_EXAMPLES, context_settings=K_FORWARDING)
def demo_mlp(ctx: typer.Context) -> None:
    """Train an MLP end to end and report the compile count (AI-7 showcase).

    Flags are forwarded verbatim to the demo; once it is built,
    `sa demo mlp --help` prints its full list.
    """
    _show_page_while_unbuilt(ctx, demo_svc.demo_target("mlp") or "")
    raise typer.Exit(demo_svc.demo(_toolbox(), "mlp", list(ctx.args)))


@app.command(
    "train",
    rich_help_panel=K_MODELS,
    epilog="sa train applications/examples/heavy_mlp/train.json\n"
           "sa train train.json --profile profile.json",
    context_settings=K_FORWARDING,
)
def train(
    ctx: typer.Context,
    distributed: bool = _distributed_option("Run the trainer of"),
    runs_on: Optional[Purpose] = runs_on_option("run"),
) -> None:
    """Train a model described by a JSON configuration.

    Usage: sa train <train.json> [--profile <profile.json>]. The configuration
    names the architecture file, the objective, the data, the optimizer, the
    epoch count and where to write the checkpoint; paths inside it resolve
    against its own directory. --profile records the run with SushiProfiler
    as the profile configuration says; `sa profile` reads the record.
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_TRAIN_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_TRAIN_TARGET, "SushiAI Train", list(ctx.args),
                        TreeChoice(distributed=distributed, runs_on=runs_on)))


@app.command(
    "lr-find",
    rich_help_panel=K_MODELS,
    epilog="sa lr-find applications/examples/heavy_mlp/train.json\n"
           "sa lr-find train.json --min-rate 1e-6 --max-rate 1 --steps 200",
    context_settings=K_FORWARDING,
)
def lr_find(ctx: typer.Context) -> None:
    """Sweep the learning rate of a training file and suggest one.

    Usage: sa lr-find <train.json> [--min-rate <rate>] [--max-rate <rate>]
    [--steps <count>] [--smoothing <weight>] [--stop-factor <factor>]. The
    program builds the model, the data, the objective and the optimizer the
    file describes, trains while the rate climbs from the first to the last,
    prints the loss at each rate and the rate it suggests, and writes no file.
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_LR_FIND_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_LR_FIND_TARGET, "SushiAI LR Find", list(ctx.args)))


@app.command(
    "inspect",
    rich_help_panel=K_MODELS,
    epilog="sa inspect model applications/examples/heavy_mlp/model.json\n"
           "sa inspect training train.json --budget-mib 8192",
    context_settings=K_FORWARDING,
)
def inspect(ctx: typer.Context) -> None:
    """List a model's state, or dry-run a training file on the host.

    Usage: sa inspect model <model.json>, or sa inspect training <train.json>
    [--budget-mib <count>]. The first lists every parameter and buffer of the
    model and allocates no tensor. The second builds the run the file
    describes on the host, with no device and without running a step, and
    prints the model's state, what the fusion pass did and refused, and the
    bytes the run holds. Arguments are forwarded verbatim to the program,
    --help included once it is built.
    """
    _show_page_while_unbuilt(ctx, K_INSPECT_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_INSPECT_TARGET, "SushiAI Inspect", list(ctx.args)))


@app.command(
    "audit",
    rich_help_panel=K_MODELS,
    epilog="sa audit train.json",
    context_settings=K_FORWARDING,
)
def audit(ctx: typer.Context) -> None:
    """Check the data a training file names for faults, on the host.

    Usage: sa audit <train.json>. It reads every file and batch of the data and
    validation splits and reports corrupt files, boxes of no size or past their
    image, values that are not finite, class skew, channel statistics and files
    both splits hold. Exit code 2 means it found a fault. Arguments are
    forwarded verbatim to the program, --help included once it is built.
    """
    _show_page_while_unbuilt(ctx, K_AUDIT_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_AUDIT_TARGET, "SushiAI Audit", list(ctx.args)))


@app.command(
    "inference",
    rich_help_panel=K_MODELS,
    epilog="sa inference applications/examples/heavy_mlp/model.json model.sushi "
           "applications/examples/heavy_mlp/eval.json\n"
           "sa inference model.json model.sushi eval.json --profile profile.json\n"
           "sa inference model.json model.sushi held_out.json --calibrate calibrated.sushi",
    context_settings=K_FORWARDING,
)
def inference(ctx: typer.Context) -> None:
    """Evaluate a trained checkpoint over a dataset.

    Usage: sa inference <model.json> <model.sushi> <eval.json> [--profile
    <profile.json>] [--calibrate <out.sushi>]. The data is a positional argument
    because the architecture file carries no data block. --profile records the
    run with SushiProfiler; --calibrate fits a classifier's temperature and
    writes it with the weights. Arguments are forwarded verbatim to the program,
    --help included once it is built.
    """
    _show_page_while_unbuilt(ctx, K_INFERENCE_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_INFERENCE_TARGET, "SushiAI Inference", list(ctx.args)))


@app.command(
    "import",
    rich_help_panel=K_MODELS,
    epilog="sa import darknet yolov7-tiny.cfg yolov7-tiny.weights --output models/yolov7_tiny",
    context_settings=K_FORWARDING,
)
def import_model(ctx: typer.Context) -> None:
    """Write a model of another framework as a model, a weight and a training file.

    Usage: sa import <format> <files...> --output <directory> [--force]. The
    format names an importer; darknet takes a .cfg and optionally a .weights,
    ultralytics takes one .pt, onnx takes one .onnx, caffe takes a .prototxt
    and optionally a .caffemodel.
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_IMPORT_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_IMPORT_TARGET, "SushiAI Import", list(ctx.args)))


@app.command(
    "export",
    rich_help_panel=K_MODELS,
    epilog="sa export onnx models/lenet/model.json models/lenet/weights.sushi --output exported\n"
           "sa export weights torch model.json weights.sushi --output model.pth\n"
           "sa export --merge-adapters model.json run.sushi --training train.json -o merged.sushi",
    context_settings=K_FORWARDING,
)
def export_model(ctx: typer.Context) -> None:
    """Write a model, its weights and its training file as the files of another framework.

    Usage: sa export <format> <model.json> [<weights.sushi>] --output
    <directory> [--training <train.json>] [--name <stem>] [--force], with onnx,
    caffe or darknet as the format; or sa export weights <safetensors|torch>
    <model.json> <weights.sushi> --output <file> [--map <map.json>] [--force];
    or sa export --merge-adapters <model.json> <weights.sushi> --training
    <train.json> --output <merged.sushi> [--adapter <adapter.sushi>] [--force].
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_EXPORT_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_EXPORT_TARGET, "SushiAI Export", list(ctx.args)))


@app.command(
    "prune",
    rich_help_panel=K_MODELS,
    epilog="sa prune model.json run.sushi --sparsity 0.5 --output pruned\n"
           "sa prune model.json run.sushi --sparsity 0.5 --output pruned --training train.json",
    context_settings=K_FORWARDING,
)
def prune(ctx: typer.Context) -> None:
    """Drop the lowest ranked channels of a model and write the smaller one.

    Usage: sa prune <model.json> <weights.sushi> --sparsity <share> --output
    <directory> [--training <train.json>] [--batches <n>] [--stage <k>
    --stages <n>] [--force]. Channels are ranked by the norm of their weight,
    or by |w dL/dw| over the data of the training file. Arguments are
    forwarded verbatim to the program, --help included once it is built.
    """
    _show_page_while_unbuilt(ctx, K_PRUNE_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_PRUNE_TARGET, "SushiAI Prune", list(ctx.args)))


@app.command(
    "quantize",
    rich_help_panel=K_MODELS,
    epilog="sa quantize model.json run.sushi --training train.json --output quantised.sushi",
    context_settings=K_FORWARDING,
)
def quantize(ctx: typer.Context) -> None:
    """Fit the integer grids of float weights from data, without training them.

    Usage: sa quantize <model.json> <weights.sushi> --training <train.json>
    --output <quantised.sushi> [--force]. The training file's "quantization"
    block states the grids and its data calibrates the activation scales.
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_QUANTIZE_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_QUANTIZE_TARGET, "SushiAI Quantize", list(ctx.args)))


@app.command(
    "tokenize",
    rich_help_panel=K_MODELS,
    epilog="sa tokenize train corpus.txt --vocabulary-size 4096 --output vocab.savb\n"
           "sa tokenize encode corpus.txt --vocabulary vocab.savb --output corpus.satk",
    context_settings=K_FORWARDING,
)
def tokenize(ctx: typer.Context) -> None:
    """Learn a byte-pair vocabulary from a corpus, or encode a corpus with one.

    Usage: sa tokenize train <corpus> --vocabulary-size <N> --output <vocab.savb>,
    or sa tokenize encode <corpus> --vocabulary <vocab.savb> --output <corpus.satk>.
    A file that is there already stops the run unless --force is given.
    Arguments are forwarded verbatim to the program, --help included once it
    is built.
    """
    _show_page_while_unbuilt(ctx, K_TOKENIZE_TARGET)
    raise typer.Exit(
        run_svc.run_app(_toolbox(), K_TOKENIZE_TARGET, "SushiAI Tokenize", list(ctx.args)))


@app.command(
    "profile",
    rich_help_panel=K_MODELS,
    epilog="sa profile record show build/profiles/run.sprec.json\n"
           "sa profile record compare before.sprec.json after.sprec.json",
    context_settings=K_FORWARDING,
)
def profile(ctx: typer.Context) -> None:
    """Read a profiling record with SushiProfiler's `sp`.

    Usage: sa profile <args>, which runs `sp <args>` from the project root.
    `sa train --profile` and `sa inference --profile` write the records. When
    `sp` is not on the path the command says where to install it. Arguments
    are forwarded verbatim, --help included.
    """
    if K_HELP_FLAG in ctx.args and not profiler_svc.is_installed():
        typer.echo(ctx.get_help())
    raise typer.Exit(profiler_svc.run_profiler(_toolbox(), list(ctx.args)))


register_diagnostic_commands(app, DIAGNOSTICS, program=PROFILE.program, panel=K_DIAGNOSTICS)

_provision = ModuleProvision(
    profile=PROFILE,
    project_root=find_project_root,
    load_config=load_config,
    console=lambda: _toolbox().console,
    locate=lambda name: load_config().locate_sibling(find_project_root(), name),
    panel=K_DIAGNOSTICS,
    uses_base=True,
    devices_command=f"{PROFILE.program} devices",
    purpose_switch=build_trees.K_PURPOSE_SWITCH,
)
register_provision_commands(app, _provision)
register_package_command(
    app, replace(_provision, panel=K_PROJECT),
    tree_name=lambda cfg: toolchain_base(build_trees.K_DEFAULT_TREE, cfg.toolchain))


def main() -> None:
    """Runs `sa`; a failure the user can act on leaves one line and exit code 1."""
    run_entry(app, _print_error)


if __name__ == "__main__":
    main()
