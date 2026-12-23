# Optimizers and learning-rate schedules

Detail page for [TRAINING_ENGINE](README.md) phases 2, 3, 5 and 7 to 12. Covers the open `RateSchedule` interface, parameter groups, `CompositeOptimizer`, fused replay-invariant optimizers, cautious update masking, and Adaptive Gradient Clipping.

## 1. Open `RateSchedule` interface and registry

`modules/core/optim/include/SushiAI/optim/rate_schedule.hpp` declares `Optim::RateSchedule`, an abstract class with five functions, all `noexcept`: `rate_at(iteration)`, `base_rate()`, `type_name()`, `describe()` and `to_config()`. It replaces `std::variant<StepSchedule, CosineSchedule>`, so a new schedule needs no edit to `applications/programs/source/training_program.cpp` or to an existing schedule.

`rate_schedule_registry.hpp` exposes a `constexpr` array `K_SCHEDULE_REGISTRY` of `{type, make}` rows (no static initializers, matching `K_OPTIMIZER_REGISTRY`). `read_rate_schedule_section()` looks up `"type"` (`K_DEFAULT_SCHEDULE_TYPE`, `"step"`, when omitted, preserving compatibility with older Darknet training files) and returns `Result<std::unique_ptr<RateSchedule>>`.

Decisions made while building phase 2:

| Subject | Decision | Reason |
| --- | --- | --- |
| Shape of a curve | Each curve stays a value struct (`StepSchedule`, `WSDSchedule` and the others) with `rate_at` and `describe`. The private template `Detail::HeldSchedule<Curve>` in `source/held_schedule.hpp` holds one behind `RateSchedule` | The Darknet importer and exporter and the section tables read and write a curve field by field, and `apply_step_schedule` stays a template over any type with `rate_at` |
| Validation | `make_rate_schedule(curve)` and `make_<type>_schedule(section)` run the checks of the type before they hold the curve. The interface has no free `validate_rate_schedule`, `rate_at` or `base_rate_of` beside it, and `Vision::Training::check_detection_run` does not check the schedule | No `RateSchedule` exists that failed its validation, so a loop has nothing to check again |
| `describe()` | `noexcept`, like every other public function of `core` and `layers` | `tests/layers/umbrella/test_SushiAI/compile_noexcept_surface.cpp` asserts that surface |
| OneCycle | The peak is at `pct_start * total_iterations`, read as a real number, and the cycle ends at `base_rate / final_div_factor` | The table below states the end rate from `base_rate`; PyTorch's `OneCycleLR` divides the start rate by `final_div_factor` instead |
| Refusal text | A section of another type is refused with "the `<type>` schedule states '`<type>`'" | The article "a" is wrong before `inverse_sqrt` |

The keys of each section are the names of the fields of its struct; `modules/core/optim/README.md` lists them.

### Schedules

Each schedule lives in its own header and `.cpp` under `modules/core/optim/`:

| Type key | Class | Curve | Validation bounds |
| --- | --- | --- | --- |
| `"step"` | `StepSchedule` | Polynomial warmup then discrete step multipliers | Existing `validate_step_schedule` |
| `"cosine"` | `CosineSchedule` | Linear warmup then half-cosine to `final_rate` | Existing `validate_cosine_schedule` |
| `"wsd"` | `WSDSchedule` | Linear warmup `[0, W)`, flat plateau `[W, W + S)` at `base_rate`, cooldown `[W + S, W + S + D)` via `linear`, `cosine`, or `sqrt` (`1 - sqrt(progress)`) to `final_rate` | `W >= 0`, `S >= 0`, `D > 0`, `0 <= final_rate <= base_rate` |
| `"one_cycle"` | `OneCycleSchedule` | Cosine ramp from `base_rate / div_factor` to `base_rate` over `pct_start * total`, then cosine decay to `base_rate / final_div_factor` | `0 < pct_start < 1`, `div_factor >= 1`, `final_div_factor >= 1`, `total > 0` |
| `"cosine_restarts"` | `CosineRestartsSchedule` | Linear warmup then cosine cycles of length $T_0 \cdot T_{\text{mult}}^k$ to `final_rate` | `T_0 > 0`, `T_mult >= 1` |
| `"linear"` | `LinearSchedule` | Linear warmup `[0, W)` then linear decay `[W, total)` to `final_rate` | `0 <= W <= total`, `0 <= final_rate <= base_rate` |
| `"inverse_sqrt"` | `InverseSqrtSchedule` | Linear warmup `[0, W)` then `base_rate * sqrt(W / iteration)` floored at `final_rate` | `W > 0`, `0 <= final_rate <= base_rate` |

## 2. Parameter groups and assignment

`core/optim` owns the value types; `layers/train` owns the assignment logic because role and layer-depth inspection depend on `layers/nn` (`NN::ParameterRole`, `NN::ModelGraph`). Neither layer includes upward.

### `core/optim` types

```cpp
struct ParameterGroup
{
    double lr_scale = 1.0;        // Multiplies the optimizer's learning_rate() for the slots of the group.
    double weight_decay = 0.0;    // Replaces the optimizer's weight decay while override_decay is set.
    bool override_decay = false;  // False keeps the optimizer's weight decay.
    bool decays = true;           // False decays no slot of the group.
};
```
Source: `modules/core/optim/include/SushiAI/optim/parameter_group.hpp`

`Optim::ParameterSlot` adds `std::uint32_t group_id = 0` and `Shape original_shape{}`, the shape a parameter has in its layer, which Muon and Gradient Centralization need; `Train::bind_parameters` fills it. `shape` is a public dependency of `core/optim` for that member. `Optimizer` stores `std::vector<ParameterGroup> groups_`, one group that changes nothing when none are supplied. The `StepScalars` buffer of an optimizer holds one tuple of its scalars per group, rewritten before every replay, and the update of a slot is recorded with the address of its group's tuple, so a group costs no kernel and no recompilation.

Decisions made while building phase 3:

| Subject | Decision | Reason |
| --- | --- | --- |
| Per-group scalars | The buffer holds a whole tuple per group (`K_SCALAR_COUNT * groups`), and a kernel is given `scalars + group_id * K_SCALAR_COUNT` | The fused kernels of `core/device_kernels` read a tuple through one pointer. Separate `group_lr[g]` arrays would add an operand to every kernel |
| Where groups enter | `AdamW::make`, `SGD::make`, `OptimizerFactory` and `make_optimizer` take the groups as a last argument that defaults to none | A group count fixes the size of the scalar buffer, which is allocated in `make`; about 160 call sites keep compiling |
| Which slots decay | A slot decays when the optimizer's `decay_all` is set, or when both `ParameterSlot::decays` and its group's `decays` are | The role of a parameter keeps deciding, so a bias in a decaying group still takes no decay, under every assigner |
| Warmup and batch scaling (phase 18) | `ParameterGroup` carries `warmup_initial_lr`, `warmup_momentum` and `decay_scale`; `Train::apply_warmup` writes the first two from the `warmup` section and `nominal_batch_size` sets the third. Weight-decay schedules are not built (B-225) | Each optimizer reads all three from the groups it already holds, inside `write_step_scalars`, so the step stays compiled once and no schedule reaches an optimizer. A warmup start is absolute, so a bias group can warm down to the scheduled rate |
| One assigner per file | A training file states one rule: role, patterns, `llrd` or `mup` | Composing two rules needs an order between their groups that no file states yet |

The warmup and scaling rules:

- **Momentum warmup:** a linear ramp from `warmup.momentum` (e.g. `0.8` to `0.937`) over the warmup updates. An optimizer that holds no momentum refuses it.
- **Per-group warmup start:** a pattern rule's `warmup_initial_lr` lets the bias group warm *downward* from `0.1` while the weight groups climb from `0.0`.
- **Nominal batch size:** `nominal_batch_size` (e.g. `64`) scales each group's weight decay by `(batch_size * grad_accum_steps) / nominal_batch_size`. No rule scales the learning rate, which the training file states.
- **Weight-decay schedules** (`constant`, `cosine`, `linear`): not built; backlog B-225.

### `layers/train` group assignment (`parameter_group_assigner.hpp`)

```cpp
class ParameterGroupAssigner
{
    public:
        virtual ~ParameterGroupAssigner() = default;
        [[nodiscard]] virtual Result<GroupAssignment> assign(
            SushiRuntime::span<const ParameterBinding> bindings) const noexcept = 0;
};
```
Source: `modules/layers/train/include/SushiAI/train/parameter_group_assigner.hpp`

A `GroupAssignment` holds the groups and, per binding, the index of its group. `assign_slot_groups` checks one and writes each index into the `group_id` of the slot bound from that binding. Four assigners implement the interface, one header each:

1. **`RoleGroupAssigner` (default):** Splits `NN::ParameterRole::Weight` (`decays = true`) from `Bias`, `Scale`, and `Embedding` (`decays = false`), matching the behaviour of a run without groups.
2. **`PatternGroupAssigner`:** Evaluates ordered rules from `train.json` (`"parameter_groups": [{"match": "backbone.*", "lr_scale": 0.1}, ...]`); first match wins, and a parameter no rule takes is in group 0, which changes nothing. A `*` stands for any run of characters and a pattern matches a whole name.
3. **`LayerDecayAssigner` (LLRD, `"type": "llrd"`):** Reads the block index $l \in [0, L)$ a parameter name states after a prefix (`layers.<l>.*` by default) and assigns `lr_scale = std::pow(decay, L - l)`. Parameters a `stem` pattern matches take `decay^(L + 1)`, as the embeddings do in BEiT and timm; every other parameter, the head among them, takes 1.
4. **`MuPAssigner` (Yang et al., 2022, `"type": "mup"`):** Scales the learning rate by $1 / \text{width\_mult}$ for hidden matrix weights while keeping embedding and read-in weights at base scale, enabling hyperparameter transfer from a small proxy width to full width. A hidden weight has the role `Weight` and a name no `read_in` pattern matches.

`K_GROUP_ASSIGNER_REGISTRY` in `parameter_group_registry.hpp` holds the object types as `{type, make}` rows, and `read_parameter_groups` reads the value of a training file: absent gives the role assigner, an array the pattern assigner, an object the row its `type` names. A rule, a stem pattern or a `read_in` pattern that takes no parameter of the model is refused, so a misspelt name stops the run. `prepare_run` in `applications/programs` calls both before it builds the optimizer.

## 3. `CompositeOptimizer` and slot routing

Modern training recipes rarely apply one rule to every tensor: Muon requires 2D hidden matrices while embeddings, normalization scales, biases, and final classification/LM heads need AdamW or SGD. Placing `if (rank >= 2)` branches inside Muon violates Single Responsibility and couples two unrelated state layouts.

`Optim::CompositeOptimizer final : public Optimizer` holds the slots of the model and $K$ parts, each a `std::unique_ptr<Optimizer>` over the slots `Optim::route_slots` gave it:

- `record_update()` records every part in part order, after the overflow screens and the gradient transforms of the composite, so the parts are one recording and one compiled step.
- A part reads `step_count()`, `inverse_loss_scale()`, the overflow flag and `clip_scale()` from the composite once `Optimizer::attach_part` has bound it, so one `GradientClip` and one `LossScaler` govern every parameter.
- `run_state()` lists each part's tensors under the part's own names, the keys of a standalone run, and `type_name()` carries the part types, their slot counts and a digest of the routing, which `check_state_owner()` compares on resume.
- `train.json` spells a composite optimizer directly:

```json
"optimizer": {
  "type": "composite",
  "parts": [
    { "min_rank": 2, "exclude": ["*.embed*", "*head*"],
      "optimizer": { "type": "muon", "learning_rate": 0.02, "momentum": 0.95, "ns_steps": 5 } },
    { "optimizer": { "type": "adamw", "learning_rate": 3e-4, "weight_decay": 0.01 } }
  ]
}
```
Source: not compiled

Decisions of phase 8 on the composite:

| Subject | Decision | Reason |
| --- | --- | --- |
| The list key | `parts` | `parameter_groups` already names the groups of section 2, and a part takes those groups as any optimizer does |
| The rule of a part | `match`, one pattern and `*` when absent; `exclude`, a list of patterns; `min_rank`, an integer | A comparison written inside a string (`">=2"`) needs a parser; an integer does not. The patterns are those of the group rules |
| The slots left over | A part with no condition takes them, and the first part that takes a slot wins | A last part without a rule is the default, so a `"default": true` key would say it twice |
| A slot no part takes, a part that takes none | Refused, by name | A misspelt pattern would leave a weight untrained without a word |
| The learning rate | `learning_rate()` of a composite is a factor on the rate each part was made with, 1 until set | The parts of one recipe run at different rates (0.02 beside 3e-4); a schedule states `base_rate` 1 and scales both |
| Clip, transforms, loss scaler | Stated on the composite; a part that has one is refused | The global norm and the overflow flag are taken over every slot, and only the composite holds them all |
| How a part is driven | `Optimizer::attach_part` gives a part a pointer to the whole, from which it reads the step count, the loss scale, the overflow flag and the clip factor | The kernels read these at replay; a copy pushed before each replay would be a second owner of state the whole has |
| The owner of run state | `composite(<type>:<slots>,...)@<digest>`, sixteen hexadecimal digits of FNV-1a over the type, slot count and slot names of each part in order | Two routings with the same counts would restore one part's moments into another part's slot of the same name and shape |
| The length of that name | At most 96 characters of parts are spelled and the rest counted as `+N`; a nested composite is spelled `composite:<slots>`; `K_COMPOSITE_NAME_LIMIT` is 160 | A run checkpoint stores an owner in at most 256 bytes, and a name that grew with the parts would fail at the first save of a long recipe |
| Where the parts come from | `make_composite` takes a `PartFactory`; `make_composite_of_rows` passes `make_optimizer` | `composite_optimizer.cpp` builds rows of a registry it is itself a row of, and does not include it |
| Name patterns | `name_pattern.hpp` is in `core/optim`, namespace `Optim` | The router is in `core`, which does not depend on `layers`; the assigners of section 2 include it from there |

## 4. Fused replay-invariant optimizers

Every optimizer below implements `Optimizer`, exports its fused device launcher from `modules/core/device_kernels`, is compared in its test with a double-precision host reference written apart from it, honors `global_overflow` gating and `clip_scale()`, and exposes all persistent buffers through `append_state_tensors()`.

### 4.1 Muon (`"muon"` with Polar Express, phase 8) and MuSGD (`"musgd"`, phase 5, closes B-39)

- **Muon (`"muon"`), as written in phase 8:** `Optim::Muon` holds one `MuonDirection` and one momentum `<parameter>.momentum` per slot. Every slot is a matrix as `muon_matrix_extents` reads one: `[rows, ...]` is orthogonalised as `rows` by the product of the other extents. `Muon::make()` refuses any other slot with `InvalidDescription` and names the composite. One step:
  1. $m \leftarrow \mu m + (1 - \mu) g$, and $u = \mu m + (1 - \mu) g$ under Nesterov, else $u = m$, the task MuSGD records.
  2. $X_0 = u / (\|u\|_F + 10^{-7})$.
  3. `ns_steps` rounds (default 5) of $X \leftarrow a_k X + (b_k A + c_k A^2) X$ with $A = X X^\top$ over the shorter side, on the scratch of `Optim::NewtonSchulz`. `"orthogonalizer"` names the triples: `polar_express` (default; Amsel et al., 2025) or `newton_schulz`, the static $(3.4445, -4.7750, 2.0315)$.
  4. $\theta \leftarrow \theta (1 - \eta \lambda) - \eta \, s \, X$ in `record_muon_apply`, with `"scale"` `aspect`, $s = \sqrt{\max(1, \text{rows} / \text{columns})}$ (default), or `rms`, $s = 0.2 \sqrt{\max(\text{rows}, \text{columns})}$ (Liu et al., 2025).

| Subject | Decision | Reason |
| --- | --- | --- |
| The triples of Polar Express | The eight the reference implementation lists for $\ell = 10^{-3}$, kept without the safety factor in `orthogonalizer.cpp` | Running the reference's procedure again (`optimal_composition`, cushion 0.02407327424182761) gave the same eight within 3.9e-9 |
| The safety factor 1.01 | Rounds 1 to 6 divide $(a, b, c)$ by $s, s^3, s^5$ with $s = 1.01$; round 0 with $s = 1.01^2$; from the eighth round on the last triple repeats unchanged | Round 0 carries the reference's division of the start by $1.01 \|u\|_F$, so the normalising task is the one MuSGD records. The epsilon then stands inside the factor: $u / (\|u\|_F + 10^{-7}) / 1.01$ |
| Convergence, checked in double | Eight rounds bring 0.001, 0.01, 0.1, 0.5 and 1 within 3.4e-15 of 1; five rounds leave [0.84, 1.105] | The default of five follows the reference recipes; `ns_steps` 8 converges fully |
| The rounds as data | `NewtonSchulz::make` takes a list of `IterationCoefficients`; `K_ORTHOGONALIZER_REGISTRY` maps a name to the function that gives round $k$ | A third set of triples is a row, with no branch in the iteration |
| Weight decay | Decoupled, through `MuonScalar::K_DECAY_FACTOR` of the applying kernel, default 0; MuSGD writes 1 | One kernel for both optimizers. MuSGD's decay stays in its SGD half |
| Cautious weight decay on Muon | Not built | The mask of phase 7 belongs to the AdamW kernel; the reference Muon recipes run without decay |
| The scale | A name of `K_MUON_SCALE_REGISTRY`; `aspect` reads the matrix the slot is orthogonalised as | MuSGD's convolution scale (B-237) is that optimizer's; Muon applies the published rule to the reshaped matrix |
| Half precision | A float16 or bfloat16 slot is refused | `NewtonSchulz` takes float32 and float64 |

- **MuSGD (`"musgd"`), as built:** `Optim::MuSGD` is one optimizer. A slot of rank 2 or more with at least two rows and two columns is a matrix slot and keeps two buffers, a Muon momentum $m$ and an SGD buffer $b$; any other slot keeps $b$ alone and takes plain SGD at the group's rate. One step of a matrix slot:
  1. $m \leftarrow \mu m + (1 - \mu) g$, and $u = \mu m + (1 - \mu) g$ under Nesterov, else $u = m$ (`record_muon_momentum`, gated by the overflow flag and scaled by the clip factor).
  2. $X = u / (\|u\|_F + 10^{-7})$ (`record_muon_normalise`), then five Newton-Schulz rounds with the static coefficients on scratch `Optim::NewtonSchulz` owns, over the Gram matrix of the shorter side.
  3. $\theta \leftarrow \theta - \eta \, w_{\text{muon}} \, s \, X$ with $s = \sqrt{\max(1, \text{rows} / \text{columns})}$ (`record_muon_apply`).
  4. SGD at $\eta \, w_{\text{sgd}}$ on the moved parameter through the fused SGD kernel: $g' = g + \lambda \theta$, $b \leftarrow \mu b + g'$, and the step is $g' + \mu b$ under Nesterov, else $b$.
  Keys: `learning_rate`, `momentum`, `weight_decay`, `nesterov`, `muon` (default 0.5), `sgd` (default 0.5), `decay_all`, `clip_norm`. State names are `<parameter>.momentum` and `<parameter>.muon_momentum`. `Optim::MuonDirection` owns steps 1 to 3 and its scalar tuple, and `Optim::Muon` of phase 8 reuses it without a device-kernel header. A half-precision matrix slot is refused: `NewtonSchulz` takes float32 and float64.

### 4.2 ADOPT (`"adopt"`; Taniguchi et al., NeurIPS 2024)

- **Motivation:** Standard Adam/AdamW lacks guaranteed convergence across arbitrary $\beta_2$ choices because $g_t^2$ enters the denominator that normalizes $g_t$ on the same step.
- **State:** Same two tensors $(m, v)$ as AdamW (zero extra memory).
- **Fused kernel:** On step $t = 1$, initializes $v_1 = g_1^2$ with zero parameter change; on steps $t \ge 2$, normalizes the current gradient using *prior* second moment $v_{t-1}$ first, updates momentum, applies decoupled (or cautious) weight decay and step, and then updates $v_t$:
  - $\tilde{g}_t = \mathrm{clip}(g_t / \max(\sqrt{v_{t-1}}, \epsilon), -c_t, c_t)$
  - $m_t = \beta_1 m_{t-1} + (1 - \beta_1) \tilde{g}_t$
  - $\theta_t \leftarrow \theta_{t-1}(1 - \eta \lambda) - \eta m_t$
  - $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$

Decisions of phase 9, in `modules/core/optim/include/SushiAI/optim/adopt.hpp`:

| Subject | Decision | Reason |
| --- | --- | --- |
| Shape | `Optim::Adopt`, one class and one fused kernel (`record_adopt_fused_slot`), a row of `K_OPTIMIZER_REGISTRY` | The shape of `Lion`; the update shares no line with AdamW's but its two state names |
| The bound $c$ | $n^{0.25}$ with $n$ the steps already applied, from `adopt_clip_bound`; no key | The schedule of the reference implementation and of Optax; the second step is held to 1 |
| The first step | Writes $v = g^2$ and neither steps nor decays; a scalar of the tuple marks it | The algorithm of the paper; a kernel that branched on a host value would not replay |
| A skipped step | Does not count, so the first applied step measures | `Optimizer::step_count` stands still on a step the loss scaler skips |
| Defaults | Rate 1e-3, `beta1` 0.9, `beta2` 0.9999, `eps` 1e-6 | The reference implementation's; `eps` is a floor of $\sqrt{v}$, not a term added to it |
| Cautious options on ADOPT | Not built | The phase names them for the AdamW kernel |

The defaults and the bound were read from the PyTorch port and from Optax in December 2026; the branch of the first step is the paper's Algorithm 2 and was not read from the reference source.



### 4.3 Lion (`"lion"`)

- **State:** One momentum tensor $m$ per slot (50% of AdamW state bytes).
- **Fused kernel:** In one `SushiBLAS::Dispatch::execute_zip_inplace` pass reading `StepScalars`:
  - $u = \mathrm{sign}(\beta_1 m + (1 - \beta_1) g)$
  - $\theta \leftarrow \theta (1 - \eta \lambda) - \eta u$
  - $m \leftarrow \beta_2 m + (1 - \beta_2) g$



### 4.4 Schedule-Free AdamW and SGD (`"schedule_free_adamw"`, `"schedule_free_sgd"`)

- **State:** the parameters hold the iterate $y$ and each slot keeps $d = z - y$, which starts at zeros: weights loaded after the optimizer was made, and slots a thaw adds, need no first-step rule. AdamW also keeps $v$.
- **Weight:** $c_t = \hat\eta_t^2 / \sum_{k \le t} \hat\eta_k^2$ with $\hat\eta_t$ the largest rate so far, as the reference implementation computes it (`weight_lr_power` 2, $r = 0$), from the optimizer's rate rather than a group's. The sum and $\hat\eta$ are host scalars of the run state, committed only for a step that applied.
- **Evaluation:** the optimizer implements `Optim::EvaluationWeights`, so validation and `averaged_weights` take $x = y - d(1-\beta)/\beta$ and leaving puts $y$ back bit for bit. A composite joins its parts' evaluation weights and prefixes their scalars with `part<i>.`.
- **Limit:** batch-normalisation statistics stay those of $y$. The reference implementation recomputes them under $x$; SushiAI has no such pass yet.

### 4.5 LAMB (`"lamb"`; You et al., 2020)

- **Update:** the AdamW direction $u$ of each slot, weight decay included, is scaled by the trust ratio $\phi(\|\theta\|_2) / \|u\|_2$, with $\phi$ the identity clamped to a stated range, and a slot whose role takes no decay keeps a ratio of 1.
- **Task chain:** the norms are reductions, so a slot with a ratio records the direction, the two norms, the ratio and the step as five tasks, and a slot without one records two. The direction task keeps the moments under an overflow flag and the step task keeps the parameter. The norms are SushiBLAS `nrm2` reductions, as the global clip takes them.
- **Keys:** `weight_norm_floor` (0) and `weight_norm_ceiling` (none) state the range of $\phi$. A norm of 0 on either side gives a ratio of 1.



### 4.6 Sharpness-Aware Minimization (`SAM` and `ASAM`)

`Train::SamStep` (`layers/train/sam_step.hpp`) composes two `TrainingStep`s over one pool and any replay-invariant `Optim::Optimizer`; `make_batch_step` builds it when `BatchStepOptions::sharpness` states one, so the trainer and both detection steps take it. `Optim::SharpnessPerturbation` records the weight changes (the `"sam"` key, read by `Optim::read_sharpness_section`):

1. First pass, `Deferred`: forward and backward at $\theta$, the buffer updates of the batch normalisations, then behind the backward pass the ascent. It folds per-weight `nrm2` norms into one scale $\rho / (\|g\|_2 + \epsilon)$, copies $\theta$ into a backup and adds $\epsilon_i = \rho g_i / (\|g\|_2 + \epsilon)$; with `"adaptive": true` (Kwon et al., 2021) $\epsilon_i = \rho \theta_i^2 g_i / (\||\theta| g\|_2 + \epsilon)$. A non-finite norm, an fp16 overflow, moves nothing.
2. Second pass, `InPlan`: forward and backward at $\theta + \epsilon$, the copy of the backup into $\theta$, then the optimizer's update and `after_update`. The restore is a copy, not a subtraction, so it is exact, as the reference implementation's `old_p` is.

Both plans compile once. The reported loss and outputs are the second pass's. The step takes the gradient of one batch, so it refuses several batches per update and a shared update plan; under `multi_scale` each size compiles its own `SamStep` with its own update. A cluster run refuses the key, since its gradient exchange records into one pass.

## 5. Composable `GradientTransformChain` (Optax pattern) and fused update modifiers

Clipping, hygiene and centralization are not flags of every optimizer's option struct, which each new one would have to edit. `core/optim` models each as a `GradientTransform`, and an `Optimizer` records an ordered `GradientTransformChain` between its overflow screens and its update, as `optax.chain` orders its stages.

```cpp
namespace SushiAI::Optim
{
    /** @brief Rewrites the gradients of the slots it was made over, before the update. */
    class GradientTransform
    {
        public:
            virtual ~GradientTransform() = default;
            [[nodiscard]] virtual std::string_view type_name() const noexcept = 0;
            [[nodiscard]] virtual Result<std::size_t> record(
                SushiBLAS::TaskRecorder& recorder) noexcept = 0;
            virtual void before_replay(float inverse_loss_scale) noexcept = 0;
            [[nodiscard]] virtual const SushiBLAS::Tensor* update_scale() const noexcept = 0;
    };
}
```
Source: `modules/core/optim/include/SushiAI/optim/gradient_transform.hpp`

The transforms of a training file's `"gradient_transforms"`, one type and one header each:

| `type` | Class | Effect | Use case |
| --- | --- | --- | --- |
| `zero_nans` | `ZeroNonFinite` | Replaces each non-finite element with 0. | Fault-tolerant runs when loss scaling is off. |
| `clip_by_value` | `ClipByValue` | Elementwise clamp to `[-limit, +limit]`. | Outlier coordinates in RNN and attention projections. |
| `clip_by_block_rms` | `ClipByBlockRMS` | Scales each tensor whose $\mathrm{RMS}(g) > d$ down to $d$ (Optax `clip_by_block_rms`). | Layers of different sizes under one threshold. |
| `adaptive_grad_clip` | `AdaptiveGradientClip` (AGC; Brock et al., 2021) | Per-unit clip $\|g_i\|_2 \le \lambda \max(\|w_i\|_2, \epsilon)$. | BatchNorm-free ConvNets, high-rate ViTs. |
| `centralize` | `GradientCentralization` (Yong et al., 2020) | Subtracts the mean of each unit of a slot whose layer shape has two or more axes. | Conv2d and Linear weights on vision tasks. |
| `clip_by_global_norm` | `ClipByGlobalNorm` | The global L2 norm clip that `clip_norm` already spelled. | The LLM and vision baseline. |

Decisions of phase 7:

| Subject | Decision | Reason |
| --- | --- | --- |
| What a transform is bound to | Its slots, at construction; `record` takes the recorder alone | A transform allocates scratch per slot, so the list is known before the first recording, and the chain needs no slot argument |
| The global-norm clip | The last transform; `update_scale()` hands its factor to the fused update kernel, and a transform added behind one that states a factor is refused | The kernel multiplies by the factor in the pass it already makes, so a clipped run costs no extra pass; a transform behind it would read an unclipped gradient |
| `clip_norm` | `enable_gradient_clip` appends a `ClipByGlobalNorm`; the key and a listed `clip_by_global_norm` cannot both be given, and a second enable is refused | One transform, two spellings; `set_clip_norm` changes the norm of a running step |
| Bounds under loss scaling | Stated for the unscaled gradient; a transform receives `1 / loss scale` in `before_replay` | One training file runs with and without loss scaling |
| Order against the screens | Overflow screens, then the chain, then the update | A loss scaler still sees the NaN that `zero_nans` removes |
| Units | A slice along `ParameterSlot::unit_axis` of the layer shape: axis 0, and the last axis for a depthwise kernel `[kh, kw, C]`. The trainer sets it from `NN::StateLayout` | The kernels of this build are `[out, ...]` except the depthwise one, whose channels are its last axis |
| AGC on a vector | One unit over the whole tensor | The reference implementation's `unitwise_norm` does the same for a bias |
| AGC's divisor guard | Left out; the reference clamps the gradient norm at 1e-6 before dividing | The division runs only for a norm above a positive bound |
| Centralization | Skips a slot of one axis and a unit of one element | A single element is its own mean, so centring it would zero the gradient of a `[C, 1]` weight |
| Scratch | One arena per transform, carved into a norm or a mean per unit | One allocation per transform, sized before the step compiles |
| Checkpoints | A transform keeps no state | Each recomputes from the gradient of the step |
| LAMB's trust ratio | Not a gradient transform; phase 11 builds LAMB as a registry row | The trust ratio divides by the norm of the update, which a fused kernel computes and applies in one pass, so it belongs to an optimizer kind |
| Where each optimizer's reader lives | `make_adamw`, `make_adopt`, `make_lion`, `make_musgd` and `make_sgd` moved to their kinds' own files; `optimizer_registry` keeps the table | The registry source changed whenever any kind gained a key |

Two elementwise update modifiers stay directly inside the fused optimizer kernels (zero extra passes):

- **Cautious Weight Decay (`"cautious_weight_decay": true`; arXiv:2510.12402, 2025):** Applies decoupled weight decay only to coordinates whose sign agrees with the update direction: $\theta_{t+1} \leftarrow \theta_t - \eta_t (u_t + \lambda \cdot \mathbb{I}(u_t \odot \theta_t \ge 0) \odot \theta_t)$. Pure elementwise inside the existing fused update kernel (zero reductions, zero extra launches).
- **Cautious update masking (`"cautious": true`; Liang et al., 2024):** Computes mask $M_j = \mathbb{I}(u_j \cdot g_j > 0)$ where $u_j$ is the pre-LR update direction and $g_j$ is the unscaled gradient, scaling the masked update by $1 / \max(\mathrm{mean}(M), \epsilon_{\text{min}})$.

Decisions of phase 9 for the two modifiers, both on AdamW:

| Subject | Decision | Reason |
| --- | --- | --- |
| The mean of the mask | Three tasks before the update of a slot: the mask, `ReductionOps::mean`, the division. `Optim::AgreementMask` owns one scratch tensor and one mean per slot | The mean is a reduction over the slot, so the masked update cannot be one elementwise pass; the scratch costs one more tensor per parameter, only with `cautious` |
| The mask | `(beta1 m + (1 - beta1) g) g > 0`, the new first moment against the gradient | The direction of AdamW has the sign of its first moment, so this is $u \cdot g > 0$ computed before the update writes $m$ |
| The floor | `K_AGREEMENT_FLOOR`, 1e-3 | The floor of timm's cautious AdamW; the paper adds an epsilon instead |
| Cautious decay | Tested on the masked direction: an element the mask zeroes decays | The formula's $u_t \odot \theta_t \ge 0$ holds for a direction of 0 |
| The kernel | `record_adamw_cautious_slot`, beside the plain `record_adamw_fused_slot`, which is unchanged | A run without the options replays the kernel it replayed before |
| The separate kernel | Refuses both options | It is the reference spelling of the plain update; the tests carry the reference of the cautious ones in double precision |

## 6. Set aside

| Feature | Why it is not planned |
| --- | --- |
| SOAP | Keeps Kronecker preconditioners and refreshes their eigenbases, a second-order subsystem whose gain is unmeasured at this scale |
| Adafactor | Cuts optimizer memory for language-model weights; Lion already halves it |
| Prodigy | Removes a learning-rate sweep that `sushiai lr-find` covers |
| LARS | A large-batch self-supervised method; LAMB covers the large-batch case here |
