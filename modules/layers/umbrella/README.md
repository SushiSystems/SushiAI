# umbrella

## Owns

The umbrella module holds one header, `SushiAI.hpp`, which includes every installed public header of
the `log`, `failure`, `dtype`, `hash`, `shape`, `ops`, `seam`, `allocation` and `layers` tiers and
declares nothing itself. `modules/CMakeLists.txt` names this header as the umbrella of the top-level
`sushiai` library. The `vision` and `language` tiers have their own umbrellas and are not included here.

The umbrella rule has four points, enforced by `check_umbrella` (`tools/settings.py` lists its paths)
and, for a missing header, by `sushiai_check_umbrella` at configure time:

1. No module header, module source or test includes an umbrella, SushiAI's or a lower library's. Only
   the applications, the package consumer test and each umbrella's own compile test do.
2. An umbrella declares and nothing more. A header that launches a device kernel stays out of it.
   No SushiAI header does today.
3. An umbrella includes no other umbrella. A consumer of vision or language includes
   `<SushiAI/SushiAI.hpp>` as well as `<SushiAI/vision.hpp>` or `<SushiAI/language.hpp>`.
4. Every installed public header is in an umbrella. The headers of the `INTERNAL` modules and of
   `profile` are not installed and belong to none.

## Depends on

From `CMakeLists.txt`: `PUBLIC_DEPENDS autograd config core data eager graph io nn optim train
version`. The header includes a header of each of these modules.

## Public entry points

| Header | Declares |
| --- | --- |
| `SushiAI.hpp` | Nothing; includes every public header of `log`, `failure`, `dtype`, `hash`, `shape`, `ops`, `seam`, `allocation` and `layers` |
