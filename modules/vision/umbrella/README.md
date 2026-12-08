# umbrella

## Owns

The single header that includes every public header of the vision domain. It does not include
`<SushiAI/SushiAI.hpp>`: a consumer of the vision domain includes both umbrellas. The module
declares nothing and has no source of its own.

## Depends on

- `umbrella` of `layers` (`PUBLIC_DEPENDS`), which provides `<SushiAI/SushiAI.hpp>` to a consumer
  that includes it beside this header.
- `vision/imaging`, `vision/codecs`, `vision/detect`, `vision/segment`, `vision/blocks`,
  `vision/datasets`, `vision/importers`, `vision/training` and `vision/registration`
  (`PUBLIC_DEPENDS`).

## Public entry points

| Header | Declares |
| --- | --- |
| `<SushiAI/vision.hpp>` | Nothing; it includes the public vision headers and no other umbrella |
