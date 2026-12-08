# umbrella

## Owns

The single header that includes every public header of the language domain. It does not include
`<SushiAI/SushiAI.hpp>`: a consumer of the language domain includes both umbrellas. The module
declares nothing and has no source of its own.

## Depends on

- `umbrella` of `layers` (`PUBLIC_DEPENDS`), which provides `<SushiAI/SushiAI.hpp>` to a consumer
  that includes it beside this header.
- `language/text`, `language/blocks`, `language/datasets`, `language/training`,
  `language/generation` and `language/registration` (`PUBLIC_DEPENDS`).

## Public entry points

| Header | Declares |
| --- | --- |
| `<SushiAI/language.hpp>` | Nothing; it includes the public language headers and no other umbrella |
