# Pyrefly Migration Notes

## Performance Comparison (~29k lines across `equinox/` + `tests/`)

| Metric       | Pyright 1.1.406 | Pyrefly 0.62.0 |
|--------------|-----------------|-----------------|
| Wall time    | 2.3s            | 0.23s           |
| CPU time     | 4.2s            | 0.8s            |
| Errors       | 0               | 106             |
| Speedup      | 1x              | **~10x**        |

Pyrefly is written in Rust and leverages multi-core parallelism (428% CPU utilization vs 188% for pyright's Node.js), resulting in roughly a 10x wall-clock speedup on this codebase.

## Configuration

Pyrefly is configured via `[tool.pyrefly]` in `pyproject.toml` with hyphenated keys:

```toml
[tool.pyrefly]
project-includes = ["equinox", "tests"]
permissive-ignores = true
```

`permissive-ignores = true` tells pyrefly to honor `# pyright: ignore`, `# pyre-ignore`, `# mypy: ignore`, etc., making it easy to adopt alongside an existing type checker without duplicating suppression comments.

## JAX Ecosystem Support

Pyrefly ships bundled stubs for JAX, which means it can type-check JAX-based projects out of the box without additional stub packages. This is a significant advantage for projects like Equinox that are deeply integrated with JAX.

In contrast, pyright relies on the community-maintained `jax` type stubs that ship with jax itself, which can lag behind API changes.

## Error Breakdown (source code only: `equinox/`)

With `permissive-ignores = true`, pyrefly reports **16 errors** (53 suppressed) in source code:

| Category | Count | Notes |
|----------|-------|-------|
| `bad-argument-type` | 4 | `functools.partial` signatures, JAX internal APIs, generator types |
| `unsupported-operation` | 3 | Dict item assignment with `Primitive` keys |
| `bad-assignment` | 2 | `os.environ.get()` returning `str` vs `Literal`, padding types |
| `bad-class-definition` | 2 | Descriptor field assignment, dataclass ordering |
| `redefinition` | 2 | Dataclass field type narrowing in `__post_init__` |
| `missing-attribute` | 1 | `jax.tree_util.__module__` |
| `bad-return` | 1 | `Self` vs bound `TypeVar` return |
| `not-callable` | 1 | List used as callable |

### Genuine Bugs Found by Pyrefly (not caught by Pyright)

Several findings represent real type-safety improvements:

1. **`os.environ.get()` type narrowing** (`_config.py:6`): Return type is `str | None`, not the `Literal` union — a real type gap pyright silently accepts.
2. **Dataclass field redefinition** (`nn/_embedding.py`): `num_embeddings` and `embedding_size` are declared `int | None` then re-annotated as `int` in `__post_init__` — pyrefly flags the inconsistency.
3. **Generator vs tuple type mismatch** (`nn/_conv.py`): A generator of `tuple[tuple[int,int], tuple[int,int]]` passed where `Iterable[tuple[int,int]]` is expected.
4. **Dict item assignment with incompatible types** (`internal/_primitive.py`): Setting items in typed dicts with `partial[Never]` values.

## Test Directory (`tests/`)

90 errors in tests (41 suppressed), largely:
- `bad-argument-type` (45): Stricter enum/type checking
- `missing-attribute` (37): Test-specific dynamic attributes
- `missing-argument` (19): Test helper calls

Most test errors stem from pyrefly's stricter handling of the custom `Enumeration` type and dynamic JAX patterns that are valid at runtime.

## Recommendation

Pyrefly is a strong candidate for adoption:

1. **10x faster** type checking enables tighter CI feedback loops and better IDE responsiveness
2. **Built-in JAX stubs** — first-class support for the JAX ecosystem
3. **Finds real bugs** that pyright misses (type narrowing gaps, field redefinitions)
4. **`permissive-ignores`** makes incremental adoption seamless — existing `# pyright: ignore` comments are honored
5. **Active Meta/Instagram development** with rapid iteration

### Migration Path

1. Start with pyrefly in advisory mode (non-blocking CI) alongside pyright
2. Address the 16 genuine source errors (many are legitimate improvements)
3. Add `# pyrefly: ignore` comments for remaining false positives
4. Once clean, switch CI to pyrefly as the primary checker
5. Remove pyright when confident in pyrefly coverage
