# Pyrefly Migration Notes

## Performance Comparison (~29k lines across `equinox/` + `tests/`)

| Metric       | Pyright 1.1.406 | Pyrefly 0.62.0 |
|--------------|-----------------|-----------------|
| Wall time    | 2.3s            | 0.23s           |
| CPU time     | 4.2s            | 0.8s            |
| Speedup      | 1x              | **~10x**        |

Pyrefly is written in Rust and leverages multi-core parallelism (428% CPU utilization vs 188% for pyright's Node.js), resulting in roughly a 10x wall-clock speedup on this codebase.

## Current State

Both type checkers run on `equinox/` and `tests/`:

| Checker  | Errors | Suppressed | Notes |
|----------|--------|------------|-------|
| Pyrefly  | 0      | 162        | With `bad-override=false`, `missing-attribute=false`, and `permissive-ignores=true` |
| Pyright  | 6      | 199        | All 6 are `reportIncompatibleVariableOverride` (`AbstractVar`/`AbstractClassVar` pattern) |

The 6 remaining pyright errors are the `bad-override` equivalent — instance variables overriding `AbstractVar`/`AbstractClassVar` in `test_abstract.py` and `test_module.py`. Pyrefly has this check globally disabled via `bad-override=false` since equinox's `AbstractVar` pattern triggers it pervasively.

## Configuration

### Pyrefly (`[tool.pyrefly]`)

```toml
[tool.pyrefly]
project-includes = ["equinox", "tests"]
infer-with-first-use = false
permissive-ignores = true

[tool.pyrefly.errors]
missing-attribute = false
bad-override = false
```

- **`permissive-ignores = true`**: Honors `# pyright: ignore`, `# pyre-ignore`, `# type: ignore`, etc. This avoids duplicating suppression comments during migration. In practice only 2 of the 49 `# pyrefly: ignore` comments overlap with an existing `# pyright: ignore` on the same statement (`_config.py:6` and `_ad.py:1143`), so the benefit is modest for this codebase.
- **`missing-attribute = false`**: Globally disables `missing-attribute`. Pyrefly infers `Callable` fields as `FunctionType` and then errors on attribute access (e.g., `mlp.activation.negative_slope`). Also triggered by `filter_jit`/`filter_closure_convert` returning wrapper objects that pyrefly types as `FunctionType`. 9 errors suppressed by this.
- **`bad-override = false`**: Globally disables `bad-override`. Equinox's `AbstractVar`/`AbstractClassVar` is aliased to `ClassVar` at `TYPE_CHECKING` time, so any subclass providing a concrete value triggers a ClassVar-override error. Also triggered by properties overriding `init=False` fields. 7 errors suppressed by this.
- **`infer-with-first-use = false`**: Disables first-use type inference.

### Pyright (`[tool.pyright]`)

```toml
[tool.pyright]
include = ["equinox", "tests"]
reportFunctionMemberAccess = false
reportIncompatibleMethodOverride = true
reportIncompatibleVariableOverride = true
```

- **`reportFunctionMemberAccess = false`**: Disabled because pyright has the same `Callable`→`FunctionType` inference issue as pyrefly's `missing-attribute`. With it enabled, pyright reports 9 additional errors (`.lower`, `.consts`, `.out_struct`, `.negative_slope`) — identical to the set pyrefly suppresses via `missing-attribute=false`.
- **`reportIncompatibleVariableOverride = true`**: Enabled, but produces 5 errors from `AbstractVar` overrides and 1 from a property override — all false positives for equinox's patterns.
- **`reportIncompatibleMethodOverride = true`**: Enabled, produces 0 errors.

## Suppression Comment Inventory

### `# pyrefly: ignore` (49 comments across 10 files)

| Error code | Count | Root cause |
|------------|-------|------------|
| `bad-argument-type` | 36 | Enumeration metaclass (29), wrapped method self-binding (6), `functools.partial` ParamSpec (1) |
| `missing-argument` | 7 | Wrapped method self-binding — `filter_grad`/`filter_vmap` on unbound methods |
| `bad-index` | 3 | Heterogeneous list indexing — can't narrow type by literal index |
| `bad-class-definition` | 2 | `field(static=True)` not understood |
| `redefinition` | 2 | Re-annotation of narrowed variables in `__init__` |
| `bad-return` | 2 | `Self` vs `TypeVar` in `__new__`, enum metaclass return |
| `bad-assignment` | 1 | `os.environ.get()` → `Literal` |
| `unsupported-operation` | 1 | Callable subtyping too strict for dict assignment |

All but 3 are pyrefly bugs. The 3 legitimate errors (suppressed intentionally):
1. `_config.py:6` — `os.environ.get()` returns `str`, not `Literal[...]`
2. `_embedding.py:74` — re-annotation of `num_embeddings` in narrowing branch
3. `_embedding.py:77` — re-annotation of `embedding_size` in narrowing branch

### `# pyright: ignore` (199 comments across 46 files)

Pre-existing from before this migration. Not inventoried in detail here.

## Pyrefly Bug Categories

Of the 100 raw errors pyrefly reports (before suppression), 97 are pyrefly bugs clustering into these root causes:

| Root cause | Errors | Notes |
|-----------|--------|-------|
| Enumeration metaclass not understood | 38 | `x = "foo"` inferred as `str` instead of `EnumerationItem` |
| Heterogeneous list indexing | 17 | Can't narrow by literal index into `list` |
| Wrapped method `self` binding | 16 | `filter_grad`/`filter_vmap` on unbound methods |
| `AbstractVar`/`AbstractClassVar` | 7 | Custom abstract field pattern treated as ClassVar |
| `filter_jit`/`filter_closure_convert` return type | 5 | Wrapper objects typed as `FunctionType` |
| `Callable` narrowed to `FunctionType` | 4 | `Callable` field incorrectly inferred |
| `field(static=True)` not understood | 2 | Equinox-specific field metadata |
| Property overriding `init=False` field | 2 | Valid equinox pattern |
| Other (ParamSpec, callable subtyping, exec, stubs) | 6 | Various one-off inference issues |

See `pyrefly-audit.md` for the full error-by-error analysis with GitHub links.

## Overlap Between Checkers

The 15 errors pyright reports when `reportFunctionMemberAccess` is also enabled are a perfect subset of pyrefly's 100 errors — both checkers fail on the same patterns for the same reasons:

| Shared error pattern | Pyright check | Pyrefly code | Count |
|---------------------|---------------|--------------|-------|
| `AbstractVar`/`AbstractClassVar` override | `reportIncompatibleVariableOverride` | `bad-override` | 6 |
| `Callable` → `FunctionType` attribute access | `reportFunctionMemberAccess` | `missing-attribute` | 9 |

## Recommendation

Pyrefly is a strong candidate for adoption:

1. **10x faster** type checking enables tighter CI feedback loops and better IDE responsiveness
2. **`permissive-ignores`** makes incremental adoption seamless — existing `# pyright: ignore` comments are honored
3. **Active Meta/Instagram development** with rapid iteration

### Current Gaps

- **Enumeration metaclass**: 38 false positives from a single root cause — would be fixed by pyrefly supporting custom metaclasses
- **`AbstractVar` pattern**: Requires globally disabling `bad-override`, which could mask real issues
- **`Callable` typing**: Both pyright and pyrefly infer `Callable` as `FunctionType`, losing attribute access on module instances stored in `Callable`-typed fields

### Migration Path

1. ~~Start with pyrefly in advisory mode (non-blocking CI) alongside pyright~~ Done
2. ~~Add `# pyrefly: ignore` comments for false positives~~ Done (49 comments)
3. ~~Globally disable error codes with high false-positive rates~~ Done (`bad-override`, `missing-attribute`)
4. Current: 0 errors in both source and tests — ready for CI enforcement
5. Switch CI to pyrefly as the primary checker
6. Remove pyright when confident in pyrefly coverage, or keep both since pyrefly is fast enough to not slow CI
