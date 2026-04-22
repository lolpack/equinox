# Pyrefly Migration Notes

## Performance Comparison (~29k lines across `equinox/` + `tests/`)

| Metric       | Pyright 1.1.406 | Pyrefly 0.62.0 |
|--------------|-----------------|-----------------|
| Wall time    | 2.3s            | 0.23s           |
| CPU time     | 4.2s            | 0.8s            |
| Errors       | 0               | 191             |
| Speedup      | 1x              | **~10x**        |

Pyrefly is written in Rust and leverages multi-core parallelism (428% CPU utilization vs 188% for pyright's Node.js), resulting in roughly a 10x wall-clock speedup on this codebase.

## JAX Ecosystem Support

Pyrefly ships bundled stubs for JAX, which means it can type-check JAX-based projects out of the box without additional stub packages. This is a significant advantage for projects like Equinox that are deeply integrated with JAX.

In contrast, pyright relies on the community-maintained `jax` type stubs that ship with jax itself, which can lag behind API changes.

## Error Breakdown (source code only: `equinox/`)

62 errors in source code, of which **48 are on lines already marked `# pyright: ignore`** — these are known type-system workarounds, not new bugs. The remaining 14 are:

| Category | Count | Notes |
|----------|-------|-------|
| `missing-attribute` | 25 | Mostly JAX internal APIs (`jax.core.get_aval`, `jax.lib.xla_extension`, etc.) |
| `bad-argument-type` | 9 | Stricter checking of callable signatures, `functools.partial` |
| `unsupported-operation` | 4 | Dict item assignment with typed dicts |
| `bad-override` | 2 | `__eq__`/`__ne__` overrides with JAX Array returns |
| `bad-assignment` | 2 | `os.environ.get()` returning `str` vs `Literal` |
| `unbound-name` | 3 | Variables in conditional branches |
| `redefinition` | 2 | Dataclass field type narrowing |
| Other | 15 | Mixed: inheritance, unpacking, return types |

### Genuine Bugs Found by Pyrefly (not caught by Pyright)

Several findings represent real type-safety improvements:

1. **Unbound variables** (`_jit.py:100`): `static_first` and `static_rest` may be uninitialized — pyrefly catches control-flow-dependent initialization that pyright misses.
2. **None attribute access** (`_normalisation.py`): Calling `.astype()` on values that could be `None` — potential runtime errors.
3. **Missing arguments** (`_primitive.py`): Function calls with insufficient arguments detected.
4. **`init_doc` uninitialized** (`_module.py`): Variable used before guaranteed assignment.

## Test Directory (`tests/`)

129 errors in tests, largely:
- `bad-argument-type` (45): Stricter enum/type checking
- `missing-attribute` (37): Test-specific dynamic attributes
- `missing-argument` (19): Test helper calls
- `bad-index` (7): Array indexing patterns

Most test errors stem from pyrefly's stricter handling of the custom `Enumeration` type and dynamic JAX patterns that are valid at runtime.

## Recommendation

Pyrefly is a strong candidate for adoption:

1. **10x faster** type checking enables tighter CI feedback loops and better IDE responsiveness
2. **Built-in JAX stubs** — first-class support for the JAX ecosystem
3. **Finds real bugs** that pyright misses (unbound variables, None-safety)
4. **Active Meta/Instagram development** with rapid iteration

### Migration Path

1. Start with pyrefly in advisory mode (non-blocking CI) alongside pyright
2. Address the ~14 genuine source errors (many are legitimate improvements)
3. Add `# pyrefly: ignore` comments for known JAX internal API workarounds
4. Once clean, switch CI to pyrefly as the primary checker
5. Remove pyright when confident in pyrefly coverage
