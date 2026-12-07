# Contributing to Spark

Thanks for helping. Bug reports with a reproducible command are as valuable as patches.

## Build and test

```sh
cargo build --release --locked
cargo test --locked
node --test tools/testing/test_web_dashboard.cjs   # dashboard
cargo fmt                                          # before committing
```

Tests that need a GPU or model weights return early when those are missing, so a green run does not prove GPU
coverage. In your pull request, say which backend and model you ran. [Development guide](docs/DEVELOPMENT.md).

## Guidelines

- Keep single-user greedy output unchanged unless the change is meant to alter it. Parity tools are in
  `tools/testing/`.
- A new model architecture needs a fixture or reference comparison, and an entry in
  [docs/MODELS.md](docs/MODELS.md).
- Change a flag, endpoint or request field together with [docs/API.md](docs/API.md) or the
  [runtime options](docs/reference/runtime-options.md).
- Vulkan shaders are committed as SPIR-V. After editing `src/vulkan/shaders/`, run `tools/codegen/gen_spirv.sh`
  (needs `glslc`); `cargo test` checks that they match when `glslc` is installed, and skips that check otherwise.
- The web interface has no build step: edit the files in `src/web/` directly.
- Code taken from other projects needs a compatible license and an entry in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Commit messages

Spark uses [Conventional Commits](https://www.conventionalcommits.org/). Write one subject line, in the imperative
mood, at most 72 characters, with no trailing period:

```text
<type>(<optional scope>): <summary>
```

| Type | Use it for |
| --- | --- |
| `feat` | A new feature, model architecture or backend |
| `fix` | A bug fix |
| `perf` | A speed or memory improvement with no behavior change |
| `refactor` | A code change that neither fixes a bug nor adds a feature |
| `docs` | Documentation only |
| `test` | Adding or correcting tests |
| `build` | Build system, dependencies or packaging |
| `ci` | CI configuration |
| `chore` | Maintenance that does not touch the source or the tests |

Use a scope when it helps, for example `fix(cuda): ...`, `feat(serve): ...` or `perf(cpu_moe): ...`. Mark a breaking
change with `!` after the type or scope, for example `feat(api)!: ...`, and explain it in the commit body. Keep each
commit to one logical change, and add a body only when the reason for the change is not obvious from the subject.

## Reporting a problem

Include the exact GGUF filename, Spark version (`spark --version`), OS, GPU and driver, the command, and the full
error output. For security problems see [SECURITY.md](SECURITY.md).
