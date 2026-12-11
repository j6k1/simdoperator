# simdoperator

Rust library wrapping SIMD (AVX2) operations behind generic vector/matrix types. Edition 2024, single dependency (`rayon`). x86-64 machine with AVX2 is required at runtime; without it `AutoSelect::new()` fails with `NotSupportingError`.

## Commands

- Build: `cargo build`
- Test (all): `cargo test` — integration tests live in `tests/*.rs`; there are essentially no unit tests.
- Single test file: `cargo test --test traits_backend_avx2` · single test: `cargo test <name>`

## Repo gotchas

- This directory is **not a git repository**, and `opencode.jsonc` denies most `git *` commands anyway. Do not rely on `git diff`/history to review or revert changes.
- `.aider.chat.history.md` (~8 MB) and `.aider.input.history` are stale chat logs from another tool — exclude them from searches and never read them whole.
- The codebase is **not rustfmt-formatted** (imports and `where` clauses routinely exceed 1000 chars on one line, e.g. `src/backend/avx2.rs:9`). Do not run `cargo fmt` over the tree; match surrounding style instead.

## Architecture: the dispatch layers

Public types (`Vector`, `AccVector`, … in `src/lib.rs`) are generic over a backend `BE: Backend` (default `AutoSelect`). A single operation is wired through several layers, and every layer must stay consistent when you touch one:

1. Abstract traits — `src/traits.rs`: `BinaryOperator` / `UnaryOperator`, plus the public query traits `BinaryQuery` / `UnaryQuery`.
2. Conversion to backend-native operators — `ToSimdBinaryOperator<BE>` / `ToSimdUnaryOperator<BE>`, whose `NativeOperator: SimdBinaryOperator<BE, …>` does the lane math.
3. Dispatch traits on the backend — e.g. `SimdCombinationQueryVector`; implemented in `src/backend/avx2.rs` as thin `#[target_feature(enable = "avx2")]` wrappers.
4. Generic kernels with `const LANES: usize` — declared in `traits::kernel`, implemented in `src/backend/common.rs`. The Avx2 wrapper injects `{ <Self as SimdLanes<i8>>::LANES }`.

Conventions / failure modes:

- The long `where` clause of a dispatch trait is duplicated **verbatim** between the trait declaration (`traits.rs`) and the Avx2 impl (`avx2.rs`). Any drift yields E0276 "impl has stricter requirements than trait".
- A single missing bound (typically `OP: ToSimdBinaryOperator<BE>`) cascades into 40+ near-identical E0277 errors that all point at the Avx2 impl. Fix the root signature in `traits.rs`/`lib.rs` first; do not patch each error site.
- Dispatch traits and kernel traits share method names (`combination_query_vector_kernel`). Inside wrapper impls call kernels with fully qualified syntax: `<Self as SimdCombinationQueryVectorKernel<…>>::combination_query_vector::<N, LANES>(…)`.

- Lane-level traits (`SimdSub`/`SimdMul`/`SimdMask`/`SimdZero`/…) declare `unsafe fn`; their Avx2 impls carry only `#[target_feature(enable = "avx2")]`. On rustc ≥ 1.9x, `#[inline(always)]` + `#[target_feature]` on the same function is a **hard error** — inlining instead comes from generic orchestration layers (`SimdQueryVector for BE` etc. in common.rs) being `#[inline(always)]` and always instantiated *inside* a target_feature Avx2 dispatch method (LLVM then inlines tf leaves into the merged avx2 context; zero call overhead). Never instantiate those generic layers from non-target_feature callers, or leaves stay out-of-line per iteration.

