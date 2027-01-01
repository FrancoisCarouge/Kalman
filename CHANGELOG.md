# Changelog

All notable changes to Kalman are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `sparse` and `mp_units_sparse` backends, of compile-time sparsity patterns.
- The filter keeps the structural zeros of its declared matrices, and its innovation uncertainty and gain store only the elements their equations compute. An estimate uncertainty that does not store an element its equations fill does not compile.
- Packet delay variation sample.

### Changed

- Requires CMake 4.5, up from 4.3.
- The gain `k` is the null matrix by default, no longer ones on its diagonal: no update has corrected the state yet. The estimates are unchanged.
- The state transition `f`, input control `g`, and output model `h` computed by a callable are null matrices until the callable first computes them, no longer ones on their diagonal. The estimates are unchanged.

### Removed

- The public `printer` type of the `print` decorator, and its `operator|`, are internal: `kalman{...} | print` is unchanged.

## [0.6.0] - 2026-11-27

### Added

- Compile-time update and conditioning policies: `joseph_form` (the default), `information_form`, `simple_form`, `symmetric_form`, `symmetrize`, and `floors{σ...}`.
- More filter forms, including an extended filter whose state transition takes the prediction arguments.
- Setting the `q`, `r`, `f`, `h`, and `g` characteristics from several values.
- Freestanding, real-time, and allocation-free support; `freestanding`, `eigexed`, and `mp_units_eigen` backends; a single-header amalgamation.
- Samples: stock price, pairs hedge ratio, beacon position, gimbal attitude, terrain estimation, range-bearing tracking, delayed target tracking, and wind airspeed scale, with situational diagrams and plots.
- Sample benchmarks with nanobench, and an embedded Arm Cortex-M4 footprint page and gate.

### Changed

- Requires C++26, up from C++23, and CMake 4.3, up from 3.15.
- Constrained constructor, `update`, `predict`, and member argument and value types; narrowing element values, lvalue `print` operands, and transposes of types without an implementation are rejected.
- The filter honors its declared output type and uncertainty; getters return without a copy.
- Uniform initialization, internal namespace scoping, and backend supports converged with TypedLinearAlgebra.
- Documentation restructured, with layer, public API, and sample diagrams.

### Removed

- The naive, naixed, lazy, and generator experimental backends.
- The `eigen_typed` and `quantity` backends, replaced by `eigexed` and `mp_units_eigen`.

### Compiler & Build

- Conversion, old-style cast, cast-qual, and null-dereference warnings; MSVC `/permissive-` and warnings as errors.
- Real-time sanitizer and Coverity workflows; full line and function coverage required; installed package and amalgamated header tests.

### Fixed

- The optimization filter, dangling internal data, the static initialization order of the ones and zeroes, and mp-units compatibility with MSVC.

## [0.5.3] - 2026-03-16

### Added

- Copy construction and assignment of filters.
- Matplot++ plotting support.
- Apollo lunar module abort guidance system extended filter sample.
- Eigen scalar-by-matrix division solution.

### Changed

- Systematic optional member types and API; generalized and simplified characteristics accesses.
- Simplified factory deducer and gain type; state transition is state independent.
- Filter nomenclature fixes; samples renamed to include their dimensions.
- C++23 static call operators; improved printer decorator.
- TypedLinearAlgebra backend updated; naive implementation made compatible with the typed matrix.
- Legacy benchmarks removed.

### Compiler & Build

- Clang 19 and 20 regression pipelines, upgraded Windows runners, latest CMake, exhaustive CppCheck level.
- Coverage comments supported and secured for pull requests from forked repositories.

### Fixed

- Filter name without update types pack, one/identity type, and a Clang `forward_like` defect workaround.

## [0.5.2] - 2025-05-19

### Added

- An authoritative forward declaration header, `fcarouge/kalman_forward.hpp`.
- TypedLinearAlgebra as an external project backend.

### Changed

- Internal namespace renamed `kalman_internal` for global uniqueness; format, printer, and utility support internalized.
- CMake: globally unique project name, lenient minimum version, standard `BUILD_TESTING` variable, subproject fence.

## [0.5.1] - 2025-05-02

### Fixed

- CMake installation.

## [0.5.0] - 2025-05-02

### Changed

- Code coverage produced by the project's own workflow; asserts forced on in support code.
- Eigen back at the head of its repository.

## [0.4.0] - 2025-02-28

### Added

- `{x, z, p, r}` and `{x, z, p, q, r}` filter configurations, conditional parameter packs, and pack outputs.
- Declarative filter construction, a `kalman_filter` concept, and deducing-`this` support.
- Indexed and quantity linear algebra backends; mp-units compatibility tests.
- Standard formatting of linear algebra types.

### Changed

- Type-safe innovation deduction, generalized gain types, and `one` replacing `identity` for generic correctness.
- Native `std::print` support.

### Compiler & Build

- Ubuntu 24.04, Clang 18, and GCC 14 builds; Windows environment preparation; CMake 3.30 minimum.
- Citation file verification.

### Fixed

- MSVC C2968 recursive alias declaration.

## [0.3.0] - 2024-09-16

### Added

- Modular, optional filter API: input, input control, and output model.
- Move construction.
- `println` utility support.

### Changed

- `std::format` replaces fmtlib.
- Some member types now conditionally present.

### Compiler & Build

- CodeQL, dependency review, and OpenSSF Scorecard workflows; action hashes pinned.

## [0.2.0] - 2023-08-07

### Added

- Linear algebra backend alternatives, including the Eigen backend isolation and a lazy evaluation experiment.
- Benchmarks across linear algebra backends.
- Namespaced CMake target alias, shared configuration, and pkg-config support.

### Compiler & Build

- Matrix builds with GCC and Clang, sanitizers, format verification, and CppCheck.

## [0.1.0] - 2022-11-25

### Added

- Initial release: a generalized, customizable Kalman filter supporting state, output, and input dimensions, extended filters, and additional prediction and update arguments.

[Unreleased]: https://github.com/FrancoisCarouge/Kalman/compare/0.6.0...HEAD
[0.6.0]: https://github.com/FrancoisCarouge/Kalman/compare/0.5.3...0.6.0
[0.5.3]: https://github.com/FrancoisCarouge/Kalman/compare/0.5.2...0.5.3
[0.5.2]: https://github.com/FrancoisCarouge/Kalman/compare/0.5.1...0.5.2
[0.5.1]: https://github.com/FrancoisCarouge/Kalman/compare/0.5.0...0.5.1
[0.5.0]: https://github.com/FrancoisCarouge/Kalman/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/FrancoisCarouge/Kalman/compare/0.3.0...0.4.0
[0.3.0]: https://github.com/FrancoisCarouge/Kalman/compare/0.2.0...0.3.0
[0.2.0]: https://github.com/FrancoisCarouge/Kalman/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/FrancoisCarouge/Kalman/releases/tag/0.1.0
