# Contributing to BayBrainGrads

Thank you for considering a contribution.  BayBrainGrads is a research-grade
library designed to be methodologically rigorous and reproducible.  All
contributions — bug reports, documentation improvements, new features, and
tests — are welcome.

---

## Table of contents

1. [Setting up a development environment](#setup)
2. [Running the test suite](#tests)
3. [Code style and linting](#style)
4. [Commit message conventions](#commits)
5. [Branching and pull-request workflow](#workflow)
6. [Scientific contribution guidelines](#science)
7. [Documenting your changes](#docs)
8. [Releasing a new version](#releasing)

---

## 1. Setting up a development environment <a name="setup"></a>

We use **Hatch** for environment and build management.  You do not need to
create a virtual environment manually.

```bash
# Clone the repository
git clone https://github.com/your-lab/baybraingrads.git
cd baybraingrads

# Install Hatch (once per machine)
pip install hatch>=1.12

# Create and enter the default dev environment
# (installs the package in editable mode + all dev extras)
hatch env create
hatch shell
```

If you prefer a plain `venv`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
```

### Installing pre-commit hooks

```bash
pre-commit install
```

This runs ruff (lint + format) and mypy on every commit.

---

## 2. Running the test suite <a name="tests"></a>

```bash
# Fast subset — skips Bayesian MCMC (< 30 s total)
hatch run test -- -m "not slow and not gpu"

# Full suite including Bayesian sampling (requires PyMC)
hatch run test

# With coverage report
hatch run cov
```

You can also use pytest directly if you are inside the Hatch shell:

```bash
pytest tests -v -m "not slow"
pytest tests/test_chat1.py -v
```

### Test markers

| Marker | Meaning |
|--------|---------|
| `slow` | Runs MCMC sampling; may take > 60 s.  Skipped on CI PRs. |
| `gpu`  | Requires a CUDA device.  Skipped on CPU-only machines. |
| `integration` | End-to-end pipeline tests.  Require all optional deps. |

---

## 3. Code style and linting <a name="style"></a>

We use **ruff** for linting, formatting, and import sorting — it replaces
flake8, black, isort, and pyupgrade in a single pass.

```bash
hatch run lint    # check only
hatch run fix     # auto-fix in place
hatch run typecheck  # mypy
```

The key conventions to follow in BayBrainGrads source:

- **Line length**: 95 characters.
- **Docstrings**: NumPy style throughout (see existing modules for examples).
- **Type hints**: All public functions must have complete type annotations.
  Return types are mandatory.
- **Dataclasses over dicts**: Structured outputs use `@dataclass` with
  provenance metadata fields (`subject_id`, `alignment`, `kernel`, …).
- **Lazy optional imports**: Imports for heavy optional dependencies
  (`pymc`, `brainspace`, `pyvista`, …) go inside the function body, not
  at module level, with a `try/except ImportError` guard.

---

## 4. Commit message conventions <a name="commits"></a>

We follow the [Conventional Commits](https://www.conventionalcommits.org/)
specification.  Every commit message should look like:

```
<type>(<scope>): <short description>

[optional body]

[optional footer]
```

Common types:

| Type | When to use |
|------|-------------|
| `feat` | New feature or public API addition |
| `fix`  | Bug fix |
| `test` | Adding or correcting tests |
| `docs` | Documentation only |
| `refactor` | Internal refactoring, no API change |
| `perf` | Performance improvement |
| `ci`   | CI / workflow changes |
| `chore` | Dependency bumps, build system |

Example:

```
feat(bayesian): add network-level posterior predictive checks

Adds sample_posterior_predictive_by_network() to BayesianModelResult,
enabling network-stratified model validation as recommended by
Gelman et al. (2013).

Closes #42
```

---

## 5. Branching and pull-request workflow <a name="workflow"></a>

- The `main` branch is always release-ready.  Direct pushes are disabled.
- Development happens on feature branches named `feat/<description>` or
  `fix/<description>`.
- Open a pull request against `main`.  The PR must pass all CI checks
  (lint, typecheck, fast tests) before it can be merged.
- Add yourself to the Contributors list in `CITATION.cff` if your
  contribution adds new functionality or fixes a non-trivial bug.

---

## 6. Scientific contribution guidelines <a name="science"></a>

BayBrainGrads is a methodologically opinionated library.  New statistical
methods should satisfy the following criteria before being added:

1. **Peer-reviewed basis**: the method must be published in a peer-reviewed
   venue or be a well-established community standard (e.g. BCTpy, BrainSpace
   defaults).  Cite the reference in the module docstring.

2. **Spatial autocorrelation**: any brain-map statistical test must use one
   of the four validated null-model families.  Never add a test that uses a
   parametric null without spatial autocorrelation control.

3. **Small-n validity**: the method must be appropriate for n ≈ 10–30.
   Between-group frequentist t-tests or ANCOVA are not appropriate for this
   sample size and will not be added.

4. **Provenance metadata**: the return object must carry the parameters used
   to produce it (kernel, sparsity, n_perm, prior type, …) so that results
   are reproducible from the object alone.

---

## 7. Documenting your changes <a name="docs"></a>

- Update the module-level docstring if you add a new public function.
- Add an entry to `CHANGELOG.md` under `[Unreleased]`.
- If adding a substantial new feature, add a tutorial notebook or example
  script under `docs/source/tutorials/` or `examples/`.
- Build docs locally to verify there are no Sphinx errors:

```bash
hatch run docs:build
hatch run docs:serve  # then open http://localhost:8000
```

---

## 8. Releasing a new version <a name="releasing"></a>

Releases are fully automated via GitHub Actions.  The version is derived from
git tags by `hatch-vcs`.  To release:

1. Update `CHANGELOG.md`: move `[Unreleased]` items under a new `[X.Y.Z]`
   section with today's date.
2. Commit: `git commit -m "chore(release): bump to vX.Y.Z"`.
3. Tag: `git tag vX.Y.Z && git push --tags`.
4. The `publish.yml` workflow will build, test on TestPyPI, then publish to
   PyPI and create a GitHub Release automatically.

---

*Thank you for helping make brain-gradient analysis more rigorous and reproducible.*
