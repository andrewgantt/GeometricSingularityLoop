import Lake
open Lake DSL

package «GeometricSingularityLoop» where
  leanOptions := #[
    ⟨`pp.unicode.fun, true⟩,
    ⟨`autoImplicit, false⟩
  ]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.37.0-rc2"

@[default_target]
lean_lib «GeometricSingularityLoop» where
  globs := #[.submodules `GeometricSingularityLoop]
