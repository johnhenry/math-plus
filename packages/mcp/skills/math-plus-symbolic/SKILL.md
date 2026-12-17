---
name: math-plus-symbolic
description: Workflows for the math-plus symbolic tools, to derive, integrate, solve and simplify exactly, then verify the result numerically. Use when a task needs a correct closed-form answer for calculus or polynomial algebra.
---

# Symbolic math with math-plus

Tools: `symbolic_parse`, `symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate`, `symbolic_solve`,
`symbolic_evaluate`. Read the `math-plus-mcp` skill first for result format and general gotchas.

## Expression syntax

- Operators `+ - * / ^`, parentheses, explicit multiplication (`2*x`, never `2x`).
- Functions known to work: `sin`, `cos`, `tan`, `asin`, `sinh`, `exp`, `sqrt`, `ln`, `abs`, `sign`, `floor`; `log(base, x)` takes two arguments.
- Constants `pi` and `e`.
- Variables are any names you use; `symbolic_parse` lists them in `freeVariables`.

When unsure a function exists, run `symbolic_parse` or `symbolic_evaluate` on a tiny test first; an unknown
function errors instead of guessing.

## Recipes

### Derivative with a check

1. `symbolic_differentiate` `{expression: "x^2*y + sin(x*y)", variable: "y"}`.
2. Pick a point, compute the derivative with `symbolic_evaluate`, and compare with a finite difference of the
   original at the same point (two `symbolic_evaluate` calls at `y` and `y + 0.001`).

### Integral

- Indefinite: `{expression: "2*x"}` gives `x^2`. There is no `+C`; add it yourself when you write the answer.
- Definite: pass `lower` and `upper` (both numbers) and you get `{value}` directly. Passing only one errors.
- If the tool says the expression cannot be integrated by elementary rules, say so rather than guessing a
  closed form. A definite numeric value may still be available for some such integrands, so try the definite form.
- Check an indefinite result by differentiating it with `symbolic_differentiate` and comparing with the original
  via `symbolic_evaluate` at a couple of points.

### Solve

- Write `lhs = rhs` or just an expression meaning `= 0`.
- Works for polynomials up to degree 6 in the chosen `variable`. Always pass `variable` when the equation
  has more than one letter, and note the other letters would be treated as symbols the solver cannot handle
  (it errors, it does not return a formula in terms of them).
- Real roots only: an empty `solutions` list can mean no real roots.
- Verify each root: `symbolic_evaluate` the original expression at the root; it should be 0 (or very close,
  for irrational roots written as `sqrt(...)`).

### Simplify

`symbolic_simplify` is exact but conservative. For example `x + x + 2*x` becomes `4*x`, while `(x+1)^2` and
`sin(x)^2 + cos(x)^2` stay as written. Do not rely on it to expand products or apply trig identities; do those
by hand and use `symbolic_evaluate` at sample points to confirm two forms are equal.

### Numeric value

`symbolic_evaluate` `{expression: "x^2+y", variables: {x: 3, y: 1}}` gives `{value: 10}`. A `null` value means
the result was not finite or a variable was missing.

## Error recovery

| Message starts with | Likely cause | Fix |
|---------------------|--------------|-----|
| `Error: Unexpected token` | typo, implicit multiplication, unbalanced parentheses | rewrite with explicit `*`, re-run `symbolic_parse` |
| `Error: provide both lower and upper` | only one bound given | give both or neither |
| `Error: expression may contain at most one '='` | several equals signs | split into separate equations |
| `Error: solve: expression is not a polynomial` | non-polynomial, degree above 6, or symbolic coefficients | substitute numbers, or solve by hand |
| `Error: This expression cannot be integrated` | outside the elementary rules | report it, or try a definite integral |
| `Error: log() expects 2 arguments` | one-argument `log` | use `ln(x)` or `log(base, x)` |

More on argument shapes and output keys: `skills/math-plus-mcp/references/tool-behaviours.md`.
