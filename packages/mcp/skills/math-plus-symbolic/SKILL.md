---
name: math-plus-symbolic
description: Workflows for the math-plus symbolic tools, to derive, integrate, take limits and Taylor series, expand, factor, substitute, solve and simplify exactly, then verify the result numerically. Use when a task needs a correct closed-form answer for calculus or polynomial algebra.
---

# Symbolic math with math-plus

Tools: `symbolic_parse`, `symbolic_simplify`, `symbolic_differentiate`, `symbolic_integrate`, `symbolic_solve`,
`symbolic_evaluate`, and since 0.3.0 `symbolic_limit`, `symbolic_taylor`, `symbolic_expand`, `symbolic_factor`,
`symbolic_substitute`, `symbolic_solve_system`. Read the `math-plus-mcp` skill first for result format and general gotchas.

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
`sin(x)^2 + cos(x)^2` stay as written. Use `symbolic_expand` to expand products; there is no tool for trig identities, so
check those with `symbolic_evaluate` at sample points.

### Limit

`symbolic_limit` `{expression: "sin(x)/x", point: 0}` gives `{value: 1}`; `{expression: "(x^2-1)/(x-1)", point: 1}`
gives `{value: 2}`. `variable` defaults to `x`; `point` is a number, or `"inf"` / `"-inf"`
(`{expression: "(2*x+1)/(x-3)", point: "inf"}` gives `{value: 2}`).

- The engine computes limits numerically (L'Hopital on 0/0 forms): the value is usually good to about 6 digits, but
  coarser for slowly converging cases (`sqrt(x)` from the right at 0 gives `0.001`). The tool refuses an expression that
  oscillates (`cos(1/x)` at 0 from the right) and a value that the expression's own values near the point contradict
  (a high-order 0/0 form such as `(exp(x^2)-1-x^2-x^4/2)/x^6`, whose true limit is 1/6): those are errors, not numbers.
  The oscillation test also refuses a very fast but convergent expression such as `sin(1000*x)/x` at 0 (it still wiggles at the
  smallest offsets checked); substitute `u = 1000*x` by hand, or ask for the limit of `sin(u)/u`.
  A one-sided limit approached numerically is slightly off (`direction: "left"` for `(x^2-1)/(x-1)` at 1 gives
  `1.999999`), so round before you quote it.
- `direction` is `"both"` (default), `"left"` or `"right"`. When the two sides visibly disagree, `"both"` is an
  error that names them: `abs(x)/x` at 0 gives `Error: the one-sided limits differ (left = -1, right = 1), ...`,
  and `1/x` at 0 gives left `-10000`, right `10000`. Then ask for each side with `direction`.
- Divergence shows up as `value: null` (`1/x^2` at 0) or a huge number (`1/x` with `direction: "right"` gives
  `1000000`; `ln(x)` from the right gives `-13.8`, a stand-in for minus infinity). `null` is also what you get when
  the engine cannot settle a limit (`x*sin(1/x)` at 0 is really 0, `(1+1/x)^x` at `inf` is really e, and both give `null`), or a
  variable is missing (`a*x` at 0): `null` means "no finite value found", never quote it as a limit of 0 or as proof of divergence.
- Check a limit by evaluating near the point: `sin(x)/x` at `x = 0.001` gives `0.99999983`.

### Taylor polynomial

`symbolic_taylor` `{expression: "exp(x)"}` gives `1 + x + x^2/2 + x^3/6 + x^4/24` (defaults: `variable` `x`,
`center` 0, `order` 4; `order` is an integer from 0 to 10). `{expression: "ln(x)", center: 1, order: 3}` gives
`x - 1 - (x - 1)^2/2 + (x - 1)^3/3`.

- Coefficients are decimal numbers divided out, so non-trivial ones print as decimals (`sqrt(1+x)` at order 4
  ends in `- 0.0390625*x^4`). Do not present those as exact fractions.
- The engine's derivatives grow fast for rational or nested expressions, so high orders can fail:
  `sin(x)*exp(x)/(1+x)` at order 6 gives `Error: the derivative of order 6 has 17303 nodes (the limit is 10000);
  this expression only supports orders up to 5 here ...`. Ask for the order the message names, or simplify first.
- A center where the function is not smooth errors instead of returning a polynomial: `abs(x)` about 0 gives
  `Error: the expression is not smooth at x = 0: its derivative of order 1 is -1 just left of the center and 1 just right of it ...`
  (`abs(x)` about 1 is fine and gives `x`). Other variables are an error too (`y*x^2` names `y`); substitute numbers first.
- A center where the function is undefined errors: `ln(x)` about 0 gives `Error: the series has a non-finite
  coefficient at order 0 ...`. Pick another center.
- Check by evaluating the polynomial and the function at a small `x`: at `x = 0.5`, order 4 for `exp(x)` gives
  `1.6484375` against `1.6487212707001282`.

### Expand and factor

- `symbolic_expand` `{expression: "(x+1)^2*(x-1)"}` gives `x^3 + x^2 - x - 1`; `(a+b)^3` gives
  `a^3 + 3*(a^2*b) + 3*(a*b^2) + b^3` (monomials are written as products, with the coefficient outside).
  It expands inside function arguments too (`sin((x+1)^2)` becomes `sin(x^2 + 2*x + 1)`).
- Powers above 8 are left alone (`(x+1)^9` comes back unchanged). An expansion estimated over about 300 terms is
  refused up front (`(a+b+c+d+f+g)^8` gives `Error: expanding this would produce about 1.3e+3 terms, over the 300
  limit; expand it in smaller pieces`). `(a+b+c+d)^8`, 165 terms, works.
- `symbolic_factor` `{expression: "x^3-6*x^2+11*x-6"}` gives `(x - 1)*(x - 2)*(x - 3)`; `x^2-1` gives
  `(x - 1)*(x + 1)`; `2*x^2+4*x` gives `2*(x*(x + 2))`.
- Factoring finds rational roots and a final quadratic. It returns an irreducible polynomial unchanged
  (`x^3+x+1` comes back as `1 + x + x^3`, and so does `x^2+1` as `1 + x^2`), and does not factor with a second
  variable (`x^2*y-y` comes back as written). Unchanged output means "not factored", not "proven irreducible".
- Check a factorisation by passing the result to `symbolic_expand`: `(x - 1)*(x - 2)*(x - 3)` gives back
  `x^3 - 6*x^2 + 11*x - 6`.

### Substitute

`symbolic_substitute` `{expression: "x^2+y", variable: "x", replacement: "y+1"}` gives `(y + 1)^2 + y`; a numeric
replacement folds (`replacement: "3"` gives `9 + y`). It simplifies but does not expand: chain `symbolic_expand`
to get `y^2 + 3*y + 1`. `replacement` is an expression string and goes through the same checks as `expression`.

### Linear systems

`symbolic_solve_system` `{equations: ["2*x + y = 5", "x - y = 1"], variables: ["x", "y"]}` gives
`{solution: {x: 2, y: 1}}` (numbers, not text/latex). Each equation is `lhs = rhs` or an expression meaning `= 0`.
Needs exactly one equation per variable and distinct variable names.

- Nonlinear (`x*y=5`), singular (`x+y=5` with `2*x+2*y=10`), and wrong-count systems are errors:
  `Error: solveSystem: equation 0 ("x*y - 5") is not linear in [x, y].`,
  `Error: solveSystem: the system is singular (rank 1 < 2 variables) and has no unique solution.`,
  `Error: solveSystem: expected 2 equations for 2 variables, got 1.`
- A stray letter that is not a listed variable counts as nonlinear: `x+a=5` with variables `x`, `y` gives the
  "not linear" error. List every unknown.
- Verify with `symbolic_evaluate`: `{expression: "2*x + y - 5", variables: {x: 2, y: 1}}` gives `0`.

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
| `Error: expression is too long / too large / too deeply nested` | over 2000 characters, 1000 nodes or depth 300 (new tools) | split the problem, simplify first |
| `Error: a sum would iterate N times` | `sum`/`product` range over 1000 in a new tool | shorten the range or sum by hand |
| `Error: the one-sided limits differ` | jump or pole at the point | call again with `direction` `"left"` and `"right"` |
| `Error: the derivative of order N has ...` | Taylor order too high for this expression | use the order the message allows |
| `Error: expanding this would produce about ...` | expansion too large | expand in smaller pieces |
| `Error: computation stopped after 5000 ms` | passed the size checks but too expensive | simplify the input or lower the order |

More on argument shapes and output keys: `skills/math-plus-mcp/references/tool-behaviours.md`.
