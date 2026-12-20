@verified
def buggy_vacuous_gaming(x: Slice[f64], n: i64) -> f64:
    # ANTI-GAMING TEST: Contradictory preconditions (unsatisfiable spec!)
    requires(n > 10)
    requires(n < 5)
    return 0.0
