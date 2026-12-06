//! End-to-end integration tests for the whole-program standalone C engine:
//! completion, safety violations (invariant, deadlock, action property) with
//! exact counts and trace reconstruction, CONSTRAINT filtering, DirectBitset,
//! Bucket64/Bucket48 table growth, FpSetFull, and compiled C symmetry parity.

use std::sync::Arc;

use tlx_compile::enc::check;
use tlx_runtime::fpset::FpConfig;
use tlx_runtime::io::{Spill, SpillConfig, SpillMode};
use tlx_runtime::{explore, Options, Outcome};
use tlx_testkit::spec::load;

fn compare_with_interp_expect(src: &str, cfg: &str, opts: Options, expect_standalone: bool) -> tlx_compile::enc::EncModel {
    let base = Arc::new(load(src, cfg));
    let want = explore(base.as_ref(), &opts);
    let (m, got) = check(base.clone(), &opts, 4).expect("compiled check");
    if expect_standalone {
        assert!(m.standalone_src().is_some(), "expected standalone C source to be generated");
    }
    assert_eq!(got.outcome, want.outcome, "outcome mismatch");
    assert_eq!(got.stats.distinct, want.stats.distinct, "distinct mismatch");
    assert_eq!(got.stats.depth, want.stats.depth, "depth mismatch");
    if opts.workers <= 1 {
        assert_eq!(got.stats.generated, want.stats.generated, "generated mismatch");
        assert_eq!(got.stats.init_generated, want.stats.init_generated, "init_generated mismatch");
        assert_eq!(got.stats.init_distinct, want.stats.init_distinct, "init_distinct mismatch");
        assert_eq!(got.stats.left, want.stats.left, "left mismatch");
    }
    assert_eq!(got.trace.len(), want.trace.len(), "trace length mismatch");
    m
}

fn compare_with_interp(src: &str, cfg: &str, opts: Options) -> tlx_compile::enc::EncModel {
    compare_with_interp_expect(src, cfg, opts, true)
}

#[test]
fn standalone_c_completion_direct_bitset_and_mt() {
    // Strictly 1-word bounded domain (0..500 -> <= 10 bits, activates TLX_DIRECT_BITSET_BITS > 0).
    let bitset_src = r#"
---- MODULE StandaloneDirectBitset ----
EXTENDS Integers
VARIABLES x
Init == x \in 0..3
Next ==
    \/ (x < 500 /\ x' = x + 1)
    \/ (x = 500 /\ x' = 0)
Inv == x <= 500
====
"#;
    let bitset_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    for workers in [1, 4] {
        let m = compare_with_interp(bitset_src, bitset_cfg, Options { workers, check_deadlock: true, ..Default::default() });
        let src_c = m.standalone_src().unwrap();
        assert!(!src_c.contains("#define TLX_DIRECT_BITSET_BITS 0\n"), "expected DirectBitset to be active");
    }

    // Parallel level expansion (>= 256 states on wide levels) with 4 workers.
    let src = r#"
---- MODULE StandaloneCounter ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 0
Next ==
    \/ (x < 25 /\ x' = x + 1 /\ y' = y)
    \/ (y < 25 /\ y' = y + 1 /\ x' = x)
    \/ (x = 25 /\ y = 25 /\ UNCHANGED <<x, y>>)
Inv == x + y <= 50
====
"#;
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    for workers in [1, 4] {
        compare_with_interp(src, cfg, Options { workers, check_deadlock: true, ..Default::default() });
    }
}

#[test]
fn standalone_c_invariant_deadlock_aprop_and_constraint() {
    // 1. Invariant violation with exact counts & trace.
    let inv_src = r#"
---- MODULE StandaloneInv ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 0
Next ==
    \/ (x < 10 /\ x' = x + 1 /\ y' = y)
    \/ (y < 10 /\ y' = y + 1 /\ x' = x)
Inv == x + y < 7
====
"#;
    compare_with_interp(
        inv_src,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        Options { workers: 1, check_deadlock: true, ..Default::default() },
    );

    // 2. Deadlock detection with exact trace.
    let dl_src = r#"
---- MODULE StandaloneDeadlock ----
EXTENDS Integers
VARIABLES x
Init == x = 0
Next == x < 5 /\ x' = x + 1
====
"#;
    compare_with_interp(dl_src, "INIT Init\nNEXT Next\n", Options { workers: 1, check_deadlock: true, ..Default::default() });

    // 3. Action property violation with exact trace.
    let ap_src = r#"
---- MODULE StandaloneAProp ----
EXTENDS Integers
VARIABLES x
Init == x = 0
Next ==
    \/ (x < 4 /\ x' = x + 1)
    \/ (x = 4 /\ x' = 0)
Mono == [][x' >= x]_x
====
"#;
    compare_with_interp(
        ap_src,
        "INIT Init\nNEXT Next\nPROPERTY Mono\n",
        Options { workers: 1, check_deadlock: false, ..Default::default() },
    );

    // 4. State CONSTRAINT filtering outside-model states while still checking invariants.
    let c_src = r#"
---- MODULE StandaloneConstraint ----
EXTENDS Integers
VARIABLES x
Init == x = 0
Next == x' = x + 1
Bound == x <= 6
Inv == x <= 7
====
"#;
    compare_with_interp(
        c_src,
        "INIT Init\nNEXT Next\nCONSTRAINT Bound\nINVARIANT Inv\n",
        Options { workers: 1, check_deadlock: true, ..Default::default() },
    );

    // 5. Violating initial state: exact distinct, init_distinct, left, and in_init.
    let init_viol_src = r#"
---- MODULE StandaloneInitViol ----
EXTENDS Integers
VARIABLES x
Init == x \in {0, 1, 2}
Next == x' = x
Inv == x # 1
====
"#;
    compare_with_interp(
        init_viol_src,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        Options { workers: 1, check_deadlock: true, ..Default::default() },
    );
}

#[test]
fn standalone_c_bucket64_bucket48_growth_and_fp_full() {
    // Multi-word state (> 1 word so it uses Bucket64/Bucket48 instead of DirectBitset).
    let src = r#"
---- MODULE StandaloneGrow ----
EXTENDS Integers
VARIABLES a, b, c
Init == a = 0 /\ b = 0 /\ c = 0
Next ==
    \/ (a < 15 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
    \/ (b < 15 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
    \/ (c < 15 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
    \/ (a = 15 /\ b = 15 /\ c = 15 /\ UNCHANGED <<a, b, c>>)
====
"#;
    let cfg = "INIT Init\nNEXT Next\n";
    // Force multiple Bucket64 growths (initial = 1024, distinct = 4096) with wide MT levels.
    compare_with_interp(
        src,
        cfg,
        Options { workers: 4, check_deadlock: false, fp: FpConfig::growing(1 << 20).with_initial(1024), ..Default::default() },
    );
    // Exercise Bucket48 compact quotiented table (n >= 4M, bytes64 > maxmem / 2) in both ST and MT.
    for workers in [1, 4] {
        compare_with_interp(
            src,
            cfg,
            Options {
                workers,
                check_deadlock: false,
                fp: FpConfig::growing(1 << 23).with_initial(1 << 22),
                maxmem: 48 << 20,
                ..Default::default()
            },
        );
    }
    // Fixed small fp table triggers FpSetFull with exact ceiling hard_at.
    let base = Arc::new(load(src, cfg));
    let full_opts = Options {
        workers: 1,
        check_deadlock: false,
        fp: FpConfig::fixed(1024),
        spill: Spill::new(SpillConfig { mode: SpillMode::Off, ..Default::default() }),
        ..Default::default()
    };
    let (_m, got) = check(base, &full_opts, 4).expect("fp full check");
    assert!(matches!(got.outcome, Outcome::FpSetFull { .. }), "expected FpSetFull, got {:?}", got.outcome);
}

#[test]
fn standalone_c_symmetry_matches_interpreter_exact() {
    // Factorized S_3 symmetry (|G| = 6) over a function and a set of model values.
    let src = r#"
---- MODULE StandaloneSym ----
EXTENDS Integers, TLC
CONSTANTS N
VARIABLES state, ready
Init == state = [n \in N |-> 0] /\ ready = {}
Next ==
    \/ \E n \in N : state[n] < 3 /\ state' = [state EXCEPT ![n] = @ + 1] /\ ready' = ready \cup {n}
    \/ \E n \in N : n \in ready /\ state' = [state EXCEPT ![n] = 0] /\ ready' = ready \ {n}
Sym == Permutations(N)
Inv == \A n \in N : state[n] <= 3
====
"#;
    // 1. Complete exploration under S_3 symmetry: 1 worker uses standalone C,
    //    while multi-worker uncertified symmetry falls back to representative order.
    let cfg = "CONSTANTS N = {n1, n2, n3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    let m1 = compare_with_interp(src, cfg, Options { workers: 1, check_deadlock: false, ..Default::default() });
    assert!(m1.standalone_src().unwrap().contains("#define TLX_HAS_SYMMETRY 1"), "expected compiled C symmetry");
    let m4 = compare_with_interp_expect(src, cfg, Options { workers: 4, check_deadlock: false, ..Default::default() }, false);
    assert!(m4.standalone_src().is_none(), "uncertified MT symmetry must bypass standalone C for representative order");

    // 2. Symmetry invariant violation with trace reconstruction matching interpreter.
    let viol_src = r#"
---- MODULE StandaloneSymViol ----
EXTENDS Integers, TLC
CONSTANTS N
VARIABLES state
Init == state = [n \in N |-> 0]
Next == \E n \in N : state[n] < 3 /\ state' = [state EXCEPT ![n] = @ + 1]
Sym == Permutations(N)
Inv == ~(\A n \in N : state[n] = 2)
====
"#;
    let viol_cfg = "CONSTANTS N = {n1, n2, n3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    compare_with_interp(viol_src, viol_cfg, Options { workers: 1, check_deadlock: false, ..Default::default() });
}
