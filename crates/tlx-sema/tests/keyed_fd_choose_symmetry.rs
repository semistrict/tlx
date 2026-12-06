//! Unit and syntactic-perturbation tests for keyed functional-dependency
//! `CHOOSE` symmetry certification (`GeneratedKeyedChooseSymmetry`).

use tlx_front::cfg::parse_cfg;
use tlx_sema::{
    hir::{Expr, ExprKind, OpRef, RootSymbol},
    optimize::{choose_symmetry_certificate, symmetry_certificate},
    Program,
};

fn keyed_fd_cert(name: &str, spec: &str, cfg: &str, inv_names: &[&str], groups: &[Vec<String>]) -> Option<String> {
    let dir = tlx_testkit::TempDir::new("keyed-fd-choose-sema");
    let path = dir.write(&format!("{name}.tla"), spec);
    let mut p = Program::load(&path, &[]).unwrap();
    p.resolve_all_root();
    let mut root_expr = |root: &str| {
        let Some(RootSymbol::Def(id)) = p.lookup_root(root) else { panic!("missing {root}") };
        Expr::new(ExprKind::Apply { op: OpRef::Def(id), args: vec![] }, p.defs[id.idx()].span)
    };
    let init = root_expr("Init");
    let next = root_expr("Next");
    let obs: Vec<Expr> = inv_names.iter().map(|n| root_expr(n)).collect();
    choose_symmetry_certificate(&p, &parse_cfg(cfg).unwrap(), &init, &next, &obs, groups)
}

fn any_sym_cert(name: &str, spec: &str, cfg: &str, inv_names: &[&str], groups: &[Vec<String>]) -> Option<String> {
    let dir = tlx_testkit::TempDir::new("keyed-fd-any-sema");
    let path = dir.write(&format!("{name}.tla"), spec);
    let mut p = Program::load(&path, &[]).unwrap();
    p.resolve_all_root();
    let mut root_expr = |root: &str| {
        let Some(RootSymbol::Def(id)) = p.lookup_root(root) else { panic!("missing {root}") };
        Expr::new(ExprKind::Apply { op: OpRef::Def(id), args: vec![] }, p.defs[id.idx()].span)
    };
    let init = root_expr("Init");
    let next = root_expr("Next");
    let obs: Vec<Expr> = inv_names.iter().map(|n| root_expr(n)).collect();
    symmetry_certificate(&p, &parse_cfg(cfg).unwrap(), &init, &next, &obs, groups)
}

fn rm_acc_groups() -> Vec<Vec<String>> {
    vec![vec!["r1".into(), "r2".into()], vec!["a1".into(), "a2".into(), "a3".into()]]
}

#[test]
fn keyed_fd_paxos_commit_shape_certifies() {
    let proof = keyed_fd_cert(
        "KeyedFdChoose",
        include_str!("../../../proofs/symmetry/KeyedFdChoose.tla"),
        include_str!("../../../proofs/symmetry/KeyedFdChoose.cfg"),
        &["TypeOK", "Consistent"],
        &rm_acc_groups(),
    )
    .expect("KeyedFdChoose must certify through GeneratedKeyedChooseSymmetry");
    for needle in [
        "namespace TlxOptimization.GeneratedKeyedChooseSymmetry",
        "opsValid := by decide",
        "theorem inductive_invariant",
        "theorem orbit_key_equivalent",
        "theorem certificate",
        "theorem optimization_correct",
        "theorem specification_correct",
        "theorem counterexample_lifts",
        "theorem deadlock_preserved",
    ] {
        assert!(proof.contains(needle), "missing {needle}");
    }
}

#[test]
fn keyed_fd_single_key_1d_map_perturbation_certifies() {
    let spec = r#"---- MODULE SingleKeyFd ----
EXTENDS Integers, FiniteSets
CONSTANTS Instance, Acceptor, Quorum
VARIABLES slot, msgs
Init ==
    /\ slot = [a \in Acceptor |-> [seen |-> FALSE, payload |-> "none"]]
    /\ msgs = {}
Propose(ins) ==
    /\ ~\E m \in msgs : (m.kind = "prop") /\ (m.id = ins)
    /\ \E v \in {"yes", "no"} :
        msgs' = msgs \cup {[kind |-> "prop", id |-> ins, payload |-> v]}
    /\ UNCHANGED slot
Accept(acc) ==
    \E m \in msgs :
        /\ m.kind = "prop"
        /\ ~slot[acc].seen
        /\ slot' = [slot EXCEPT ![acc].seen = TRUE, ![acc].payload = m.payload]
        /\ msgs' = msgs \cup {[kind |-> "ack", id |-> m.id, src |-> acc, payload |-> m.payload]}
Decide(ins) ==
    /\ \E Q \in Quorum :
        LET mset == {m \in msgs : /\ m.kind = "ack" /\ m.id = ins /\ m.src \in Q}
        IN /\ \A ac \in Q : \E m \in mset : m.src = ac
           /\ msgs' = msgs \cup {[kind |-> "dec", id |-> ins, payload |-> (CHOOSE m \in mset : TRUE).payload]}
    /\ UNCHANGED slot
Next ==
    \/ \E ins \in Instance : Propose(ins) \/ Decide(ins)
    \/ \E acc \in Acceptor : Accept(acc)
Inv ==
    \A m1, m2 \in msgs :
        (m1.kind = "dec" /\ m2.kind = "dec" /\ m1.id = m2.id) => m1.payload = m2.payload
====
"#;
    let cfg = "CONSTANTS\n  Instance = {i1, i2}\n  Acceptor = {a1, a2, a3}\n  Quorum = {{a1, a2}, {a1, a3}, {a2, a3}}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    let groups = vec![vec!["i1".into(), "i2".into()], vec!["a1".into(), "a2".into(), "a3".into()]];
    let proof = keyed_fd_cert("SingleKeyFd", spec, cfg, &["Inv"], &groups)
        .expect("1-key FD with 1D map must certify without 2-key or ballot assumptions");
    assert!(proof.contains("namespace TlxOptimization.GeneratedKeyedChooseSymmetry"));
}

#[test]
fn keyed_fd_three_key_and_3d_map_perturbation_certifies() {
    let spec = r#"---- MODULE ThreeKeyFd ----
EXTENDS Integers, FiniteSets
CONSTANTS Shard, Instance, Acceptor, Majority, Round
VARIABLES voteState, msgs
Maximum(S) ==
    LET Max[T \in SUBSET S] ==
        IF T = {} THEN -1
        ELSE LET n == CHOOSE x \in T : TRUE
                 rmax == Max[T \ {n}]
             IN IF n >= rmax THEN n ELSE rmax
    IN Max[S]
Init ==
    /\ voteState = [sh \in Shard |-> [ins \in Instance |-> [acc \in Acceptor |-> [mbal |-> -1, bal |-> -1, val |-> "none"]]]]
    /\ msgs = {}
Phase1a(rnd, sh, ins) ==
    /\ msgs' = msgs \cup {[type |-> "p1a", shard |-> sh, ins |-> ins, bal |-> rnd]}
    /\ UNCHANGED voteState
Phase1b(acc) ==
    \E m \in msgs :
        /\ m.type = "p1a"
        /\ voteState[m.shard][m.ins][acc].mbal < m.bal
        /\ voteState' = [voteState EXCEPT ![m.shard][m.ins][acc].mbal = m.bal]
        /\ msgs' = msgs \cup {[type |-> "p1b", shard |-> m.shard, ins |-> m.ins, mbal |-> m.bal,
                               bal |-> voteState[m.shard][m.ins][acc].bal,
                               val |-> voteState[m.shard][m.ins][acc].val, acc |-> acc]}
Phase2a(rnd, sh, ins) ==
    /\ ~\E m \in msgs : (m.type = "p2a") /\ (m.shard = sh) /\ (m.ins = ins) /\ (m.bal = rnd)
    /\ \E MS \in Majority :
        LET mset == {m \in msgs : /\ m.type = "p1b"
                                  /\ m.shard = sh
                                  /\ m.ins = ins
                                  /\ m.mbal = rnd
                                  /\ m.acc \in MS}
            maxbal == Maximum({m.bal : m \in mset})
            val == IF maxbal = -1 THEN "aborted" ELSE (CHOOSE m \in mset : m.bal = maxbal).val
        IN /\ \A ac \in MS : \E m \in mset : m.acc = ac
           /\ msgs' = msgs \cup {[type |-> "p2a", shard |-> sh, ins |-> ins, bal |-> rnd, val |-> val]}
    /\ UNCHANGED voteState
Phase2b(acc) ==
    \E m \in msgs :
        /\ m.type = "p2a"
        /\ voteState[m.shard][m.ins][acc].mbal <= m.bal
        /\ voteState' = [voteState EXCEPT ![m.shard][m.ins][acc].mbal = m.bal,
                                          ![m.shard][m.ins][acc].bal = m.bal,
                                          ![m.shard][m.ins][acc].val = m.val]
        /\ UNCHANGED msgs
Next ==
    \/ \E rnd \in Round, sh \in Shard, ins \in Instance : Phase1a(rnd, sh, ins) \/ Phase2a(rnd, sh, ins)
    \/ \E acc \in Acceptor : Phase1b(acc) \/ Phase2b(acc)
Inv ==
    \A m1, m2 \in msgs :
        (m1.type = "p2a" /\ m2.type = "p2a" /\ m1.shard = m2.shard /\ m1.ins = m2.ins /\ m1.bal = m2.bal) => m1.val = m2.val
====
"#;
    let cfg = "CONSTANTS\n  Shard = {s1, s2}\n  Instance = {i1, i2}\n  Acceptor = {a1, a2, a3}\n  Majority = {{a1, a2}, {a1, a3}, {a2, a3}}\n  Round = {0, 1}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    let groups = vec![vec!["s1".into(), "s2".into()], vec!["i1".into(), "i2".into()], vec!["a1".into(), "a2".into(), "a3".into()]];
    let proof = keyed_fd_cert("ThreeKeyFd", spec, cfg, &["Inv"], &groups).expect("3-key (shard, ins, bal) FD with 3D map must certify");
    assert!(proof.contains("namespace TlxOptimization.GeneratedKeyedChooseSymmetry"));
}

#[test]
fn keyed_fd_custom_sentinels_renamed_fields_and_minimum_certify() {
    // Perturbations: renamed fields (`rnd`, `vrnd`, `vval`, `tag`, `peer`, `inst`),
    // custom integer sentinels `0` and `9` (rounds in `{1, 2}`), custom string sentinel `"nil"`,
    // and `Minimum` (`<=`) with base `9` instead of `Maximum` (`>=`) with base `-1`.
    let spec = r#"---- MODULE MinRenamedFd ----
EXTENDS Integers, FiniteSets
CONSTANTS Inst, Peer, Quorum, Rounds
VARIABLES state, net
Minimum(S) ==
    LET Min[T \in SUBSET S] ==
        IF T = {} THEN 9
        ELSE LET n == CHOOSE x \in T : TRUE
                 rmin == Min[T \ {n}]
             IN IF n <= rmin THEN n ELSE rmin
    IN Min[S]
Init ==
    /\ state = [i \in Inst |-> [p \in Peer |-> [mrnd |-> 0, vrnd |-> 9, vval |-> "nil"]]]
    /\ net = {}
Req(r, i) ==
    /\ net' = net \cup {[tag |-> "req", inst |-> i, rnd |-> r]}
    /\ UNCHANGED state
Resp(p) ==
    \E m \in net :
        /\ m.tag = "req"
        /\ state[m.inst][p].mrnd < m.rnd
        /\ state' = [state EXCEPT ![m.inst][p].mrnd = m.rnd]
        /\ net' = net \cup {[tag |-> "resp", inst |-> m.inst, mrnd |-> m.rnd,
                             vrnd |-> state[m.inst][p].vrnd, vval |-> state[m.inst][p].vval, peer |-> p]}
Prop(r, i) ==
    /\ ~\E m \in net : (m.tag = "prop") /\ (m.inst = i) /\ (m.rnd = r)
    /\ \E Q \in Quorum :
        LET picked == {m \in net : /\ m.tag = "resp"
                                   /\ m.inst = i
                                   /\ m.mrnd = r
                                   /\ m.peer \in Q}
            minrnd == Minimum({m.vrnd : m \in picked})
            chosen == IF minrnd = 9
                      THEN "cancel"
                      ELSE (CHOOSE m \in picked : m.vrnd = minrnd).vval
        IN /\ \A q \in Q : \E m \in picked : m.peer = q
           /\ net' = net \cup {[tag |-> "prop", inst |-> i, rnd |-> r, vval |-> chosen]}
    /\ UNCHANGED state
Vote(p) ==
    \E m \in net :
        /\ m.tag = "prop"
        /\ state[m.inst][p].mrnd <= m.rnd
        /\ state' = [state EXCEPT ![m.inst][p].mrnd = m.rnd,
                                  ![m.inst][p].vrnd = m.rnd,
                                  ![m.inst][p].vval = m.vval]
        /\ UNCHANGED net
Next ==
    \/ \E r \in Rounds, i \in Inst : Req(r, i) \/ Prop(r, i)
    \/ \E p \in Peer : Resp(p) \/ Vote(p)
Inv ==
    \A m1, m2 \in net :
        (m1.tag = "prop" /\ m2.tag = "prop" /\ m1.inst = m2.inst /\ m1.rnd = m2.rnd) => m1.vval = m2.vval
====
"#;
    let cfg = "CONSTANTS\n  Inst = {r1, r2}\n  Peer = {a1, a2, a3}\n  Quorum = {{a1, a2}, {a1, a3}, {a2, a3}}\n  Rounds = {1, 2}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    let proof = keyed_fd_cert("MinRenamedFd", spec, cfg, &["Inv"], &rm_acc_groups())
        .expect("custom sentinels (0, 99, \"nil\"), renamed fields, and Minimum fold must certify");
    assert!(proof.contains("namespace TlxOptimization.GeneratedKeyedChooseSymmetry"));
}

#[test]
fn keyed_fd_negative_soundness_mutations_fail_closed() {
    let base = include_str!("../../../proofs/symmetry/KeyedFdChoose.tla");
    let cfg = include_str!("../../../proofs/symmetry/KeyedFdChoose.cfg");
    let groups = rm_acc_groups();

    // (a) Removing uniqueness guard `~\E m \in msgs : (m.type = "phase2a") /\ (m.bal = bal) /\ (m.ins = rm)`
    let mut_a = base.replace("/\\ ~\\E m \\in msgs : (m.type = \"phase2a\") /\\ (m.bal = bal) /\\ (m.ins = rm)\n", "/\\ TRUE\n");
    assert_ne!(mut_a, base);
    assert!(
        any_sym_cert("KeyedFdChoose", &mut_a, cfg, &["TypeOK", "Consistent"], &groups).is_none(),
        "(a) removing uniqueness guard must fail closed"
    );

    // (b) Removing `maxbal = -1` guard when `-1` has uninitialized `.val`
    let mut_b = base.replace(
        "val == IF maxbal = -1\n                   THEN \"aborted\"\n                   ELSE (CHOOSE m \\in mset : m.bal = maxbal).val",
        "val == (CHOOSE m \\in mset : m.bal = maxbal).val",
    );
    assert_ne!(mut_b, base);
    assert!(
        any_sym_cert("KeyedFdChoose", &mut_b, cfg, &["TypeOK", "Consistent"], &groups).is_none(),
        "(b) removing sentinel guard must fail closed"
    );

    // (c) Omitting `m.ins = rm` from `mset`
    let mut_c = base.replace("/\\ m.ins = rm\n                                  /\\ m.mbal = bal", "/\\ m.mbal = bal");
    assert_ne!(mut_c, base);
    assert!(
        any_sym_cert("KeyedFdChoose", &mut_c, cfg, &["TypeOK", "Consistent"], &groups).is_none(),
        "(c) omitting key filter `m.ins = rm` from `mset` must fail closed"
    );

    // (d) Choosing key-bearing `.acc` instead of key-free `.val`
    let mut_d = base.replace("ELSE (CHOOSE m \\in mset : m.bal = maxbal).val", "ELSE (CHOOSE m \\in mset : m.bal = maxbal).acc");
    assert_ne!(mut_d, base);
    assert!(
        any_sym_cert("KeyedFdChoose", &mut_d, cfg, &["TypeOK", "Consistent"], &groups).is_none(),
        "(d) choosing key-bearing `.acc` must fail closed"
    );
}
