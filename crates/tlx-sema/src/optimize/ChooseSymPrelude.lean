/- Shared finite-permutation, key-enumeration, counting, and order-dependent
ranking-selection prelude for choice-irrelevant symmetry certificates
(`ChooseSymCertificate.lean` and `KeyedFdChooseCertificate.lean`). -/
set_option autoImplicit false
namespace TlxOptimization.ChooseSymPrelude
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
noncomputable section

structure Permutation (K : Type) where
  toFun : K → K
  invFun : K → K
  left : ∀ k, invFun (toFun k) = k
  right : ∀ k, toFun (invFun k) = k

def Permutation.identity {K : Type} : Permutation K where
  toFun := id
  invFun := id
  left _ := rfl
  right _ := rfl

def Permutation.inverse {K : Type} (p : Permutation K) : Permutation K where
  toFun := p.invFun
  invFun := p.toFun
  left := p.right
  right := p.left

def Permutation.then {K : Type} (p q : Permutation K) : Permutation K where
  toFun := fun k => q.toFun (p.toFun k)
  invFun := fun k => p.invFun (q.invFun k)
  left k := by simp only [p.left, q.left]
  right k := by simp only [p.right, q.right]

abbrev Key {d : Nat} (sizes : Fin d → Nat) := Sigma (fun g : Fin d => Fin (sizes g))
abbrev GroupMask (d : Nat) := Fin d → Bool
abbrev GroupPerm {d : Nat} (sizes : Fin d → Nat) := ∀ g : Fin d, Permutation (Fin (sizes g))

instance instDecidableEqKey {d : Nat} {sizes : Fin d → Nat} : DecidableEq (Key sizes)
  | ⟨g1, i1⟩, ⟨g2, i2⟩ =>
    if h : g1 = g2 then
      by
        subst h
        exact if hi : i1 = i2 then isTrue (congrArg (Sigma.mk g1) hi)
        else isFalse (fun heq => by cases heq; exact hi rfl)
    else
      isFalse (fun heq => by cases heq; exact h rfl)

def GroupPerm.identity {d : Nat} {sizes : Fin d → Nat} : GroupPerm sizes :=
  fun _ => Permutation.identity

def GroupPerm.inverse {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) : GroupPerm sizes :=
  fun g => (p g).inverse

def GroupPerm.then {d : Nat} {sizes : Fin d → Nat} (p q : GroupPerm sizes) : GroupPerm sizes :=
  fun g => (p g).then (q g)

def GroupPerm.toFun {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) : Key sizes :=
  ⟨k.1, (p k.1).toFun k.2⟩

def GroupPerm.invFun {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) : Key sizes :=
  ⟨k.1, (p k.1).invFun k.2⟩

@[simp] theorem GroupPerm.toFun_fst {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) :
    (p.toFun k).1 = k.1 := rfl

@[simp] theorem GroupPerm.invFun_fst {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) :
    (p.invFun k).1 = k.1 := rfl

theorem GroupPerm.left {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) :
    p.invFun (p.toFun k) = k := by
  cases k with
  | mk g i => simp only [GroupPerm.toFun, GroupPerm.invFun, (p g).left]

theorem GroupPerm.right {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) (k : Key sizes) :
    p.toFun (p.invFun k) = k := by
  cases k with
  | mk g i => simp only [GroupPerm.toFun, GroupPerm.invFun, (p g).right]

theorem GroupPerm.injective {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) {x y : Key sizes} :
    p.toFun x = p.toFun y ↔ x = y := by
  constructor
  · intro h
    have := congrArg p.invFun h
    simpa only [p.left] using this
  · intro h; exact congrArg p.toFun h

theorem GroupPerm.inv_injective {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes) {x y : Key sizes} :
    p.invFun x = p.invFun y ↔ x = y := by
  constructor
  · intro h
    have := congrArg p.toFun h
    simpa only [p.right] using this
  · intro h; exact congrArg p.invFun h

def allKeys {d : Nat} (sizes : Fin d → Nat) : List (Key sizes) :=
  (List.finRange d).flatMap (fun g => (List.finRange (sizes g)).map (fun i => ⟨g, i⟩))

theorem mem_allKeys {d : Nat} {sizes : Fin d → Nat} (k : Key sizes) : k ∈ allKeys sizes := by
  rcases k with ⟨g, i⟩
  simp only [allKeys, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and]
  exact ⟨g, i, rfl⟩

theorem nodup_map_inj {α β : Type} {f : α → β} (hinj : ∀ x y, f x = f y → x = y) :
    ∀ {l : List α}, l.Nodup → (l.map f).Nodup
  | [], _ => List.nodup_nil
  | a :: t, h => by
    rw [List.map_cons, List.nodup_cons]
    have h1 := List.nodup_cons.mp h
    constructor
    · intro hm
      rcases List.mem_map.mp hm with ⟨x, hx, hfx⟩
      exact h1.1 (hinj x a hfx ▸ hx)
    · exact nodup_map_inj hinj h1.2

theorem nodup_length_eq {α : Type} [DecidableEq α] :
    ∀ {l1 l2 : List α}, l1.Nodup → l2.Nodup → (∀ x, x ∈ l1 ↔ x ∈ l2) → l1.length = l2.length
  | [], [], _, _, _ => rfl
  | [], b :: _, _, _, heq => absurd ((heq b).mpr (by simp)) (by simp)
  | a :: t, l2, h1, h2, heq => by
    have ha_not_t : a ∉ t := (List.nodup_cons.mp h1).1
    have ht_nd : t.Nodup := (List.nodup_cons.mp h1).2
    have ha_l2 : a ∈ l2 := (heq a).mp (by simp)
    have hlen : (l2.erase a).length + 1 = l2.length := by
      rw [List.length_erase_of_mem ha_l2]
      exact Nat.sub_add_cancel (List.length_pos_of_mem ha_l2)
    have hnd_erase : (l2.erase a).Nodup := h2.erase a
    have ih := nodup_length_eq ht_nd hnd_erase (fun x => by
      constructor
      · intro hx
        have hne : x ≠ a := fun h => ha_not_t (h ▸ hx)
        exact (List.mem_erase_of_ne hne).mpr ((heq x).mp (List.mem_cons_of_mem a hx))
      · intro hx
        have hne : x ≠ a := fun h => (List.Nodup.not_mem_erase h2) (h ▸ hx)
        have hx2 : x ∈ l2 := List.mem_of_mem_erase hx
        rcases List.mem_cons.mp ((heq x).mpr hx2) with rfl | hxt
        · exact absurd rfl hne
        · exact hxt)
    simp only [List.length_cons, ih, hlen]

def countFin (n : Nat) (f : Fin n → Bool) : Nat :=
  ((List.finRange n).filter f).length

theorem countFin_rename {n : Nat} (q : Permutation (Fin n)) (f : Fin n → Bool) :
    countFin n (fun i => f (q.invFun i)) = countFin n f := by
  unfold countFin
  let l1 := (List.finRange n).filter (fun i => f (q.invFun i))
  let l2 := (List.finRange n).filter f
  have h1 : l1.Nodup := (List.nodup_finRange n).filter _
  have h2 : l2.Nodup := (List.nodup_finRange n).filter _
  have hmap : (l1.map q.invFun).Nodup :=
    nodup_map_inj (fun x y h => by have := congrArg q.toFun h; simpa only [q.right] using this) h1
  have hlen := nodup_length_eq hmap h2 (fun x => by
    simp only [l1, l2, List.mem_map, List.mem_filter, List.mem_finRange, true_and]
    constructor
    · rintro ⟨y, hy, rfl⟩; exact hy
    · intro hx; exact ⟨q.toFun x, by simpa only [q.left] using hx, q.left x⟩)
  simpa only [List.length_map] using hlen

def countKeys {d : Nat} (sizes : Fin d → Nat) (mask : GroupMask d) (pred : Key sizes → Bool) : Nat :=
  ((List.finRange d).map (fun g => if mask g then countFin (sizes g) (fun i => pred ⟨g, i⟩) else 0)).sum

theorem countKeys_rename {d : Nat} {sizes : Fin d → Nat} (p : GroupPerm sizes)
    (mask : GroupMask d) (pred : Key sizes → Bool) :
    countKeys sizes mask (fun k => pred (p.invFun k)) = countKeys sizes mask pred := by
  unfold countKeys
  congr 1
  apply List.map_congr_left
  intro g _
  cases mask g
  · rfl
  · exact countFin_rename (p g) (fun i => pred ⟨g, i⟩)

-- Order-dependent CHOOSE over an arbitrary un-permuted ranking function.
def chooseMinBy {α : Type} (rank : α → Nat) : List α → Option α
  | [] => none
  | x :: xs =>
      match chooseMinBy rank xs with
      | none => some x
      | some y => if rank x ≤ rank y then some x else some y

theorem chooseMinBy_eq_none {α : Type} (rank : α → Nat) :
    ∀ (l : List α), chooseMinBy rank l = none ↔ l = []
  | [] => by simp [chooseMinBy]
  | x :: xs => by
    unfold chooseMinBy
    cases hm : chooseMinBy rank xs with
    | none => simp
    | some y => by_cases hle : rank x ≤ rank y <;> simp [hle]

theorem chooseMinBy_mem {α : Type} (rank : α → Nat) :
    ∀ {l : List α} {z : α}, chooseMinBy rank l = some z → z ∈ l
  | [], _, h => nomatch h
  | x :: xs, z, h => by
    unfold chooseMinBy at h
    cases hm : chooseMinBy rank xs with
    | none =>
      simp only [hm] at h
      injection h with hxz
      exact hxz ▸ List.mem_cons_self ..
    | some y =>
      simp only [hm] at h
      by_cases hle : rank x ≤ rank y
      · simp only [hle, ↓reduceIte] at h
        injection h with hxz
        exact hxz ▸ List.mem_cons_self ..
      · simp only [hle, ↓reduceIte] at h
        injection h with hyz
        exact List.mem_cons_of_mem x (chooseMinBy_mem rank (hyz ▸ hm))

-- Extensional finite sets (quotient of lists by element membership).
def listSetRel {α : Type} (l1 l2 : List α) : Prop :=
  ∀ x, x ∈ l1 ↔ x ∈ l2

def listSetoid (α : Type) : Setoid (List α) where
  r := listSetRel
  iseqv := {
    refl := fun _ _ => Iff.rfl
    symm := fun h x => (h x).symm
    trans := fun h1 h2 x => (h1 x).trans (h2 x)
  }

def FinSet (α : Type) : Type := Quotient (listSetoid α)

namespace FinSet

def ofList {α : Type} (l : List α) : FinSet α := Quotient.mk (listSetoid α) l

def mem {α : Type} (x : α) (s : FinSet α) : Prop :=
  Quotient.liftOn s (fun l => x ∈ l) (fun _ _ h => propext (h x))

instance {α : Type} : Membership α (FinSet α) := ⟨fun s x => FinSet.mem x s⟩

theorem mem_ofList {α : Type} {x : α} {l : List α} : x ∈ ofList l ↔ x ∈ l := Iff.rfl

theorem ext {α : Type} {s1 s2 : FinSet α} (h : ∀ x, x ∈ s1 ↔ x ∈ s2) : s1 = s2 := by
  induction s1 using Quotient.ind with
  | _ l1 =>
    induction s2 using Quotient.ind with
    | _ l2 => exact Quotient.sound h

def empty {α : Type} : FinSet α := ofList []

def insert {α : Type} (x : α) (s : FinSet α) : FinSet α :=
  Quotient.liftOn s (fun l => ofList (x :: l)) (fun _ _ h =>
    Quotient.sound (fun y => by simp only [List.mem_cons, h y]))

theorem not_mem_empty {α : Type} {x : α} : x ∉ (empty : FinSet α) := by
  intro h; exact List.not_mem_nil h

theorem mem_insert {α : Type} {x y : α} {s : FinSet α} :
    x ∈ insert y s ↔ x = y ∨ x ∈ s := by
  induction s using Quotient.ind with
  | _ l => exact List.mem_cons

def all {α : Type} (p : α → Bool) (s : FinSet α) : Bool :=
  Quotient.liftOn s (fun l => l.all p) (fun l1 l2 h => by
    apply Bool.eq_iff_iff.mpr
    simp only [List.all_eq_true]
    constructor
    · intro h1 x hx; exact h1 x ((h x).mpr hx)
    · intro h2 x hx; exact h2 x ((h x).mp hx))

theorem all_eq_true {α : Type} {p : α → Bool} {s : FinSet α} :
    s.all p = true ↔ ∀ x, x ∈ s → p x = true := by
  induction s using Quotient.ind with
  | _ l => exact List.all_eq_true

def any {α : Type} (p : α → Bool) (s : FinSet α) : Bool :=
  Quotient.liftOn s (fun l => l.any p) (fun l1 l2 h => by
    apply Bool.eq_iff_iff.mpr
    simp only [List.any_eq_true]
    constructor
    · rintro ⟨x, hx, hp⟩; exact ⟨x, (h x).mp hx, hp⟩
    · rintro ⟨x, hx, hp⟩; exact ⟨x, (h x).mpr hx, hp⟩)

theorem any_eq_true {α : Type} {p : α → Bool} {s : FinSet α} :
    s.any p = true ↔ ∃ x, x ∈ s ∧ p x = true := by
  induction s using Quotient.ind with
  | _ l => exact List.any_eq_true

end FinSet

private theorem exists_min_nat (Q : Nat → Prop) :
    ∀ n, Q n → ∃ m, Q m ∧ ∀ k < m, ¬ Q k := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro hn
    by_cases hlt : ∃ k, k < n ∧ Q k
    · rcases hlt with ⟨k, hkn, hqk⟩
      exact ih k hkn hqk
    · exact ⟨n, hn, fun k hkn hqk => hlt ⟨k, hkn, hqk⟩⟩

-- Order-dependent CHOOSE over an extensional predicate using an arbitrary un-permuted ranking.
def chooseMinPred {α : Type} (rank : α → Nat) (P : α → Prop) : Option α := by
  classical
  exact if h : ∃ x, P x then
    let x0 := Classical.choose h
    have hmin : ∃ m, (∃ x, P x ∧ rank x = m) ∧ ∀ k < m, ¬ (∃ x, P x ∧ rank x = k) :=
      exists_min_nat (fun m => ∃ x, P x ∧ rank x = m) (rank x0) ⟨x0, Classical.choose_spec h, rfl⟩
    some (Classical.choose (Classical.choose_spec hmin).1)
  else none

theorem chooseMinPred_eq_none {α : Type} (rank : α → Nat) (P : α → Prop) :
    chooseMinPred rank P = none ↔ ∀ x, ¬ P x := by
  classical
  unfold chooseMinPred
  split
  · rename_i h
    constructor
    · intro hnone; nomatch hnone
    · intro hfa; rcases h with ⟨x, hx⟩; exact absurd hx (hfa x)
  · rename_i h
    constructor
    · intro _ x hx; exact h ⟨x, hx⟩
    · intro _; rfl

theorem chooseMinPred_mem {α : Type} (rank : α → Nat) {P : α → Prop} {z : α}
    (h : chooseMinPred rank P = some z) : P z := by
  classical
  unfold chooseMinPred at h
  split at h
  · rename_i hex
    injection h with hzeq
    subst hzeq
    let x0 := Classical.choose hex
    have hmin : ∃ m, (∃ x, P x ∧ rank x = m) ∧ ∀ k < m, ¬ (∃ x, P x ∧ rank x = k) :=
      exists_min_nat (fun m => ∃ x, P x ∧ rank x = m) (rank x0) ⟨x0, Classical.choose_spec hex, rfl⟩
    exact (Classical.choose_spec (Classical.choose_spec hmin).1).1
  · nomatch h

end
end TlxOptimization.ChooseSymPrelude
