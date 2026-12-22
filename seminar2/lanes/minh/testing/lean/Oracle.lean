/-
Reference model of the PAD metrics on exact integers, plus proofs of the properties the report relies on.

Convention of `seminar2/eval/metrics.py`: a sample is called an attack iff `score ≥ t`.
Every finite float is an integer once the scores of one case share a denominator, so `Int` scores lose nothing.
Results are printed as exact fractions `num/den`; `test_lean_oracle.py` compares them with the Python code.

Core Lean only, no Mathlib.  Type-check: `lean Oracle.lean`.  Run: `lean --run Oracle.lean < cases.txt`.
-/

namespace Pad

/-! ### Definitions -/

/-- Credit of one (attack, live) pair in half points: win 2, tie 1, loss 0. -/
def credit (p n : Int) : Nat := if n < p then 2 else if n = p then 1 else 0

def row (p : Int) : List Int → Nat
  | [] => 0
  | n :: ns => credit p n + row p ns

/-- Twice the Mann-Whitney U statistic; AUC = `u2 / (2 * |pos| * |neg|)`. -/
def u2 : List Int → List Int → Nat
  | [], _ => 0
  | p :: ps, neg => row p neg + u2 ps neg

/-- Attacks accepted as live at threshold `t`; APCER = `missed / |spoof|`. -/
def missed (t : Int) (spoof : List Int) : Nat := spoof.countP (fun s => decide (s < t))

/-- Live faces rejected at threshold `t`; BPCER = `rejected / |live|`. -/
def rejected (t : Int) (live : List Int) : Nat := live.countP (fun s => decide (t ≤ s))

/-! ### Proofs -/

theorem credit_swap (p n : Int) : credit p n + credit n p = 2 := by
  unfold credit; split <;> split <;> (try split) <;> (try split) <;> omega

theorem u2_nil_right (ps : List Int) : u2 ps [] = 0 := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp [u2, row, ih]

theorem u2_cons_right (n : Int) (ps ns : List Int) :
    u2 ps (n :: ns) = (ps.map (fun p => credit p n)).sum + u2 ps ns := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp only [u2, row, ih, List.map_cons, List.sum_cons]; omega

theorem row_add_col (p : Int) (ns : List Int) :
    row p ns + (ns.map (fun n => credit n p)).sum = 2 * ns.length := by
  induction ns with
  | nil => rfl
  | cons n ns ih =>
    have h := credit_swap p n
    simp only [row, List.map_cons, List.sum_cons, List.length_cons]; omega

/-- Swapping the two classes turns AUC into `1 - AUC`, ties included. -/
theorem u2_swap (pos neg : List Int) : u2 pos neg + u2 neg pos = 2 * (pos.length * neg.length) := by
  induction pos with
  | nil => simp [u2, u2_nil_right]
  | cons p ps ih =>
    have h := row_add_col p neg
    rw [u2_cons_right]
    simp only [u2, List.length_cons, Nat.add_mul, Nat.one_mul]
    omega

/-- AUC never exceeds 1. -/
theorem u2_le (pos neg : List Int) : u2 pos neg ≤ 2 * (pos.length * neg.length) := by
  have := u2_swap pos neg; omega

theorem credit_mono (f : Int → Int) (hf : ∀ a b, a < b → f a < f b) (p n : Int) :
    credit (f p) (f n) = credit p n := by
  unfold credit
  rcases Int.lt_trichotomy n p with h | h | h
  · simp [h, hf n p h]
  · subst h; simp
  · have h' := hf p n h
    have a : ¬ n < p := by omega
    have b : ¬ n = p := by omega
    have c : ¬ f n < f p := by omega
    have d : ¬ f n = f p := by omega
    simp [a, b, c, d]

/-- AUC does not change under a strictly increasing map of the scores. -/
theorem u2_mono (f : Int → Int) (hf : ∀ a b, a < b → f a < f b) (pos neg : List Int) :
    u2 (pos.map f) (neg.map f) = u2 pos neg := by
  have hr : ∀ p, row (f p) (neg.map f) = row p neg := by
    intro p
    induction neg with
    | nil => rfl
    | cons n ns ih => simp [row, credit_mono f hf, ih]
  induction pos with
  | nil => rfl
  | cons p ps ih => simp [u2, hr, ih]

/-- Raising the threshold never lowers APCER. -/
theorem missed_mono {t u : Int} (h : t ≤ u) (spoof : List Int) : missed t spoof ≤ missed u spoof := by
  apply List.countP_mono_left
  intro s _ hs
  simp only [decide_eq_true_eq] at *
  omega

/-- Raising the threshold never raises BPCER. -/
theorem rejected_anti {t u : Int} (h : t ≤ u) (live : List Int) : rejected u live ≤ rejected t live := by
  apply List.countP_mono_left
  intro s _ hs
  simp only [decide_eq_true_eq] at *
  omega

/-- A threshold for which every comparison is false (IEEE NaN) gives zero misses and zero false alarms on any data,
so an unchecked NaN threshold reads as a perfect detector. -/
theorem nan_threshold_reads_as_perfect {α : Type} (lt ge : α → Bool)
    (hlt : ∀ s, lt s = false) (hge : ∀ s, ge s = false) (live spoof : List α) :
    spoof.countP lt = 0 ∧ live.countP ge = 0 := by
  constructor
  · simp [List.countP_eq_zero, hlt]
  · simp [List.countP_eq_zero, hge]

/-! ### Exhaustive optima.  The candidates (every score, and one value above all) realise every operating point. -/

def cands (live spoof : List Int) : List Int :=
  let all := live ++ spoof
  let top := all.foldl max (all.headD 0)
  (top + 1) :: all

def absDiff (a b : Nat) : Nat := (a - b) + (b - a)

/-- Minimum of (|APCER - BPCER|, APCER + BPCER), lexicographic, both over `|live| * |spoof|`. -/
def eer (live spoof : List Int) : Nat × Nat :=
  let key := fun t =>
    let a := missed t spoof * live.length
    let b := rejected t live * spoof.length
    (absDiff a b, a + b)
  (cands live spoof).foldl
    (fun best t => let k := key t; if k.1 < best.1 || (k.1 == best.1 && k.2 < best.2) then k else best)
    (2 * live.length * spoof.length, 2 * live.length * spoof.length)

/-- Fewest rejected live faces with APCER ≤ `q / 100`. -/
def bpcerAt (q : Nat) (live spoof : List Int) : Nat :=
  (cands live spoof).foldl
    (fun best t => if missed t spoof * 100 ≤ q * spoof.length then min best (rejected t live) else best) live.length

/-- Most accepted live faces (`score ≤ t`) with at most `q / 100` of the attacks accepted (`score ≤ t`). -/
def tarAt (q : Nat) (live spoof : List Int) : Nat :=
  let acc := fun (t : Int) (xs : List Int) => xs.countP (fun s => decide (s ≤ t))
  (cands live spoof).foldl
    (fun best t => if acc t spoof * 100 ≤ q * spoof.length then max best (acc t live) else best) 0

/-- Most detected attacks with BPCER ≤ `q / 100`. -/
def recallAt (q : Nat) (live spoof : List Int) : Nat :=
  (cands live spoof).foldl
    (fun best t => if rejected t live * 100 ≤ q * live.length then max best (spoof.length - missed t spoof) else best) 0

end Pad

open Pad

def ints (s : String) : List Int := ((s.split (· == ' ')).toList.map (·.toString)).filterMap String.toInt?

/-- One case per line: `threshold | live scores | attack scores`. -/
def answer (line : String) : String :=
  match (line.split (· == '|')).toList.map (fun p => ints p.toString) with
  | [[t], live, spoof] =>
    let l := live.length
    let s := spoof.length
    let e := eer live spoof
    let out : List (Nat × Nat) :=
      [(u2 spoof live, 2 * s * l), (missed t spoof, s), (rejected t live, l),
       (missed t spoof * l + rejected t live * s, 2 * s * l), (e.2, 2 * s * l), (e.1, s * l),
       (bpcerAt 5 live spoof, l), (bpcerAt 1 live spoof, l), (tarAt 5 live spoof, l), (tarAt 1 live spoof, l),
       (recallAt 5 live spoof, s), (recallAt 1 live spoof, s)]
    " ".intercalate (out.map (fun (a, b) => s!"{a}/{b}"))
  | _ => "bad line"

partial def loop (h : IO.FS.Stream) : IO Unit := do
  let line ← h.getLine
  if line.isEmpty then return
  IO.println (answer line.trimAscii.toString)
  loop h

def main : IO Unit := do loop (← IO.getStdin)
