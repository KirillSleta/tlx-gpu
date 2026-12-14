---- MODULE Slots ----
\* Workers take slices of shared cards. A worker asks for a slice size, is
\* placed on a card with room for it, and may release it. The capacity
\* check sums the slices on a card with a recursive set sum, and SYMMETRY
\* over the workers lets the explorer count each placement once.
EXTENDS Naturals, FiniteSets, TLC
CONSTANTS Workers, Cards, Cap, Sizes
VARIABLES want, on
Sum(S, f) ==
    LET RECURSIVE S2(_)
        S2(T) == IF T = {} THEN 0 ELSE LET x == CHOOSE y \in T : TRUE IN f[x] + S2(T \ {x})
    IN S2(S)
OnCard(c) == {w \in Workers : on[w] = c}
Used(c) == Sum(OnCard(c), want)
Init == want = [w \in Workers |-> 0] /\ on = [w \in Workers |-> "none"]
Ask(w) == on[w] = "none" /\ want[w] = 0 /\ \E s \in Sizes : want' = [want EXCEPT ![w] = s] /\ UNCHANGED on
Place(w) == on[w] = "none" /\ want[w] > 0 /\ \E c \in Cards :
              /\ Used(c) + want[w] <= Cap
              /\ on' = [on EXCEPT ![w] = c] /\ UNCHANGED want
Release(w) == on[w] # "none" /\ on' = [on EXCEPT ![w] = "none"] /\ want' = [want EXCEPT ![w] = 0]
Next == \E w \in Workers : Ask(w) \/ Place(w) \/ Release(w)
WithinCap == \A c \in Cards : Used(c) <= Cap
Within4 == \A c \in Cards : Used(c) <= 4
Sym == Permutations(Workers)
====
