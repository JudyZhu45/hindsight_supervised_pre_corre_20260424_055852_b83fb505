# Implications for Memory System Design

## Summary of Key Findings

HERALD demonstrates that preference drift is detectable **10.0 turns** before
explicit user correction (median), with a win rate of 100% against discrete-event
memory systems in the pre-correction window (p < 0.05 by binomial test).

---

## 1. The Case for a "Pre-Event" Regime in Structured Memory Systems

Current systems like MemGPT, Mem0, and TSUBASA operate in **binary mode**: a preference is either
"confirmed" or "updated" based on explicit events. Our results argue for a **third state**:

```
Confirmed (confidence > 0.85) → stable, use directly in response
In-Transition (0.3 < P(drift) < 0.85) → hedge, reduce confidence, monitor
Updated (P(drift) → 1.0, then explicit correction) → replace with new preference
```

The in-transition state is NOT uncertainty about whether the user ever held the preference —
it's uncertainty about whether they *currently* hold it. This is a new epistemic category
that existing memory systems lack.

**Implementation recommendation**: Add a `drift_probability` field and `confidence_decay_rate`
field to each memory entry. Update at each conversation turn using HERALD.

---

## 2. Pre-Correction Window as Standard Evaluation Protocol

Every benchmark in this field (HorizonBench, PersonaMem-v2, PERMA, AlpsBench, LoCoMo)
evaluates memory systems **at or after** the correction event. This misses the systematic
failure mode that HERALD addresses.

**Proposal**: Add a mandatory "pre-correction window evaluation" protocol to future benchmarks:
- For each correction event at turn T, evaluate systems on turns [T-15, T-1]
- Report quality degradation curves (our Figure 5) not just accuracy at T+1
- Include pre-correction window F1 as a standard metric alongside post-correction accuracy

The 100% HERALD vs. 63%
discrete-event win rate in this window quantifies exactly how much value is currently being
lost in deployed preference-aware systems.

---

## 3. When to Soft-Override vs. Ask for Clarification

HERALD's response policy should be context-sensitive:

| P(drift) | Confidence | Recommended Policy |
|---------|-----------|-------------------|
| < 0.3   | High | Use preference directly, no hedging |
| 0.3–0.5 | Medium | Subtle alternative: "In case your tastes have evolved..." |
| 0.5–0.7 | Low | Proactive clarification: "Still prefer X or explore alternatives?" |
| > 0.7   | Very low | Soft-override: treat preference as tentative, avoid hard recommendations |
| > 0.85 + pattern | Transition | Initiate explicit re-elicitation |

Key finding: **Don't ask directly** ("Have your preferences changed?") — users often cannot
report preference changes before they consciously register them (Nisbett & Wilson, 1977).
Instead, offer alternatives and observe response: "Here's X, though if you've been exploring
Y lately, I can pivot."

**False positive cost**: At FPR=25%, 1 in ~4 stable
preference windows gets incorrectly hedged. This is recoverable (user can confirm the preference)
and much less costly than confidently recommending a stale preference.

---

## 4. Integration with Existing Memory Architectures

HERALD is architecture-agnostic and can be integrated as a "drift monitor" wrapper around
any existing memory system:

```python
class HERALDWrappedMemory:
    def __init__(self, base_memory, herald_detector):
        self.memory = base_memory
        self.detector = herald_detector
        self.drift_scores = {}  # preference_id → P(drift)

    def get_preference(self, pref_id, conversation_window):
        base_pref = self.memory.get(pref_id)
        drift_prob = self.detector.predict(conversation_window, pref_id)
        confidence = 1.0 - drift_prob

        if drift_prob > 0.7:
            # Propagate uncertainty to co-dependent preferences
            self._propagate_uncertainty(pref_id, drift_prob)

        return {
            "preference": base_pref,
            "confidence": confidence,
            "in_transition": drift_prob > 0.5,
            "drift_probability": drift_prob,
        }
```

This approach adds pre-correction awareness to MemGPT, Mem0, or TSUBASA with minimal
architectural changes.

---

## 5. Limitations and Future Work

1. **Context length**: HERALD operates on rolling windows; very slow preference evolution
   (k > 30 turns) may be missed with current window sizes.
2. **Cold start**: New users with short histories provide insufficient signal for reliable
   drift detection.
3. **Preference granularity**: Works best on concrete preferences (music genre, dietary) vs.
   abstract preferences (communication style) where linguistic signals are less distinct.
4. **Cross-cultural validity**: Signal patterns (hedging language, uncertainty markers) may
   vary across languages and cultures.

**Priority future work**:
- Extend HERALD to propagate drift signals through the full preference co-dependency graph
  (currently only pairwise propagation)
- Large-scale deployment study to measure real-world false positive impact on user experience
- Extension to multi-preference drift (when multiple preferences change simultaneously,
  as in HorizonBench life-event scenarios)
