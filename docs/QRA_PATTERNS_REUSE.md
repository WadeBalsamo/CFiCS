# Reusing CFiCS in the Qualitative Research Algorithm (QRA) — What Transfers, What Doesn't

**Status:** Design note (no implementation in this change)
**Audience:** CFiCS maintainers and readers who want to understand how CFiCS relates to the QRA pipeline integration.
**Companion document:** `docs/GNN_LAYER_DESIGN.md` in the Qualitative_Research_Algorithm repository (the full design).

---

## Summary

QRA is a computational-phenomenology pipeline for chronic-pain mindfulness-therapy transcripts. It classifies
*participant* segments into **VAAMR** stages and a 59-code **VCE** phenomenology codebook, and *therapist* segments into
**PURER** rhetorical-inquiry moves, then performs a mechanistic **FROM → CUE → TO** analysis to drive between-cohort
protocol adaptation.

The QRA team is adding a **GNN representation-and-discovery layer** that reuses CFiCS's *methods* — but **not** CFiCS as a
black-box classifier, and **not** its full codebook. CFiCS's value to QRA is its modeling patterns and its concrete,
observable **microcounseling-skills** label set. CFiCS's abstract Common-Factors (CF) and Intervention-Concepts (IC)
constructs are deliberately **not** imposed.

Importantly, the GNN layer is **not** intended to replace QRA's classifiers — QRA's VAAMR LLM-consensus already reaches
human-level inter-rater reliability. The GNN augments it by modeling stage *superposition*, granularizing the therapist
*cue* beyond a single label, and providing a measurement substrate *independent* of the LLM.

---

## What QRA reuses from CFiCS

1. **The graph-neural-network pattern.** The heterogeneous-graph + GraphSAGE backbone in `model.py`
   (`CFiCS.forward(x_text, x_graph, edge_index)`), reimplemented QRA-native over QRA's existing
   `Qwen3-Embedding-8B` vectors. The idea that graph structure over therapeutic constructs plus contextual embeddings
   beats text embeddings alone is the core transfer.
2. **Supervised contrastive learning.** The multi-task contrastive objectives in `loss.py`
   (`contrastive_loss`, `multi_task_contrastive_loss`) — used in QRA to organize the embedding space by stage / code /
   move / skill and to recover the *ordered* VAAMR re-habituation manifold.
3. **Multi-task heads.** CFiCS's split-logit multi-task design becomes QRA's per-framework heads (soft-VAAMR, VCE, PURER,
   microskills).
4. **Inductive node attachment.** The principle that new utterances can be attached to a frozen construct graph (via kNN
   in embedding space) and classified without retraining — essential for QRA's corpus-scale, multi-cohort use.
5. **The 8 microcounseling-skills label set + its 182 labeled exemplars.** From
   `data/htc_examples_ids_with_pure_skills.csv`: Reflective Listening, Genuineness, Validation, Affirmation, Respect for
   Autonomy, Asking for Permission, Open-ended Question, Neutral. These are **re-embedded with Qwen3** and used as
   weak-supervision anchors for a therapist-side skills sub-layer. In QRA, microskills relate to PURER moves the way VCE
   relates to VAAMR stages: a granular, multi-label *behavioral* sub-layer that cross-validates and subtypes the primary
   therapist framework.

## What QRA does NOT reuse

1. **CF and IC as imposed labels.** Common Factors (Bond / Goal Alignment / Task Agreement / Neutral) and Intervention
   Concepts (EAR / Collaboration / Neutral) are abstract, inferred relational states that overlap with QRA's PURER
   framework and are not validated for the chronic-pain MBI population. They are not added as classifier labels.
   *Exception — interpretive lexicon:* QRA's coupling-discovery capability tries to *inductively* learn the relationship
   between therapist language and subsequent participant stage movement. If latent alliance-like factors emerge from the
   data, QRA interprets them *post hoc against* the CF/IC vocabulary — rediscovering common factors rather than imposing
   them.
2. **ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`).** QRA standardizes on `Qwen3-Embedding-8B`, which it already
   computes for segmentation and VCE. Using one embedding model removes domain-shift and dependency cost.
3. **The transductive 182-node training setup** in `data_loading.py` / `train.py`. QRA needs inductive, corpus-scale
   inference, not a fixed transductive graph.
4. **The broken graph-construction and inference paths.** `data_loading.py` imports `get_node_data` / `get_edge_indices`
   from an `example_data` module that does not exist in the repository, and `eval.predict_new_text` /
   `classify_unseen_texts` either use a signature `model.py` does not support or pass empty edges (so the GNN does no
   message passing — discarding the graph prior). QRA reimplements graph construction and inference from scratch; none of
   these paths are ported.
5. **wandb coupling.** Not relevant to QRA's analysis layer.

---

## Why only the skills axis (and not CF/IC)

The microcounseling skills are **concrete and surface-observable** — what the therapist actually *does* in an utterance
(asks an open question, reflects, validates). They subtype PURER cleanly: e.g., a *Phenomenology* move executed via
Open-ended Question + Reflective Listening, or a *Reinforcement* move via Affirmation + Validation. This gives QRA a
therapist-side analog of VCE and a built-in **skills × PURER** cross-validation.

CF/IC, by contrast, are **inferred relational/alliance states** — exactly the kind of higher-order construct that risks
codebook proliferation and competition with PURER if imposed top-down. QRA's position is to let the graph *discover*
whether such structure exists in the dyadic coupling between therapist and participant language, and only then interpret
it against CF/IC. This keeps the construct vocabulary disciplined (Participant: VAAMR / VCE; Therapist: PURER / Skills)
while leaving an honest, data-driven path to the common-factors question.

---

## Pointers

- CFiCS model: `model.py` (`CFiCS`), `loss.py` (contrastive losses), `data_loading.py` (encoding + intended graph
  construction), `config/config.yml`.
- Skills label set + exemplars: `data/htc_examples_ids_with_pure_skills.csv` (columns include
  `skill`, `skill_full_label`, `skill_id`).
- Full QRA-side design, architecture, capabilities (A–E), risks, and pipeline touchpoints:
  `docs/GNN_LAYER_DESIGN.md` in the Qualitative_Research_Algorithm repository.
