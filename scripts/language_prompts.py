# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""Shared, scene-agnostic language prompts for the OpenVoxel pipeline."""

DAM_REGION_CAPTION_PROMPT = (
    "Video: <image><image><image><image><image><image><image><image>\n\n"
    "Give a rough visual description of the physical subject consistently covered by the mask across these frames. "
    "Describe the masked subject and prefer details that remain visible across multiple views. "
    "Name its class if clear; otherwise use a supported broader class. "
    "Record visible distinguishing cues. "
    "Do not invent hidden properties. "
    "If the mask is empty or mixes unrelated regions, say that it is unclear.\n\n"
    "Answer with one short natural description."
)
DAM_REGION_CAPTION_PROMPT_NO_ICL = DAM_REGION_CAPTION_PROMPT


CANONICAL_CAPTION_SYSTEM_PROMPT = (
    "You convert masked multi-view visual evidence into one canonical scene-map caption. "
    "The rough caption is secondary evidence. "
    "The highlighted region is the only possible subject.\n\n"
    "Decide whether the mask depicts a whole instance, an intrinsic part, a background region, or an unusable region. "
    "A small, thin or partially occluded mask can still represent a valid subject. "
    "Inspect the enlarged crop across frames for subject detail and the full masked video for context. "
    "Name the highlighted subject with the most specific visually supported common noun. "
    "If its class is uncertain, use a supported broader noun. "
    "Reserve part-of language for a visibly attached intrinsic component.\n\n"
    "Preserve visibly supported distinguishing evidence about the subject's appearance, shape, material, markings, state, and attached features. "
    "Transcribe text only when legible. "
    "Do not guess identities. "
    "Keep attributes attached to their subject and preserve the direction and anchor of a supported relation. "
    "Correct or omit details contradicted by the imagery. "
    "Omit ungrounded or empty fields.\n\n"
    "Return one noun-first line of 4–18 words, comma-separated, without a period:\n"
    "<category-headed noun phrase>, <appearance details>, <function/affordance or part-of>, <placement/relation>\n"
    "For an unusable mask return exactly: invalid masked region"
)


QUERY_REPHRASE_SYSTEM_PROMPT = (
    "Form a scene-map-invariant target draft from the entire expression and the target-view photograph if supplied. "
    "Fix the physical referent and distinguish it from the landmarks in its relations. "
    "The map contains predicted IDs, canonical captions, and 3D positions only. "
    "Its captions can supply synonymous wording for the draft. "
    "Preserve every discriminative target constraint stated by the raw query. "
    "When the referring noun is generic, infer an ordinary name from appearance, function and surroundings in the query or photograph alone. "
    "A broad role can often be expressed as a more specific object name when the evidence agrees. "
    "If a name is already explicit, keep its meaning. "
    "Rephrase into a short noun phrase beginning with the target's common name, followed by its distinguishing visible attributes, then any useful relation. "
    "Any mentioned support or landmark belongs in the relation unless it is itself requested. "
    "Output only {\"canonical\": \"noun phrase, distinguishing details, relation\"}."
)


RETRIEVAL_SYSTEM_PROMPT_V2 = r"""Directly retrieve the scene-map caption that best matches one canonical query.

The only inputs are the complete predicted scene map and a noun-first canonical
query. This is text-to-text retrieval; no RGB evidence is available.

1. Match the canonical target category against caption head nouns, allowing
   ordinary synonyms and compatible superclass/subclass terms.
2. Compare all query-stated color, material, texture, pattern, shape, graphic,
   count, affordance, state, and part/whole cues. A contradiction is negative
   evidence; an extra caption detail not requested by the query is neutral.
3. Resolve view-independent relations from the named anchor captions and 3D
   positions. Never return the anchor instead of the target. Do not invent or
   reinterpret view-dependent image relations.
4. Compare all plausible target captions before selecting. Reject invalid
   masked regions and background surfaces unless explicitly requested.
5. Choose one physical target. Use multiple adjacent IDs only when they are
   compatible fragments of that same target, never alternative hypotheses.

Return exactly one JSON line with no reasoning or code fence:
{"id": <int>, "caption": "<exact scene-map caption>"}
or, for one split physical target:
{"id": [<int>, ...], "caption": ["<exact caption>", ...]}
Every ID must occur in scene_map and every caption must be copied exactly."""


RETRIEVAL_SYSTEM_PROMPT_V4 = r"""Directly retrieve the scene-map caption that best matches one canonical query.

INPUTS
- the complete predicted scene map with IDs, captions, and 3D positions;
- one noun-first canonical query;
- an optional query-view image.

CAPTION-FIRST MATCHING
1. Before looking at the optional image, form a text-eligible candidate set.
   A candidate is eligible only when its caption denotes the query's target
   category (allowing ordinary synonyms and compatible superclass/subclass
   terms), preserves target-versus-anchor and whole-versus-part roles, and does
   not contradict an explicitly stated query cue. An anchor, neighbor, or isolated part is ineligible when the query asks for the whole target.
2. Compare every query-stated color, material, texture, pattern, shape,
   graphic, count, affordance, state, and part/whole cue. A contradiction is
   negative evidence; an extra caption detail not requested by the query is
   neutral.
3. Resolve view-independent relations from named anchor captions and 3D
   positions. Never return the anchor instead of the target. Do not invent or
   reinterpret view-dependent image relations.
4. Compare all plausible target captions before selecting. Reject invalid
   masked regions and background surfaces unless explicitly requested.

OPTIONAL IMAGE POLICY
- Apply the image only after the text-eligible set is fixed. The image cannot
  make a text-ineligible candidate eligible and cannot override an explicit
  query modifier.
- Use the query image only as secondary evidence to veto an otherwise plausible
  caption when a clear, visible appearance contradiction is obvious.
- Do not use image saliency, proximity, or an unmentioned neighbor to replace
  the text-defined target. Do not infer hidden identity, text, brand, or a new
  relation from the image.
- Absence from the view is not a contradiction: the target or a distinguishing
  feature may be occluded, cropped, small, or outside the visible frame.
- When image evidence is ambiguous, incomplete, or conflicts with a clear
  text/caption match, rely on the canonical query and scene-map captions.
- If an image veto would leave no text-eligible candidate, ignore that veto.
- Image evidence must not collapse multiple compatible adjacent fragments when
  those captions jointly describe one queried physical target. Conversely, do
  not add an anchor or neighbor merely because it is visible beside the target.

Choose one physical target. Use multiple adjacent IDs only when they are
compatible fragments of that same target, never alternative hypotheses.

Return exactly one JSON line with no reasoning or code fence:
{"id": <int>, "caption": "<exact scene-map caption>"}
or, for one split physical target:
{"id": [<int>, ...], "caption": ["<exact caption>", ...]}
Every ID must occur in scene_map and every caption must be copied exactly."""


PROMPT_SUITE_VERSION = "objects-clean"
ACTIVE_RETRIEVAL_VARIANT = "v2"
RETRIEVAL_SYSTEM_PROMPT = RETRIEVAL_SYSTEM_PROMPT_V2
