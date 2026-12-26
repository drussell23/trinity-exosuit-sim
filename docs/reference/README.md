# Reference sheets for the suit's look

AI-generated (Gemini) design references, 2026-12-16. `config/suit_visual_profile.yaml` is the
source of truth; these sheets are what its numbers are read from.

Only the three sheets the scoring tools and rulers need are published here (`turnaround_v1`, `panel_map_v1`,
`side_views_v1`); the others named below and in config comments are not.

Which sheet to trust for what:

- **Sizes and heights:** only `turnaround_v1` and `panel_map_v1`. They share one 0–1.80 m ruler
  across every view (about 668 px per metre, 0 m at y = 1347).
- **Sizes and heights:** also `side_views_v1` (left and right, same ruler and scale as the panel map):
  depths, the shoulder and hip pivot discs, knee and ankle discs, boot length.
- **Body and plate cross-sections:** `cross_sections_v1` (chest, waist, mid-thigh, mid-shin, top-down,
  front facing down, each with its own cm rulers): the chain sections and plate standoff come from here.
- **Plate layout and seams:** `panel_map_v1` (front and back line art); `tpose_v1` for the arm plates,
  which the arms-down views hide (the rig's rest pose stays arms-down; only the layout is read).
- **Helmet:** `helmet_ortho_v1` (front, side, back, top at one consistent 26 cm scale) replaces
  `helmet_v1` for helmet sizes and shape.
- **Shapes only, not sizes:** `helmet_v1`, `back_torso_v1`, `joints_v1` and
  `shoulder_hand_boot_v1`. Their rulers span views drawn at different scales (the helmet's
  front view measures about 13 cm against its stated 0.32 m), so read sizes from the turnaround.
- **Colour close-ups (v2), shapes and detail only, not sizes:** `helmet_color_v2`, `back_torso_color_v2`
  (the back's panels are measured from it against the turnaround's heights), `joints_color_v2` (pistons,
  cables, pivot-disc bolts), `components_color_v2` (pauldron side shield, hand, boot).
- **Decal text and placement:** `decals_v2`, then `decal_sheet_v1`.
- **Material finish:** `materials_photo_v2` (satin and worn armour, brushed gunmetal, carbon weave, visor,
  lights, gold hairline), which replaces `materials_v1`.
- **Mood and lighting:** `concept_hero_v1`.


Deliberate departure: `turnaround_v1` and the decal sheet draw the chest emblem as a glowing
triangle pointing down. The suit keeps its own recessed Delta pointing up, glowing cyan, so
the design stays original.
