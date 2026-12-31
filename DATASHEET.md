# Datasheet (after Gebru et al.)
**Motivation.** Dense 3D bone labels for periodontal defects need surgery or expert reading of a 3D scan. This dataset supplies exact labels so that methods for sparse labels, view fusion and imaging shift can be compared.
**Composition.** 800 procedurally generated jaw segments (three labelled teeth and two neighbours); five simulated radiographs per imaging condition (320 x 224, 0.125 mm); dense map, defect list, six-site chart. 1,343 defects. No people, no patient-derived images.
**Generation.** Voxel phantom (0.125 mm) -> cone-beam Beer-Lambert projection -> blur, scatter, Poisson noise, display processing. One fixed seed per case.
**Design values.** Bone brightness, bone texture and the bone-loss mix were set against real periapical films (DenPAR) and checked on films kept aside (`docs/realism/`). Other ranges are design choices. Not validated by a reader study. Defects are deliberately more common than in the population.
**Development history.** (1) A pilot was discarded as too easy. (2) A first full version was scored once; its images looked unlike real films. (3) This version rebuilt anatomy, bone, resolution and disease mix, with new seeds. Network, training settings, conditions and scoring rules were carried over unchanged, and this test set was scored once.
**Known simplifications.** One common CEJ plane; one energy; blurred-image scatter model; no furcation defects, periapical lesions, implants, crowns or root canal treatment.
**Suitable uses.** Comparing algorithms; pretraining; studying label scarcity and imaging shift.
**Unsuitable uses.** Diagnosis; claims of clinical accuracy; estimates of disease prevalence.
**Trained weights.** 63 models trained on these simulated images only; never tested on real radiographs. Not for patient use.
**Known differences from real radiographs.** Bone texture 0.049 (DenPAR 0.056, unseen clinic films 0.079); bone brightness relative to root 0.52 (0.48 and 0.70); median bone loss 12.8% of root length (9.0% in unseen images). Teeth are more regular than real teeth. A simple texture classifier separates simulated from real films without error (48 of 48 matched crops), so a model trained only on these images may not work on real films.
**Maintenance.** Pradeep Kumar Yadalam, Pradeepkumar.sdc@saveetha.com
