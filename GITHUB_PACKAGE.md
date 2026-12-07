# Public repository scope

This update adds the official ACT / AlohaTransferCube benchmark to the existing M1 and archived simplified-M2 project.
M1 normal-scene API verification passed; recovery benefit remains unproven. The new ACT FP32 and FP16 configurations
each succeeded in 36/50 episodes. FP16 did not meet the preset benefit threshold, so FP32 remains the default.
The old simplified learning routes remain archived with their historical data, weights, failures and telemetry gaps.

The English and Chinese homepages use paragraph-plus-motion-GIF sections. Raw MP4s accompany each GIF.
Large third-party ACT weights (207 MB), environments, dependency wheels/logs, credentials and internal conversations
are excluded. No new experiments, training or paid API calls were performed for publication.

Existing remote history and experimental artifacts were preserved. Public document copies omit personal background,
private resume/contact details and internal conversation identifiers; local originals remain unchanged.
PACKAGING_MANIFEST.json inventories the current public source/evidence files, excluding itself and Git metadata.
scripts/package_github.py can package a clean tracked checkout without including untracked local files.

No project-wide license was chosen on the author's behalf. Dependencies and referenced pretrained policies retain
their respective licenses. The checkpoint is identified by upstream repository and revision rather than redistributed.
