# Data Collection Protocol

This protocol is for the mid-term research stage. It does not imply that participant data have already been collected.

## Participant and equipment setup

- Recruit up to 10 volunteer students aged 17-19, subject to supervisor approval, school requirements, informed consent, and any additional requirements for participants under 18.
- Place the Galaxy Watch snugly on the same wrist for every activity, preferably the non-dominant wrist.
- Keep the Polar H10 attached for the entire controlled and free-living recording. Data without the H10 do not have the intended ECG reference.
- Carry the paired phone with the Research Logger service running. Temporary disconnection is tolerated because the watch now keeps durable local PPG and IMU files, but the connection should be restored before Stop so the final files can transfer.

## Controlled 45-minute block

Use a fixed order and save the corresponding marker at each transition. Each activity lasts 5 minutes.

1. `REST_1`: seated rest with the watch arm supported on a table.
2. `READING`: quiet reading with minimal wrist movement.
3. `STANDING`: standing still.
4. `WRIST_MOTION`: seated repeated wrist rotation and flexion at a steady pace.
5. `TYPING`: typing or handwriting with the watch hand.
6. `WALK`: normal indoor walking on a fixed route.
7. `BRISK_WALK`: brisk indoor walking on the same route.
8. `RECOVERY`: seated recovery with the arm still.
9. `REST_2`: final seated rest.

Stairs and running are not part of the core protocol. They may be added only after explicit supervisor and school approval.

## Extended free-living block

After `REST_2`, save the `FREE_LIVING` marker and let the participant continue ordinary, safe activities for several hours when practical. The intended duration is flexible rather than promised in advance. The participant should keep the watch, H10, and phone for the full recording and may add a Custom marker for unusual activities.

## Required pilot gate before recruitment

Complete a short physical-device session containing at least one custom activity marker. Stop the session, wait for both watch files to transfer, and press **Pilot check**. The application writes `pilot_validation.json` in the session folder and reports PASS only when all checks below succeed:

- PPG, IMU, and ECG each contain nonzero samples.
- Effective sampling rates are 20-30 Hz for PPG, 20-30 Hz for IMU, and 120-140 Hz for ECG.
- At least one event marker is present.
- The three streams overlap in time and their first timestamps differ by no more than 30 seconds.
- Both durable watch files were received by the phone.
- Timestamps are monotonic and no inter-sample gap exceeds 1 second.

Participant recruitment must not begin on the basis of a software build alone. A real phone-watch-H10 pilot must produce a PASS result first.
