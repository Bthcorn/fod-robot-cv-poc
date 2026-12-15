# Tennis-ball pivot: shortlist

Updated 2026-11-10. Team decisions below (SP1/SP2 split, thesis A, return + unload);
next: the professor (CV / edge AI).
Visual version: https://claude.ai/artifact/A643Tk7QMiEqLAmDr5MRoo

## Scope

- **SP1 (decided 2026-11-10):** robot detects balls and drives to them, stops with
  the ball centred within about 10 cm. No collector, no pickup. Indoor/lab only.
- **SP2:** collector (C1 vs C2), real court, theses D and F, removable onboard bin,
  return to an ArUco-marked bin and unload (see Return and unload).
- **Nice-to-have:** phone control page served from the Pi.
- **Out:** bag that unfolds into a basket, collecting during live play.

## Direction

Build a Tennibot-class collector on low-cost edge hardware (RPi 5 + Hailo-8) and
measure what Tennibot never publishes. The robot is not the claim; the
measurements are.

> Commercial collectors like Tennibot use vision but publish no efficiency
> data. Tennibot's own patent says the robot should "navigate as quickly as
> possible while still able to accurately detect" balls, with no method or
> data. We build a Tennibot-class robot on low-cost edge hardware and measure
> when and how much perception helps: speed adapted to detections, robustness
> on new courts, against a blind-sweep baseline.

## Platform (copied on purpose: cite, never claim)

| Part | Choice | Feasibility | Precedent |
|---|---|---|---|
| Detect + approach | Onboard camera, nearest ball first | Built: mAP50 0.943, 16.6 ms on Hailo | Tennibot patent, Ballbot 2012, Do 2025 |
| Localization | Wheel odometry, no SLAM | High | Tennibot uses a fixed visual target, not SLAM |
| Collector | C1 or C2, decided by bench test | C1 high, C2 probable | See Collector |
| Pickup confirmation | Break-beam in the intake | High | Needed by every option, and by thesis F |
| Ball storage | Removable bin on the robot | High | Tennibot's removable 80-ball bucket |

## Thesis, ranked

| Rank | Thesis | Why | Kill test |
|---|---|---|---|
| SP1 (decided) | **A**, blind sweep (B) as baseline | Speed hurts recall in published work, Tennibot names the trade-off but gives no data | Detection flat across our speed range: A is weak, rethink |
| SP2 | **D**, new courts | Needs real courts | Under-trained surfaces show no drop |
| SP2 | **F**, collect-to-label | Needs the break-beam pickup | Under about 20 false positives per session: add distractors |

SP1 test (decided 2026-11-10): indoor lab, about 10 balls per layout, layouts
reused. Four modes: fixed slow, fixed fast, adaptive (slow down when a ball is near
or confidence is low), blind sweep. "Reached" = robot stops with the ball centred
within about 10 cm of the bumper, marked on video, backed by the last-frame box.
Metrics: balls reached per minute, balls missed. A holds if adaptive beats fixed
fast on both. The speed test runs on the real robot.

Extra experiment if C2 wins: same disc picker, blind vs vision-guided. Not found
in prior work.

### A. Speed from what the camera sees

Claim: fixed-slow vs fixed-fast vs adaptive speed, scored on balls per minute
and balls missed, across ball densities, on a Pi + Hailo-8.

Evidence (Coleman et al. 2023, weeding camera pointing down, colour-threshold
detector). Recall % by speed:

| Camera | 5 | 10 | 15 | 20 | 30 km/h |
|---|---|---|---|---|---|
| ARD, global shutter | 95.7 | 88.3 | 91.4 | 84.6 | 85.7 |
| HQ2, Pi HQ short exposure | 74.8 | 67.1 | 60.5 | 55.4 | 50.5 |
| HQ1, Pi HQ default | 56.8 | 48.9 | 45.9 | 39.3 | 31.1 |
| V2, Pi v2 | 45.7 | 36.8 | 32.9 | 29.8 | 26.0 |

- Recall already falls at 5 km/h (1.4 m/s), faster than our robot. Rolling
  shutter loses 0.6 to 1.1 points per km/h. Precision stays 96 to 100%.
- Short exposure beat default by 18 to 20 points. A fixed short exposure may
  remove most blur, which would weaken A.
- Liu et al. 2021 (cited by Coleman, not read directly): deep learning on cheap
  webcams, recall -9% from 1 to 5 km/h, blur substantial above about 0.8 m/s.
  Inside our 0.3 to 1 m/s range.
- Tennibot drives about 0.4 to 1.0 m/s. Its patent gives no speed control, no
  camera details. Say "not described in the patent", not "Tennibot doesn't adapt".

Why our blur may be smaller: forward-tilted camera, solid bright ball, model
trained on video frames. Turning in place is the worst case and untested anywhere.

Reviewer answer to "Coleman already showed this": Coleman is open-loop and
reports recall only; we close the loop and report collection.

### D. Detection on a new court

Claim: does the detector hold up on unseen surfaces, light and distances at
robot camera height? Custom model vs COCO "sports ball". No benchmark split by
court surface found; a Hawk-Eye-style paper reports poor generalization. Risk:
reads as a dataset paper unless the robot uses the result.

### F. Collect-to-label

Claim: each pickup attempt labels its detection. Break-beam fires = confirmed
ball. Drove over with no hit = hard negative. Retrain between sessions, measure
false positives falling. Done for grasping arms (Pinto and Gupta, Grasp2Vec),
not found for a floor collector.

- Risk: a clean court gives too few false positives. Use cluttered fence areas
  or yellow distractors.
- Only accept a negative when the ball was centred in the intake path.
- Credit a hit only to the target detection within a short time window.

### B. Blind sweep (baseline only)

Same robot, same collector, lawnmower path with no vision. Shows how much
vision adds. Golf robots sweep blind; Chen and Dai 2017 compared a blind route
with phone steering (no CV, time only) and must be cited.

## Collector: C1 or C2

| | C1 driven roller + funnel arms | C2 disc picker |
|---|---|---|
| How | Motor roller grabs the ball above its centre, pushes it up a ramp into a rear bin | Flexible discs on one axle roll over balls, balls wedge between discs, fingers knock them into a hopper |
| Prototype | 2 to 3 days: PVC + foam + 12 V gear motor, plywood arms and ramp | 1 to 2 days: buy a hand-pushed ball mower, mount it, its hopper is the bin |
| Motors / firmware | 1 motor, new roller command | None |
| Precedent | Every vision-guided tennis robot found | Chen and Dai 2017 (tennis, blind), golf robots, ball mowers. Never with vision |
| Main risks | Jams, balls pinned on the fence | Down-force on a light robot, scrubbing on in-place turns, drag, may block the bottom of the camera view |
| Thesis fit | Best for A: camera sees the ball almost to the end | Wide swath makes aiming matter less; enables the blind vs vision experiment |

C1 starting numbers (FRC/FTC rules of thumb, not tennis-measured): contact 40 to
50 mm high, 5 to 10 mm compression, surface speed at least 2x drive speed,
funnel 30 to 45 degrees.

Bench test: real court, 20 balls per run, 3 runs each. Record picked rate,
balls pushed away, jams, turning behaviour, drive motor current, fence leftovers.

Decision: C2 picks up at least 90% and turns acceptably, choose C2. Otherwise C1.
Both work: A favours C1, the blind vs vision experiment favours C2.

Backups if both fail: C3 push funnel into a ramp basket (cheapest), C6 towed
wire-cage roller (buy this week).

## Return and unload (SP2, decided 2026-11-10)

Solved engineering, not novel. Tennibot's patent: camera sees a diamond target
on the ball machine (size gives distance, shape gives angle), then a flywheel
shoots the balls in. Ballbot and Do 2025: reverse the roller.

Our SP2 plan:

1. **Find the bin:** ArUco marker (about 15 to 20 cm square) on any bin,
   distance and bearing from `solvePnP`, new RETURN state. Line of sight needed;
   rotate to search if the marker is not in view.
2. **Dock:** front camera approaches to about 50 cm (marker pose is most accurate
   at about 0.35 to 1.25 m), turn 180 degrees on the wheel encoders, reverse slowly
   on odometry until a rear limit switch hits the bin. V-shaped guide rails on the
   bin absorb heading error (5 degrees over 50 cm is about 4.4 cm). Calibrate the
   wheel base (UMBmark) first.
3. **Unload:** sloped onboard bin floor, servo-latched rear gate, ramp into the
   bin. Works with C1 or C2.
4. **Test:** 20 docking tries from random poses about 1.5 m out. Pass at 18 of 20.
   If it fails, add a rear camera with a second marker.

Rejected: reverse roller (C1 only, slow), flywheel shoot-in (1 to 2 weeks, aim,
safety), rear camera as the first choice (about 1 week, second stream).
About 1 week for return, 2 to 5 days for unload.
Sources: Oh and Kim 2025 (Sensors, monocular ArUco docking),
arXiv 2312.16629 (marker pose range).

## Dropped

| Option | Reason |
|---|---|
| Thesis B as a claim (pickup order) | Well covered; kept only as the baseline |
| Thesis C, locate from basket marker + court lines | Navigation, weak fit, hardest to finish |
| Thesis E, keep away from players | Live play out of scope; safety risk |
| Thesis G, adaptive inference | 480 is already faster than 320 on the Hailo, so resolution is not the lever |
| Thesis H, ball memory | Engineering component, not a claim |
| Thesis I, sim-to-real | Real ball data is cheap, small payoff |
| C4 roller + lift | Heaviest, most complex |
| C5 pocket + sensor | Low capacity, needs precise aim |
| C7 brush | Wear, debris, bounce-out |
| C8 twin flywheels | Two motors, power, guard |
| C9 suction | No collector uses it |

## Numbers to beat

- Latifinavid and Azizi 2023: LiDAR map + one camera, 91% detected, 83% collected.
- Tennibot: no efficiency data published. Price differs by source ($2,245 sale,
  $3,500 list, $3,995 with ball machine).
- Ours so far, training only: mAP50 0.943, recall 0.937, 16.6 ms per frame on the
  Hailo-8, 2,970 images (53% empty), one data source, no precision figure yet
  (`docs/tennis-ball-experiment.md`).

## Next actions

SP1:

1. Board run this week: latency and detection on the Pi.
2. Speed test on the robot, indoor lab: four modes, straight and turning; auto vs
   fixed 2 to 5 ms exposure.
3. Verify before presenting: Chen and Dai full text (vision or not), Tennibot
   intake (roller vs flywheels) and price.

SP2: C2 down-force check, rough C1, bench C1 vs C2; then return, dock, unload.

## Team questions

- Who owns what? Vision Bthcorn, nav Cusson, firmware Teemy, phone page nobody yet.
- How much weight can the chassis carry (bin + collector)?
- Does SP1 need a measured result or only a demo? (Planned: measured, thesis A.)
- Hardware gaps from firmware (2026-11-09): TT motors about 0.6 m/s max
  (firmware cap 0.25), TB6612FNG 1.2 A per channel, Camera Module 3 rolling
  shutter, ToF stub only. Open; not on the slides.

## Must cite

Tennibot patent US 11,033,780 · Ballbot 2012 · Chen and Dai 2017 · Do 2025 ·
Coleman et al. 2023 · Latifinavid and Azizi 2023.

## Sources

Thesis A:
- Coleman et al. 2023: https://arxiv.org/pdf/2305.10311
- Tennibot patent US 11,033,780: https://patents.google.com/patent/US11033780B2/en
- Tennibot speed: https://www.holabirdsports.com/products/tennibot-tennis-ball-retrieval-system ; https://chic-pithivier-13b636.netlify.app/specs (unverified)

Thesis D:
- Hawk-Eye-style generalization: https://arxiv.org/pdf/2511.04126
- YOLO-Net small tennis objects: https://ideas.repec.org/a/plo/pone00/0335558.html

Thesis F:
- Pinto and Gupta: https://arxiv.org/pdf/1509.06825
- Suzuki et al. 2020: https://arxiv.org/pdf/2003.03717
- Look Around and Learn 2023: https://awesomepapers.io/robotics/papers/2302.03566

Collectors and prior robots:
- Ballbot 2012: https://rll.berkeley.edu/~ankush/papers/ballbot/ballbot.pdf
- Do 2025: https://www.jte.edu.vn/index.php/jte/article/view/1858
- Chen and Dai 2017: https://www.eurekaselect.com/node/152073
- UCF senior design: https://www.ece.ucf.edu/seniordesign/su2010fa2010/g02
- Tennis Buddy: https://z4ziad.github.io/assets/img/auto_robo/f25/tennis_buddy/tennisbuddy_144521_13716459_Final%20Presentation.pdf
- Tennibot intake, roller: https://www.wbrc.com/story/35710217/auburn-grad-creates-robot-that-can-help-you-pick-up-tennis-balls/
- Tennibot intake, flywheels: https://mobile.engineering.com/amp/16918.html
- Belrobotics Ballpicker: https://www.belrobotics.com/en/wp-json/wp/v2/tondeuse/1076
- Vermont roller mower: https://www.networldsports.co.uk/vermont-tennis-ball-roller-mower-hopper-85-ball-capacity.html
- Wire cage roller (C6): https://neewer.com/products/neewer-tb01s-tennis-ball-collector-roller-66605972
- Active intake guidance: https://gm0-ja.readthedocs.io/ja/latest/docs/common-mechanisms/active-intake/index.html
- Latifinavid and Azizi 2023: https://mdpi.com/1999-5903/15/2/84
- July research card: ~/research-tennis-ball-robot.md
