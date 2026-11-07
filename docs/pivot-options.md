# Tennis-ball pivot: thesis and collector options

Written 2026-11-07, to be discussed with the team before proposing to the professor.
Inputs: friend's "Tennis Ball Robot Concept" (2026-11-05), the July research card,
and web searches on 2026-11-07 and 2026-11-08. Exam scope was locked to the robot
plus a passive basket with a printed marker; the shortlist below proposes
dropping the separate basket (balls stay in a removable bin on the robot). The
bag that unfolds into a basket and keeping away from players during live play
are out of scope. A phone control page is a nice-to-have (changed 2026-11-07):
only after the exam deliverables work, and never on the thesis critical path.

## Shortlist (2026-11-08, pending team pick)

Direction: **build a Tennibot-class collector on low-cost edge hardware
(RPi 5 + Hailo-8) as the test platform, and measure what Tennibot never
publishes.** The robot is not the claim; the measurements are.

Pitch line:
> Commercial collectors like Tennibot use vision but publish no efficiency
> data. Tennibot's own patent says the robot should "navigate as quickly as
> possible while still able to accurately detect" balls, with no method or
> data. We build a Tennibot-class robot on low-cost edge hardware and measure
> when and how much perception helps: speed adapted to detections, robustness
> on new courts, against a blind-sweep baseline.

### Platform (copied on purpose, cite, never claim)

| Part | Choice | Feasibility | Support |
|---|---|---|---|
| Detection + approach | Onboard camera, nearest ball first | High, already built (mAP50 0.943, 16.6 ms on Hailo) | Tennibot patent US 11,033,780; Ballbot 2012; Do 2025 |
| Localization | No SLAM; wheel odometry | High | Tennibot uses a fixed visual target, not SLAM |
| Collector | **C1 driven roller + funnel** or **C2 disc picker**, decided by bench test | C1 high; C2 probable, blocked by down-force on a light robot | C1: every vision-guided tennis robot found. C2: Chen and Dai 2017 (tennis, blind route), golf robots, manual ball mowers |
| Ball storage | Removable bin on the robot, emptied by hand (proposed) | High, saves about 1.5 to 2 weeks | Tennibot ships a removable 80-ball bucket |
| Return + unload | Future work / SP2 | About 1 week for marker return, unload extra | Tennibot patent: camera target on the ball machine, flywheel shoots balls in. Ballbot / Do 2025: reverse roller. UCF: coloured base |
| Phone control | Nice-to-have, web page on the Pi | About 1 day once the robot runs | Tennibot app (zones, start/stop) |

### Thesis candidates, ranked

| Rank | Thesis | Feasibility | Supporting findings | Kill test |
|---|---|---|---|---|
| 1 | **A + D, B blind sweep as baseline** | Low to medium effort, high reuse | A: recall falls with speed (Coleman 2023, rolling-shutter Pi cameras lose about 0.6 to 1.1 points per km/h); Liu 2021 finds blur substantial above 3 km/h (about 0.8 m/s), inside our 0.3 to 1 m/s range; Tennibot runs at about 0.4 to 1.0 m/s and its patent names the trade-off without a method or data. D: no benchmark split by court surface found | Speed sweep after the board run: if recall stays flat 0.2 to 1.0 m/s (straight and turning, auto vs short exposure), A is weak, so fall back to rank 2 |
| 2 | **D + F** | Medium | F: self-labelling done for grasping arms (Pinto and Gupta, Grasp2Vec), not found for a floor collector. Break-beam needed anyway | Count false positives per session on a real court; if under about 20, add distractors or F has no curve |
| 3 | **A + F** | Medium | Both use only the court and the break-beam | Same kill tests as A and F |
| Extra experiment (if C2) | Same disc picker, blind vs vision-guided | Medium, needs a ball mower mounted | Disc picker + vision not found (English sources). Chen and Dai 2017 is the nearest: blind route vs phone steering, no CV, time only | C2 down-force test fails |

Must cite on the related-work slide: Tennibot patent US 11,033,780, Ballbot
2012, Chen and Dai 2017, Do 2025, Coleman 2023, Latifinavid and Azizi 2023.

### Risks that cut across all options

- Blur may be small at our speeds: forward-tilted camera, solid bright target,
  model trained on video frames. Only our own speed sweep answers it.
- Collector failures pollute thesis data. Log break-beam hits, jams and
  detection outcomes separately.
- Platform build (about 2 weeks) delays every experiment if it slips.

### Next actions

1. Board run this week (latency, detection on the Pi).
2. Speed sweep: 0.2, 0.4, 0.6, 0.8, 1.0 m/s; straight and turning; auto vs
   fixed 2 to 5 ms exposure; record recall. Check the camera's shutter type.
3. Buy a hand-pushed ball mower; push it on the court with weight on it to
   answer C2 down-force in an hour.
4. Rough C1 prototype (PVC + foam + DC gear motor), then bench C1 vs C2:
   20 balls, 3 runs each.
5. Verify before slides: Chen and Dai full text (vision or not), Tennibot
   intake (roller vs flywheels) and current price.

## Baseline everyone compares against

- Latifinavid and Azizi 2023 used a LiDAR map plus one camera. They detected 91%
  of balls and collected 83%. https://mdpi.com/1999-5903/15/2/84
- Commercial products: Tennibot (sources differ: $2,245 sale vs $3,500 list for
  the Rover, $3,995 bundled with the ball machine) and Vive Tennis. Neither
  publishes how efficiently it collects. We cannot claim to be first.
- Our numbers so far come from training only: test mAP50 0.943, recall 0.937,
  16.6 ms per frame on the Hailo-8, trained on 2,970 images, 53% of them with no
  ball (`docs/tennis-ball-experiment.md`). There is no precision figure yet, and
  all data comes from one source. The board run on the Pi is still pending.

## Part 1. Thesis options (OPEN-2)

| | Claim | Fit for a CV/edge-AI professor | Prior art | Effort | Main risk |
|---|---|---|---|---|---|
| A | The robot sets its speed from what the camera sees (v3 FR-4 kept) | Strong | Blur getting worse with speed is published; closing the loop from detection to speed on a collector: none found | Low. FR-4 and the PRD numbering carry over | Effect may be small on a sparse court |
| B | Pickup order vs ball density, with a blind sweep as the baseline | Medium (mostly navigation) | Greedy vs ant-colony, nearest-neighbour about -66% distance, K-means++. Golf shows blind wins at high density, but only by what sells | Low to medium. Can start in the simulator now | The "which order" part is already well covered |
| C | Locate the robot from the basket marker plus court lines (friend idea 1) | Weak (navigation) | Ball-Bot particle filter (court symmetry confuses it), UC Berkeley 2012, UiTM fixed camera | High | Hardest to finish |
| D | Does detection still work on a new court? Surfaces, lighting, distance, held-out courts, custom model vs COCO "sports ball" | Strong (pure CV) | No benchmark split by court surface found. Hawk-Eye-style paper reports poor generalization. YOLO-Net uses broadcast-camera views | Medium. Data collection on court, which we can access | Reads as a dataset paper unless the robot uses it |
| E | Keep away from players during play (friend idea 5) | Medium | Claimed but not measured: Tennibot advertises vision-based people avoidance, patent US 11,033,780 claims people detection, UiTM 2015 avoided players with a fixed court camera, Berkeley 2012 stayed off court during play, HKU FYP24029 targets live matches. Social robot navigation is a large field with its own metrics. Open part: a published, measured evaluation using an onboard camera during live play | High | Safety. Scoped out of the exam build |

### Option A deep-dive: has anyone tested adaptive speed? (searched 2026-11-07)

The pieces exist, mostly in weeding robots. Closing the loop from detections to
drive speed on a ball collector, scored as balls per minute, did not turn up.
That is a search result, not a full literature review.

| Layer | Done by | Finding |
|---|---|---|
| Recall vs fixed speed | Coleman et al. 2023, OpenWeedLocator, 5-30 km/h | All cameras lost recall as speed rose. Pi HQ1 / V2 (rolling shutter) fell to 31.1% / 26.0% at 30 km/h; a global-shutter camera kept 85.7%. Precision stayed near perfect |
| Confidence vs speed | BUAA 2025 | Fit of YOLOv5 confidence against platform speed; deblurring helped |
| Speed ceiling from latency | Railway weeding patent US 11,085,156 | Camera-to-actuator distance / (inference + actuation time) > speed. Same shape as our PRD App B.2 speed budget |
| Speed from target density | Carbon Robotics LaserWeeder (commercial) | Slows as weed density rises, up to 3.5 km/h. No published evaluation |
| Speed from detection confidence | Neuro-fuzzy preprint (Research Square); warehouse fuzzy controller (PMC12031456) | Slow down for obstacles. Safety, not collection |
| Ball collectors | Tennis Buddy, review papers | Note that YOLO degrades while moving; none report a speed sweep |

What would be new for us: fixed-slow vs fixed-fast vs adaptive, scored on balls
per minute and missed balls, across seeded ball densities, on a Pi + Hailo-8.
Expect a reviewer to say "OWL already showed recall drops with speed". The
answer is that OWL is open-loop and reports recall only; ours closes the loop
and reports collection. Camera shutter type (Pi rolling shutter vs global
shutter) is a cheap extra variable that the OWL result says matters.

#### Speed evidence detail (added 2026-11-08)

Coleman et al. 2023 (downward weeding camera, colour-threshold detector, not
deep learning). Recall % by speed:

| Camera | 5 | 10 | 15 | 20 | 30 km/h |
|---|---|---|---|---|---|
| ARD, global shutter | 95.7 | 88.3 | 91.4 | 84.6 | 85.7 |
| HQ2, Pi HQ tuned exposure | 74.8 | 67.1 | 60.5 | 55.4 | 50.5 |
| HQ1, Pi HQ default | 56.8 | 48.9 | 45.9 | 39.3 | 31.1 |
| V2, Pi v2 | 45.7 | 36.8 | 32.9 | 29.8 | 26.0 |

- No onset point: recall already falls at 5 km/h (1.4 m/s), the slowest speed
  tested, roughly linearly. Rolling shutter loses about 0.6 to 1.1 points per
  km/h; global shutter about 0.2 to 0.5, not significant.
- Precision stays 96 to 100% at all speeds: speed causes misses, not false alarms.
- Thin targets (oats) hurt more than broad leaves (radish). A ball is the easy case.
- Shorter exposure (HQ2) beat default (HQ1) by 18 to 20 points at every speed.
  Fixing a short exposure may remove most blur, which would weaken A.

Lower speeds, cited by Coleman (not read directly):
- Liu et al. 2021: deep learning (AlexNet, GoogLeNet, VGG-16), cheap webcams,
  recall -9% from 1 to 5 km/h; blur substantial above 3 km/h (about 0.8 m/s);
  trained on stills.
- Steward et al. 2002: 96% at 3.2 to 3.9 km/h to 86% at 11 to 14 km/h.

Tennibot:
- Speed about 1.4 mph (0.63 m/s, Kickstarter specs, Holabird); an unverified
  newer spec page says 0.4 to 1.0 m/s max.
- Patent: motors should let the robot "navigate as quickly as possible while
  still able to accurately detect and move towards tennis balls". No slowing
  down described; intake roller at a "predetermined rotational speed"; no
  camera, shutter or frame-rate details. Shipped firmware may differ.

Why our blur may be smaller: forward-tilted camera (distant balls move slowly in
the image), solid high-contrast target, training on video frames. Turning in
place is the worst case and none of these studies tested it.

Sources:
- Coleman et al. 2023: https://arxiv.org/pdf/2305.10311
- Tennibot specs: https://www.holabirdsports.com/products/tennibot-tennis-ball-retrieval-system ; https://chic-pithivier-13b636.netlify.app/specs (unverified)
- Railway weeding patent: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11085156
- LaserWeeder: https://futurefarming.com/crop-solutions/weed-pest-control/weeding-with-a-laser
- Neuro-fuzzy confidence-gated speed: https://www.researchsquare.com/article/rs-10929168/v1.pdf
- Warehouse fuzzy speed: https://pmc.ncbi.nlm.nih.gov/articles/PMC12031456/

### More thesis options (added 2026-11-07, second research pass)

| | Claim | Fit for a CV/edge-AI professor | Prior art | Effort | Main risk |
|---|---|---|---|---|---|
| F | Collect-to-label: every pickup attempt labels the detection that caused it. A hit (break-beam fires) confirms the ball; a drive-over with no hit is a mined hard negative. Retrain between sessions and measure false positives falling | Strong | Done for grasping arms (Pinto and Gupta hard negatives, Grasp2Vec, Suzuki et al. 2020) and embodied exploration (Look Around and Learn 2023). Not found for a floor-collecting robot's detector | Medium. Needs the break-beam, which every collector wants anyway | Too few false positives on a clean court to show a curve; test indoors or on cluttered fences too |
| G | Adaptive inference on the edge: run a cheaper model or skip frames while searching, full model while approaching; measure energy and latency per collected ball | Strong | Model/resolution switching on edge boards exists (RAMS 2026 on Jetson, ApproxDet, AdaCon, two-pass resolution cascade). Not measured against a robot task metric | Low. We already have 320 and 480 builds | Our own numbers show 480 at 16.6 ms vs 320 at 24.4 ms on the Hailo, so smaller input is not cheaper there. The lever would be frame skipping or duty cycling, not resolution |
| H | Ball memory: keep every seen ball in court coordinates while the camera moves; measure count error and re-detection (friend idea 3) | Medium | General multi-object tracking is mature; a review notes ball-collector error rises with ball count | Medium | Reads as an engineering component, not a claim |
| I | Sim-to-real: train on rendered courts from the harness simulator, test on real courts | Medium | Domain randomization (Tobin 2017); Horvath et al. 2023 T-RO got 86% mAP50 zero-shot on industrial parts | Medium | A yellow ball is easy enough that real data is cheap, so the payoff is small |

Sub-variable worth folding into A or D: camera shutter. Coleman et al. 2023 found
Pi rolling-shutter cameras lost far more recall at speed than a global-shutter one.

Sources (second pass):
- Pinto and Gupta, hard negatives from grasping: https://arxiv.org/pdf/1509.06825
- Suzuki et al. 2020, outcome-weighted self-supervision: https://arxiv.org/pdf/2003.03717
- Google, self-supervisory signals for robotic detection: https://research.google/pubs/self-supervisory-signals-for-robotic-object-discovery-and-detection/
- Look Around and Learn 2023: https://awesomepapers.io/robotics/papers/2302.03566
- RAMS 2026, model switching: https://arxiv.org/pdf/2606.14716
- ApproxDet: https://arxiv.org/pdf/2010.10754
- AdaCon: https://arxiv.org/pdf/2108.06850
- Two-pass resolution cascade: https://arxiv.org/pdf/2509.07928v2
- Horvath et al. 2023 sim2real detection: https://arxiv.org/pdf/2208.04171v1

How the friend's ideas map:

- Idea 0 (collect, confirm, unload) is needed by every option.
- Idea 2 is option B.
- Idea 3 (ball memory) supports B.
- Idea 4 (multi-ball passes) is one of B's pickup orders.
- Idea 1 is option C.
- Idea 5 is option E.
- Idea 6 (catching rolling balls) is a stretch goal.

Combinations worth discussing:

1. **A + blind-sweep baseline from B + D as the held-out court test set.**
   Keeps the existing thesis, is strongest on CV, and has the most reuse.
   (Claude's recommendation.)
2. **B + D.** A measured collection result plus a CV result. Drops adaptive speed.
3. **D only, pure CV.** Collection becomes the demo.
4. **The friend's split, C + B.** Mostly navigation. Weakest fit for this professor.

Questions to settle with the team:

- Who owns which part? Vision is Bthcorn, nav is Cusson, firmware is Teemy.
- Which option can show a result in SP1, and which only in SP2?
- Does the claim need the real court, or can the simulator carry it?

## Part 2. Collector options (OPEN-1)

| | Mechanism | Motors | Unload into basket | Swath | Pros | Cons |
|---|---|---|---|---|---|---|
| C1 | Front roller plus funnel arms (Tennibot, US 11,033,780; friend's pick) | 1 | Run the roller backwards, untested | Width of the arms | Forgives aiming, picks up without stopping, camera sees the ball until it is collected. FRC/FTC guides say powered beats passive | Can jam or drop balls once inside. New firmware command. A ball pinned against the fence needs an angled approach |
| C2 | Golf-range disc picker: flexible discs with a gap just under 67 mm | 0 (rolls along the ground) | Fingers push balls out into a rear bin; basket transfer by hand or tipping | Wide | No motor, wide strip, suits a blind sweep (B) | Heavy, needs downward pressure on a hard court, no aiming benefit |
| C3 | Push funnel, balls herded into a basket with a low ramp | 0 | Drive up the ramp | Width of the funnel | Cheapest. Solves the friend's "basket height" question | Balls escape on turns. Carries only a few balls |
| C4 | Roller plus a lift (elevator or lead screw) into a raised basket | 2 | Lift to server height | Width of the arms | Balls end up within the server's reach | Heaviest, most complex, slowest to build |
| C5 | Blade or tube pocket with a proximity sensor (US 11,826,616) | 0 or 1 | Small pocket, frequent trips | Narrow | Built-in pickup confirmation | Low capacity, needs precise aiming |

More collector options (second research pass):

| | Mechanism | Motors | Unload into basket | Swath | Pros | Cons |
|---|---|---|---|---|---|---|
| C6 | Towed wire-cage roller: an off-the-shelf tennis ball roller (about 40 balls) pulled behind or pushed ahead of the robot | 0 | The cage is the basket; swap or empty it | Cage width | Cheapest real mechanism, can be bought this week. Bars spaced just under a ball width snap balls in | Sellers warn it fails on very smooth floors. Robot drives over the ball, so the camera loses it early. Turning with a tow is awkward |
| C7 | Counter-rotating brush sweeping into a low hopper | 1 | Hopper at floor level, tip or ramp | Brush width | Tolerant of misalignment, gentle on balls | Brush bristles wear, collects debris too, balls bounce out at speed |
| C8 | Twin flywheels that fling the ball up into a rear bin (Tennibot's actual intake per New Atlas) | 2 | Rear bin, raised | Arm width | Lifts balls high enough for a raised bin | Two motors, power draw, needs a guard |
| C9 | Suction | 1 (blower) | Bin | Nozzle | None found in research | 58 g ball needs strong airflow; loud and power-hungry. No evidence any collector uses it. Listed only to rule it out |

Sources (collectors, second pass):
- Wire cage roller listing (40 balls, surface limits): https://neewer.com/products/neewer-tb01s-tennis-ball-collector-roller-66605972
- Tennis ball retriever and storage unit patent: https://patents.google.com/patent/US6412839
- Ball pickers compared (tube, hopper, basket): https://sports.lazada.com.ph/tennis-ball-pickers-tube-vs-hopper-vs-basket-for-practice-ph/

### Disc roller (C2) with vision guidance: does it exist? (searched 2026-11-07)

Not found. Disc and cage pickers appear only on blind or human-steered
machines. Every vision-guided tennis robot found uses a driven intake.

| System | Pickup | Vision-guided |
|---|---|---|
| Tennibot (patent + press) | Driven intake; sources disagree: roller (patent, engineer quote on WBRC) vs twin flywheels (Engineering.com). Not discs | Yes, onboard camera, nearest ball first |
| Berkeley Ballbot 2012 | Two belt-driven rollers, 4% error | Yes, camera + court-line localization |
| Do 2025, JTE (HCMUTE) | Two driven rollers, 3% error; text closely follows Ballbot | Yes, RPi camera, P-control on ball x |
| UCF senior design 2010 | Motor-driven paddle roller, on only when a ball is close | Yes, colour tracking |
| Tennis Buddy 2025 | Motor-driven roller | Yes, YOLOv8 + RealSense |
| Cabuk 2019, IEEE | Rotating shaft, own motor | Yes, RPi3 OpenCV |
| Chen and Dai 2017 | Spring-loaded disc pairs on one axle, multi-channel | No vision in abstract: preprogrammed route or phone control. 30 balls on a half court: auto 14 to 15 min, phone 4 to 15 min. Full text unverified (paywalled) |
| Belrobotics / Echo (golf) | Disc roller | No, RTK-GPS lane sweep |
| Manual ball mowers (Vermont, Multiroller) | Disc or wire cage | No, pushed by hand |

Why the gap probably exists: discs are wide and need no aiming, so camera
builders spend the motor on a driven intake instead. Discs also need down-force
that a light robot may not supply.

Use for thesis A, not a thesis by itself: run the same disc picker blind and
vision-guided. With the collector held fixed, the question becomes "does vision
still pay once the swath is wide?" Chen and Dai 2017 is the nearest prior
comparison (blind route vs human steering, no CV, time only) and must be cited.

Limits: English sources only. CN utility patents and Taobao/1688 products not
searched. MDPI 2023 full text blocked (403).

Sources (C2 check):
- Chen and Dai 2017: https://www.eurekaselect.com/node/152073
- Ballbot 2012: https://rll.berkeley.edu/~ankush/papers/ballbot/ballbot.pdf
- Do 2025: https://www.jte.edu.vn/index.php/jte/article/view/1858
- UCF senior design: https://www.ece.ucf.edu/seniordesign/su2010fa2010/g02
- Cabuk 2019: https://ieeexplore.ieee.org/document/8751917/
- Zhao et al. 2017, ECMR (roller + vision, no numbers): https://pure.bit.edu.cn/en/publications/introduction-and-initial-exploration-to-an-automatic-tennis-ball-/
- Tennibot intake, roller quote: https://www.wbrc.com/story/35710217/auburn-grad-creates-robot-that-can-help-you-pick-up-tennis-balls/
- Tennibot intake, flywheels: https://mobile.engineering.com/amp/16918.html
- Belrobotics Ballpicker: https://www.belrobotics.com/en/wp-json/wp/v2/tondeuse/1076
- Vermont roller mower: https://www.networldsports.co.uk/vermont-tennis-ball-roller-mower-hopper-85-ball-capacity.html
- Tennis ball pick-up machine patent (1960s): https://patents.google.com/patent/US3485398A/en

### Return to basket and unload: prior art (searched 2026-11-08)

Solved engineering, not novel. No published success rate for return or unload found.

| System | Finds the bin by | Unloads by |
|---|---|---|
| Tennibot patent US 11,033,780 | Onboard camera sees a diamond target hung on the ball machine; apparent size gives distance, corner spacing gives angle | No docking: inside a set zone, a flywheel shoots the balls into the machine, speed from target size. Then resumes search |
| Tennibot Rover + Partner V2 (2026) | Not published | Marketed as a "self-sustaining training loop", mechanism not described |
| Ballbot 2012, Do 2025 | Not stated | Reverse one roller, balls roll out onto the floor |
| UCF 2010 | Colour tracking on a distinctly coloured base | Returns to base, rear cage |
| Golf robots | RTK-GPS | Auto unload at a pit |

Our plan if built (SP2): ArUco marker (DICT_4X4_50, about 20 cm, one per side,
mounted low), one-time checkerboard calibration, solvePnP for distance and
bearing, new RETURN state (odometry to stored basket pose, then marker visual
servo, stop about 30 cm). Estimated range about 10 m for a 20 cm marker. About
1 week; unload adds 2 to 5 days (reverse roller into a floor ramp basket, or a
servo tipping bin).

Sources (return + unload):
- Tennibot Partner V2 launch: https://www.massrobotics.org/tennibot-launches-partner-v2-its-latest-robotic-tennis-ball-machine
- https://roboticsandautomationnews.com/2026/04/08/tennibot-launches-ai-powered-tennis-playing-machine-with-adaptive-training-features/100404

### C1 vs C2 feasibility (2026-11-08)

- C1: feasible, high confidence. Rough prototype 2 to 3 days (PVC + foam + 12 V
  gear motor, plywood arms and ramp). Needs a motor channel and a firmware
  command. Starting numbers (FRC/FTC rules of thumb, not tennis-measured): roller
  contact 40 to 50 mm high, 5 to 10 mm compression, surface speed at least 2x
  drive speed, funnel 30 to 45 degrees.
- C2: probably feasible. Mount a bought hand-pushed ball mower; its hopper is
  the removable bin. 1 to 2 days, no motor. Risks: down-force on a light robot
  (deciding test), scrubbing on in-place turns (hinge it or turn wide), drag on
  drive motors, roller blocking the bottom of the camera view, weaker thesis A
  benefit.
- Decision rule: C2 picks up at least 90% and turns acceptably, choose C2;
  otherwise C1. Both work: A favours C1, the blind vs vision experiment favours
  C2. C3 and C6 become backups.

Every option needs pickup confirmation: a break-beam sensor in the intake,
or the camera seeing the ball disappear.

Decide by measuring, not arguing. Build rough prototypes of C1 and C3 (plus C2
if a disc picker can be borrowed). On the real court, record:

- 20 balls per run, 3 runs each
- picked rate, jams, average time per ball, and leftovers along the fence

Questions to settle with the team:

- Does the basket sit on the floor (C1, C2, C3) or at the server's hand (C4)?
- How much weight can the chassis carry?
- What can Teemy add to the firmware in SP1?

## Sources

- Tennibot patent US 11,033,780: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11033780
- Ball retrieval patent US 11,826,616: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11826616
- Latifinavid and Azizi 2023: https://mdpi.com/1999-5903/15/2/84
- Gao et al., ant colony vs greedy: https://openaccess.library.uitm.edu.my/find/Record/doaj-art-1a24b4022f4045efb3bf46540cd82f08
- Nearest-neighbour path planning, table tennis: https://repository.telkomuniversity.ac.id/pustaka/files/166091/abstract/implementasi-path-planning-pada-robot-pemungut-bola-tenis-meja.pdf
- Ball-Bot, court-line particle filter: https://www.scribd.com/document/539536260/Ball-Bot
- UiTM, fixed camera on court: https://ir.uitm.edu.my/62981/1/62981.pdf
- Blur vs speed: https://research.buaa.edu.cn/en/publications/research-on-the-influence-of-camera-velocity-on-image-blur-and-a-/
- LOVON, blur filtering: https://arxiv.org/pdf/2507.06747
- Hornung 2010, speed vs localization: https://www.hrl.uni-bonn.de/papers/hornung10ar.pdf
- Hawk-Eye-style generalization: https://arxiv.org/pdf/2511.04126
- YOLO-Net small tennis objects: https://ideas.repec.org/a/plo/pone00/0335558.html
- Tennis Buddy: https://z4ziad.github.io/assets/img/auto_robo/f25/tennis_buddy/tennisbuddy_144521_13716459_Final%20Presentation.pdf
- HKU Scavenger: https://innoacademy.engg.hku.hk/scavenger01/
- Golf range picker: https://golf.com/news/features/how-it-works-range-ball-picker/ ; https://patents.google.com/patent/US5087165
- Retriever mechanism study: https://www.researchgate.net/publication/343082338_DEVELOPMENT_OF_AN_AUTONOMOUS_TENNIS_BALL_RETRIEVER_ROBOT
- Active intake guidance: https://gm0-ja.readthedocs.io/ja/latest/docs/common-mechanisms/active-intake/index.html ; https://www.chiefdelphi.com/t/optimal-funnel-design/505466
- RDK X3 collector, lead screw: https://www.allpcb.com/allelectrohub/rdk-x3-tennis-ball-collector-robot
- July research card: ~/research-tennis-ball-robot.md
