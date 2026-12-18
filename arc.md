Your RTX 5070 gives us enough computing power to conduct some genuinely interesting research in this area. Assuming you have the desktop version, you have 12 GB of GDDR7 VRAM available. That is sufficient for training specialized neural networks, fine-tuning compact vision models and experimenting with multi-agent trajectory prediction. NVIDIA

What you're describing is essentially a real-time football world model capable of continuously observing a game, maintaining individual player identities, understanding tactical relationships and forecasting future events.

NFL football is an excellent experimental environment for the three capabilities we've been discussing.
- Precise geometric reasoning — formations, spacing, leverage, passing windows and running lanes.
- Identical object tracking — 22 similarly dressed players constantly crossing and obstructing each other.
- High-speed motion tracking — acceleration, route changes, ball trajectories and collisions.
- Persistent visual attention — maintaining awareness throughout an entire play, drive and game.
I would build this using several specialized models working together.
1. The model stack I would recommend
Function	Recommended model	Why
Player detection	YOLO11s	Fast, trainable and manageable on your GPU
Football detection	Specialized YOLO11s	Dedicated small-object detection
Player tracking	BoT-SORT	Camera-motion compensation and identity association
Object segmentation	SAM 2.1 Tiny	Video segmentation and annotation assistance
Player identification	OSNet	Visual re-identification
Jersey recognition	PaddleOCR + custom classifier	Additional identity evidence
Body positioning	YOLO11 Pose	Joint and body orientation estimation
Field reconstruction	Keypoint detection + homography	Real-world field coordinates
Motion estimation	Kalman filters + optical flow	Continuous trajectory estimation
Visual action recognition	X3D-S	Computationally efficient video understanding
Player interaction	Graph Attention Network	Relationships between players
Play prediction	Spatiotemporal Transformer	Joint player movement and temporal reasoning
Game memory	GRU or temporal Transformer	Persistent game-level context
Statistical prediction	XGBoost or LightGBM	Strong structured-data baseline
Strategic reasoning	Frontier LLM	Interpretation and higher-level analysis
Some of these would be alternative experimental components. I wouldn't load every model into VRAM simultaneously.
2. The overall architecture
#chatgpt-mermaid-_r_fvn_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;fill:rgb(255, 255, 255);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_fvn_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fvn_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fvn_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_fvn_ .error-text{fill:rgb(255, 255, 255);stroke:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_fvn_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_fvn_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_fvn_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_fvn_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_fvn_ .marker{fill:rgba(255, 255, 255, 0.4980392156862745);stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fvn_ .marker.cross{stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fvn_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;}#chatgpt-mermaid-_r_fvn_ p{margin:0;}#chatgpt-mermaid-_r_fvn_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .cluster-label text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .cluster-label span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_fvn_ .label text,#chatgpt-mermaid-_r_fvn_ span{fill:rgb(255, 255, 255);color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .node rect,#chatgpt-mermaid-_r_fvn_ .node circle,#chatgpt-mermaid-_r_fvn_ .node ellipse,#chatgpt-mermaid-_r_fvn_ .node polygon,#chatgpt-mermaid-_r_fvn_ .node path{fill:rgb(26, 40, 61);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .rough-node .label text,#chatgpt-mermaid-_r_fvn_ .node .label text,#chatgpt-mermaid-_r_fvn_ .image-shape .label,#chatgpt-mermaid-_r_fvn_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_fvn_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .rough-node .label,#chatgpt-mermaid-_r_fvn_ .node .label,#chatgpt-mermaid-_r_fvn_ .image-shape .label,#chatgpt-mermaid-_r_fvn_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_fvn_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_fvn_ .root .anchor path{fill:rgba(255, 255, 255, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fvn_ .arrowheadPath{fill:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fvn_ .edgePath .path{stroke:rgba(255, 255, 255, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .flowchart-link{stroke:rgba(255, 255, 255, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_fvn_ .edgeLabel{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fvn_ .edgeLabel p{background-color:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fvn_ .edgeLabel rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fvn_ .labelBkg{background-color:rgba(24, 24, 24, 0.5);}#chatgpt-mermaid-_r_fvn_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(255, 255, 255, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .cluster text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ .cluster span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(255, 255, 255, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_fvn_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fvn_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_fvn_ .icon-shape,#chatgpt-mermaid-_r_fvn_ .image-shape{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fvn_ .icon-shape p,#chatgpt-mermaid-_r_fvn_ .image-shape p{background-color:rgba(24, 24, 24, 1);padding:2px;}#chatgpt-mermaid-_r_fvn_ .icon-shape .label rect,#chatgpt-mermaid-_r_fvn_ .image-shape .label rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fvn_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_fvn_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_fvn_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_fvn_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_fvn_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_fvn_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_fvn_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_fvn_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fvn_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_fvn_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fvn_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fvn_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fvn_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_fvn_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_fvn_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .node rect,#chatgpt-mermaid-_r_fvn_ .node circle,#chatgpt-mermaid-_r_fvn_ .node ellipse,#chatgpt-mermaid-_r_fvn_ .node polygon,#chatgpt-mermaid-_r_fvn_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_fvn_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_fvn_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_fvn_ .edgePaths .flowchart-link{stroke:rgba(255, 255, 255, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_fvn_ .marker{fill:rgba(255, 255, 255, 0.498);stroke:rgba(255, 255, 255, 0.498);}#chatgpt-mermaid-_r_fvn_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}NFL Game FootageContinuous Video CapturePlayer DetectionFootball DetectionField ReconstructionPersistent Player TrackingBall TrajectoryField Coordinate SystemLive Football World ModelSpatial Graph NetworkTemporal TransformerPersistent Game MemoryPrediction EngineHistorical NFL StatisticsPlay PredictionsDrive PredictionsGame Predictions
The most important component of this architecture is the live football world model.

Everything else either contributes information to it or reasons from it.
3. Persistent visual attention
You are absolutely right that persistent attention would be important here.

However, I would implement persistence at multiple timescales.
Memory layer	Duration	Information
Sensory memory	0–5 seconds	Raw frames and visual changes
Motion memory	5–15 seconds	Player trajectories and acceleration
Play memory	Entire play	Assignments, routes and interactions
Drive memory	Entire possession	Tactical tendencies and adjustments
Game memory	Entire game	Repeated patterns and strategic changes
Historical memory	Multiple seasons	Team, player and coaching tendencies
Each player would have an evolving state.
{
  "player_id": "offense_17",
  "position": "WR",
  "field_coordinates": [34.2, 18.7],
  "velocity": [7.4, -1.2],
  "acceleration": [1.3, 0.2],
  "orientation": 42,
  "nearest_defender": "defense_24",
  "separation_yards": 2.8,
  "visibility": 0.96,
  "identity_confidence": 0.94,
  "route_probabilities": {
    "slant": 0.12,
    "go": 0.63,
    "post": 0.25
  }
}
These are illustrative values.

Even when a player disappears from the camera, the system maintains an estimated state with increasing uncertainty until the player becomes visible again.

That gives us object permanence and persistent attention without requiring a frontier model to process every video frame.
4. The first challenge — reconstructing the football field
This is where I would begin applying our geometric reasoning research.

A broadcast camera continuously pans, rotates and zooms. Consequently, pixel coordinates alone are unreliable indicators of player movement.

We need to transform the video into a stable, top-down representation of the football field.
Detect field landmarks
Train a model to recognize:
- Yard lines
- Hash marks
- Sidelines
- End zones
- Field numbers
- Goal lines
- Line intersections
Then use a perspective transformation called a homography.
\[
\begin{bmatrix}
x'\\y'\\w'
\end{bmatrix}
=
H
\begin{bmatrix}
x\\y\\1
\end{bmatrix}
\]
This allows us to transform image coordinates into estimated field coordinates.
import cv2import numpy as npdef calibrate_field(image_points, field_points):    H, mask = cv2.findHomography(        np.asarray(image_points, dtype=np.float32),        np.asarray(field_points, dtype=np.float32),        cv2.RANSAC,        0.5    )    return Hdef project_player(x, y, H):    point = np.array(        [[[x, y]]],        dtype=np.float32    )    result = cv2.perspectiveTransform(point, H)    return result[0, 0]
For players, we would generally project their estimated foot positions because the transformation assumes points lie on the field surface.

An airborne football requires separate three-dimensional trajectory estimation.

Once calibrated, the system could calculate:
- Receiver separation in yards.
- Defensive spacing.
- Quarterback pocket dimensions.
- Player speed.
- Closing velocity.
- Time until potential contact.
- Open running lanes.
- Passing-window geometry.
- Defensive coverage density.
This is significantly more useful for prediction than raw screen coordinates.
5. The second challenge — player identity
I would initially use YOLO11 + BoT-SORT.

BoT-SORT supports camera-motion compensation and optional visual re-identification, both useful for moving-camera environments. Ultralytics

But football requires more identity information than a conventional tracker typically provides.

I would add a custom identity association system.
Identity evidence
Evidence	Purpose
Jersey number	Direct identity evidence
Uniform color	Team classification
Helmet appearance	Visual association
Body dimensions	Additional identification
Previous position	Spatial continuity
Velocity	Trajectory continuity
Formation position	Tactical context
Roster information	Candidate restriction
Assignment history	Behavioral context
A proposed association cost could look like:
\[
C =
w_1D_{position}
+w_2D_{velocity}
+w_3D_{appearance}
+w_4D_{jersey}
+w_5D_{context}
\]
We would normalize these measurements and learn or validate their weights against labeled footage.
Handling collisions
When several players converge during a tackle, the system should preserve competing identity hypotheses.

Upon separation, it could use jersey recognition, trajectory history and appearance to resolve the identities.

This is an excellent application for the multiple-hypothesis tracking system we discussed earlier.
6. The most important predictive model — a spatiotemporal Transformer
If I had to select one neural architecture to become the core of this research, it would be a factorized spatiotemporal Transformer with player-centric attention.

Football is fundamentally a multi-agent prediction problem.

Every player's future movement is influenced by other players.

A wide receiver changes direction because of a defender's positioning. A quarterback adjusts because of pressure. A linebacker reacts to the running back.

The model needs to understand both individual trajectories and relationships.
Spatial attention
At a given instant, the model evaluates interactions between players.
#chatgpt-mermaid-_r_fv5_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;fill:rgb(255, 255, 255);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_fv5_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fv5_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fv5_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_fv5_ .error-text{fill:rgb(255, 255, 255);stroke:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_fv5_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_fv5_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_fv5_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_fv5_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_fv5_ .marker{fill:rgba(255, 255, 255, 0.4980392156862745);stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fv5_ .marker.cross{stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fv5_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;}#chatgpt-mermaid-_r_fv5_ p{margin:0;}#chatgpt-mermaid-_r_fv5_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .cluster-label text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .cluster-label span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_fv5_ .label text,#chatgpt-mermaid-_r_fv5_ span{fill:rgb(255, 255, 255);color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .node rect,#chatgpt-mermaid-_r_fv5_ .node circle,#chatgpt-mermaid-_r_fv5_ .node ellipse,#chatgpt-mermaid-_r_fv5_ .node polygon,#chatgpt-mermaid-_r_fv5_ .node path{fill:rgb(26, 40, 61);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .rough-node .label text,#chatgpt-mermaid-_r_fv5_ .node .label text,#chatgpt-mermaid-_r_fv5_ .image-shape .label,#chatgpt-mermaid-_r_fv5_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_fv5_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .rough-node .label,#chatgpt-mermaid-_r_fv5_ .node .label,#chatgpt-mermaid-_r_fv5_ .image-shape .label,#chatgpt-mermaid-_r_fv5_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_fv5_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_fv5_ .root .anchor path{fill:rgba(255, 255, 255, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fv5_ .arrowheadPath{fill:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fv5_ .edgePath .path{stroke:rgba(255, 255, 255, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .flowchart-link{stroke:rgba(255, 255, 255, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_fv5_ .edgeLabel{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fv5_ .edgeLabel p{background-color:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fv5_ .edgeLabel rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fv5_ .labelBkg{background-color:rgba(24, 24, 24, 0.5);}#chatgpt-mermaid-_r_fv5_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(255, 255, 255, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .cluster text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ .cluster span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(255, 255, 255, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_fv5_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fv5_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_fv5_ .icon-shape,#chatgpt-mermaid-_r_fv5_ .image-shape{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fv5_ .icon-shape p,#chatgpt-mermaid-_r_fv5_ .image-shape p{background-color:rgba(24, 24, 24, 1);padding:2px;}#chatgpt-mermaid-_r_fv5_ .icon-shape .label rect,#chatgpt-mermaid-_r_fv5_ .image-shape .label rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fv5_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_fv5_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_fv5_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_fv5_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_fv5_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_fv5_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_fv5_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_fv5_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fv5_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_fv5_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fv5_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fv5_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fv5_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_fv5_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_fv5_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .node rect,#chatgpt-mermaid-_r_fv5_ .node circle,#chatgpt-mermaid-_r_fv5_ .node ellipse,#chatgpt-mermaid-_r_fv5_ .node polygon,#chatgpt-mermaid-_r_fv5_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_fv5_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_fv5_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_fv5_ .edgePaths .flowchart-link{stroke:rgba(255, 255, 255, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_fv5_ .marker{fill:rgba(255, 255, 255, 0.498);stroke:rgba(255, 255, 255, 0.498);}#chatgpt-mermaid-_r_fv5_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}QuarterbackReceiverRunning BackOffensive LineCornerbackSafetyLinebackerDefensive Line
Temporal attention
The model evaluates how those relationships evolve over time.
Time	Information
−3 seconds	Initial formation
−1 second	Pre-snap motion
0 seconds	Snap
+0.25 seconds	Initial acceleration
+0.5 seconds	Blocking and release behavior
+1 second	Route development
+1.5 seconds	Emerging coverage
+2 seconds	Passing-window development
This approach already has relevant research precedent. A 2026 paper on American football uses factorized attention Transformers with NFL tracking data to predict coverage assignments, receiver-defender matchups and targeted defenders using progressively observed trajectories. arxiv.org
Input representation
I would start with a tensor shaped like:
[batch, time, entities, features]
For example:
[16, 50, 23, 32]
Representing:
- 16 plays per batch.
- 50 temporal observations.
- 22 players and one football.
- 32 features per entity.
Potential features include:
features = [    "x_position",    "y_position",    "x_velocity",    "y_velocity",    "x_acceleration",    "y_acceleration",    "body_orientation",    "movement_direction",    "distance_to_ball",    "distance_to_qb",    "nearest_opponent_distance",    "closing_speed",    "team",    "position_group",    "visibility",    "identity_confidence"]
We would also provide down, distance, time remaining, score differential, field position and personnel context.
Why factorized attention?
With 50 time steps and 23 entities, full attention operates over 1,150 tokens.

That creates approximately:
\[
1150^2=1,322,500
\]
pairwise attention scores per head.

Separating spatial and temporal attention reduces that to approximately:
\[
50(23^2)+23(50^2)=83,950
\]
That is roughly 15.8 times fewer attention-score entries for these dimensions, although actual runtime improvements will depend on implementation.

This is particularly attractive on a 12 GB GPU.
7. What should the model predict?
I would train a multitask architecture with several prediction heads.
#chatgpt-mermaid-_r_fuc_{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;fill:rgb(255, 255, 255);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_fuc_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fuc_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_fuc_ .error-icon{fill:rgba(255, 255, 255, 0.03137254901960784);}#chatgpt-mermaid-_r_fuc_ .error-text{fill:rgb(255, 255, 255);stroke:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_fuc_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_fuc_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_fuc_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_fuc_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_fuc_ .marker{fill:rgba(255, 255, 255, 0.4980392156862745);stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fuc_ .marker.cross{stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fuc_ svg{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:14px;}#chatgpt-mermaid-_r_fuc_ p{margin:0;}#chatgpt-mermaid-_r_fuc_ .label{font-family:-apple-system,"system-ui","Segoe UI",sans-serif;color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .cluster-label text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .cluster-label span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_fuc_ .label text,#chatgpt-mermaid-_r_fuc_ span{fill:rgb(255, 255, 255);color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .node rect,#chatgpt-mermaid-_r_fuc_ .node circle,#chatgpt-mermaid-_r_fuc_ .node ellipse,#chatgpt-mermaid-_r_fuc_ .node polygon,#chatgpt-mermaid-_r_fuc_ .node path{fill:rgb(26, 40, 61);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .rough-node .label text,#chatgpt-mermaid-_r_fuc_ .node .label text,#chatgpt-mermaid-_r_fuc_ .image-shape .label,#chatgpt-mermaid-_r_fuc_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_fuc_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .rough-node .label,#chatgpt-mermaid-_r_fuc_ .node .label,#chatgpt-mermaid-_r_fuc_ .image-shape .label,#chatgpt-mermaid-_r_fuc_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_fuc_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_fuc_ .root .anchor path{fill:rgba(255, 255, 255, 0.4980392156862745)!important;stroke-width:0;stroke:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fuc_ .arrowheadPath{fill:rgba(255, 255, 255, 0.4980392156862745);}#chatgpt-mermaid-_r_fuc_ .edgePath .path{stroke:rgba(255, 255, 255, 0.4980392156862745);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .flowchart-link{stroke:rgba(255, 255, 255, 0.4980392156862745);fill:none;}#chatgpt-mermaid-_r_fuc_ .edgeLabel{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fuc_ .edgeLabel p{background-color:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fuc_ .edgeLabel rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fuc_ .labelBkg{background-color:rgba(24, 24, 24, 0.5);}#chatgpt-mermaid-_r_fuc_ .cluster rect{fill:rgba(255, 255, 255, 0.03137254901960784);stroke:rgba(255, 255, 255, 0.082);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .cluster text{fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ .cluster span{color:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system,"system-ui","Segoe UI",sans-serif;font-size:12px;background:rgba(255, 255, 255, 0.03137254901960784);border:1px solid rgba(255, 255, 255, 0.082);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_fuc_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(255, 255, 255);}#chatgpt-mermaid-_r_fuc_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_fuc_ .icon-shape,#chatgpt-mermaid-_r_fuc_ .image-shape{background-color:rgba(24, 24, 24, 1);text-align:center;}#chatgpt-mermaid-_r_fuc_ .icon-shape p,#chatgpt-mermaid-_r_fuc_ .image-shape p{background-color:rgba(24, 24, 24, 1);padding:2px;}#chatgpt-mermaid-_r_fuc_ .icon-shape .label rect,#chatgpt-mermaid-_r_fuc_ .image-shape .label rect{opacity:0.5;background-color:rgba(24, 24, 24, 1);fill:rgba(24, 24, 24, 1);}#chatgpt-mermaid-_r_fuc_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_fuc_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_fuc_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_fuc_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_fuc_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_fuc_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_fuc_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_fuc_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fuc_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_fuc_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_fuc_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fuc_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-_r_fuc_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_fuc_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_fuc_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .node rect,#chatgpt-mermaid-_r_fuc_ .node circle,#chatgpt-mermaid-_r_fuc_ .node ellipse,#chatgpt-mermaid-_r_fuc_ .node polygon,#chatgpt-mermaid-_r_fuc_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_fuc_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_fuc_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_fuc_ .edgePaths .flowchart-link{stroke:rgba(255, 255, 255, 0.498);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_fuc_ .marker{fill:rgba(255, 255, 255, 0.498);stroke:rgba(255, 255, 255, 0.498);}#chatgpt-mermaid-_r_fuc_ :root{--mermaid-font-family:-apple-system,"system-ui","Segoe UI",sans-serif;}Player trajectoriesSpatial AttentionTemporal AttentionShared RepresentationPlay TypeTarget ReceiverYards DistributionCompletion ProbabilityFuture TrajectoriesDefensive CoverageFirst Down Probability
Pre-snap predictions
Before the football moves:
- Run versus pass probability.
- Play-action probability.
- Likely direction of attack.
- Defensive blitz probability.
- Coverage probability.
- Expected yards.
- First-down probability.
Post-snap predictions
Using only observations available up to the current instant:
- Intended receiver.
- Completion probability.
- Sack probability.
- Interception probability.
- Running lane selection.
- Expected yards after catch.
- Touchdown probability.
- Future player positions.
Drive-level predictions
- Probability of scoring.
- Expected points.
- Turnover probability.
- Probability of reaching the red zone.
- Expected possession duration.
Game-level predictions
- Win probability.
- Final score distribution.
- Expected remaining points.
- Expected remaining possessions.
- Probability of overtime.
The outputs should be probability distributions so we can measure uncertainty and calibration.

For example, an illustrative live prediction might resemble:
Outcome	Pre-snap	0.5 seconds after snap	1.5 seconds after snap
Pass play	64%	87%	98%
First down	43%	49%	68%
Sack	7%	12%	19%
Touchdown	4%	6%	11%
Expected yards	5.3	6.1	8.4
These numbers are hypothetical.
8. Persistent attention across an entire game
This is where I would introduce a second predictive architecture.

A single play Transformer understands immediate interactions.

A game-level recurrent model maintains strategic memory across plays.

I would initially compare three architectures.
Model	Advantage
GRU	Lightweight persistent hidden state
Causal Transformer	Explicit attention to previous plays
Mamba-style state-space model	Efficient long-sequence state processing
I would start with a GRU because it gives us a relatively inexpensive baseline.

After every play, update a persistent game state.
game_state = game_memory(    play_embedding,    previous_game_state)
This could allow the model to discover patterns such as:
- A team repeatedly running from a particular formation.
- A quarterback favoring a receiver against certain coverage.
- A defense changing its blitz behavior.
- Offensive adjustments following a previous unsuccessful play.
- Repeated exploitation of particular defensive matchups.
We should test whether the learned game state improves predictions beyond ordinary situational statistics.
9. The datasets we should acquire
This is arguably more important than model selection.
NFL Big Data Bowl
The NFL has already created research environments directly related to our objectives.

The 2025 competition emphasized pre-snap formations and tendencies. The 2026 competition involved predicting player movement while the football was in the air using information available before the throw. NFL Football Operations

These datasets are valuable starting points for training trajectory and interaction models.
Dataset	Intended use
NFL Big Data Bowl 2025	Pre-snap prediction
NFL Big Data Bowl	Historical tracking research
nflverse	Historical play-by-play statistics
nflfastR	Expected points and win-probability baselines
NFL Helmet Assignment	Football-specific visual tracking
Authorized All-22 footage	Full-field visual model training
Authorized broadcast footage	Realistic deployment testing
nflfastR already provides win-probability calculations, including spread-adjusted and non-spread-adjusted variants. This gives us an established statistical comparison. GitHub

The availability, permitted uses and alignment between tracking datasets and video footage need to be checked individually. We cannot assume that every tracking record has corresponding accessible video.
All-22 versus broadcast footage
Attribute	All-22 footage	Broadcast footage
Player visibility	High	Limited
Formation analysis	Excellent	Variable
Receiver tracking	Excellent	Difficult
Defensive coverage	Excellent	Frequently incomplete
Camera interruptions	Fewer	Frequent
Live deployment relevance	Depends on access	High
Training complexity	Lower	Higher
I would train the initial visual system using All-22 footage where available, then introduce broadcast footage to develop robustness to missing players and camera cuts.
10. What your RTX 5070 can realistically handle
Assuming the desktop 12 GB version, this is the initial configuration I would experiment with.
Component	Starting configuration
Detection	YOLO11s
Detection resolution	640–1280 px
Segmentation	SAM 2.1 Tiny
Video encoder	X3D-S
Transformer dimensions	128–256
Transformer layers	4–8
Attention heads	4–8
Numeric precision	BF16 or FP16 where supported
Training batch	4–32, depending on model
Optimization	AdamW
Memory optimization	Gradient accumulation and checkpointing
Framework	PyTorch
Experiment tracking	MLflow or Weights & Biases
Numerical data storage	Parquet
Video decoding	Hardware-assisted decoding where supported
I would divide computation into separate stages.
1. Detect and track players from video.
2. Cache trajectories and field coordinates.
3. Train predictive models using cached numerical data.
4. Fine-tune visual encoders separately.
5. Integrate everything for end-to-end evaluation.
That approach lets us run considerably more predictive experiments without repeatedly decoding and processing entire NFL games.
11. How I would train the model
Stage 1 — Establish statistical intelligence
Train XGBoost using only conventional football information.
- Down
- Distance
- Field position
- Time
- Score
- Team strength estimates
- Historical tendencies
This establishes how much predictive information is available without visual perception.
Stage 2 — Introduce spatial intelligence
Train a graph network using existing NFL tracking coordinates.

Evaluate whether formations and spatial relationships improve predictions.
Stage 3 — Introduce temporal intelligence
Train the spatiotemporal Transformer using progressively observed player trajectories.

Evaluate at:
- Three seconds before snap.
- One second before snap.
- At snap.
- 250 milliseconds after snap.
- 500 milliseconds after snap.
- One second after snap.
- Two seconds after snap.
Stage 4 — Introduce visual intelligence
Replace ground-truth player coordinates with coordinates estimated from video.

Measure how much predictive performance is lost through imperfect perception.
Stage 5 — Introduce persistent attention
Add drive-level and game-level memory.

Measure whether remembering previous plays improves future predictions.
Stage 6 — Multimodal fusion
Combine the structured tracking representation with raw video embeddings.

Meta's PyTorchVideo provides pretrained X3D models that make a reasonable starting point for compact video feature extraction. GitHub

The raw video encoder could potentially capture information missed by coordinate-only tracking, including body positioning, hand movement and blocking technique.
12. The experiment that determines whether visual intelligence actually adds value
This is the most important experiment in the entire undertaking.
Model	Information available
A	Historical and situational statistics
B	Statistics + formation
C	Statistics + pre-snap movement
D	Statistics + player trajectories
E	Statistics + trajectories + pose
F	Statistics + visual embeddings
G	Complete system with persistent memory
We evaluate all seven against identical held-out games.
Metrics
Objective	Evaluation
Run/pass prediction	Log loss, accuracy
Completion probability	Brier score, calibration
Yardage prediction	MAE, CRPS
Player trajectory	Average and final displacement error
Player identity	HOTA, IDF1
Target receiver	Top-1 and top-3 accuracy
Win probability	Log loss, Brier score
Live processing	End-to-end latency
Persistent attention	Performance improvement across drives
We must prevent information leakage aggressively.

For example, a model predicting at the snap cannot receive:
- Future frames.
- Replays of the play.
- Updated scoreboard information.
- Commentary describing the outcome.
- Features calculated using the completed play.
- Trajectories smoothed using future observations.
We would split training and testing chronologically by game and season instead of randomly distributing individual frames.

Otherwise, it would be extremely easy to build something that appears extraordinarily predictive during testing and fails in deployment.
13. Where I believe the most interesting research opportunity exists
I would investigate counterfactual football simulation after establishing reliable trajectory prediction.

Once the model learns how players interact, we could ask questions such as:
- What happens if the safety moves three yards closer to the line?
- What happens if the quarterback releases the ball 300 milliseconds earlier?
- Which receiver is most likely to become open in the next second?
- How does a particular defensive alignment change the predicted yardage distribution?
- Which running lane has the highest estimated expected gain?
These simulations would initially represent model-based scenarios. Establishing genuine causal effects would require additional research and assumptions.
My recommendation
I would start with these five models.
1. XGBoost — establish conventional predictive performance.
2. YOLO11s — develop visual player and football detection.
3. BoT-SORT — maintain continuous player identities.
4. Factorized Spatiotemporal Transformer — learn player interactions and predict play development.
5. GRU — maintain persistent strategic memory throughout the game.
I would give the frontier model access to the resulting world model through tools.
football.observe()football.track_all_players()football.get_formation()football.get_coverage_probabilities()football.predict_routes()football.predict_trajectories(seconds=2)football.predict_play_outcome()football.predict_drive_outcome()football.get_win_probability()football.recall_similar_plays()football.inspect_uncertainty()
The first hypothesis I would test is whether the first 500 milliseconds of coordinated movement by all 22 players contain measurable predictive information about the eventual outcome of a play beyond what conventional statistical models already know.

That is a concrete, falsifiable research objective that incorporates all three capabilities you're interested in, is computationally realistic on your RTX 5070, and could form the foundation of a much larger visual intelligence system.