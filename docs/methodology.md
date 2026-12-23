# Methodology

## Source and distance reconstruction

FastF1 supplies timing, car channels and positional channels. ApexTrace accepts complete timed laps marked accurate, explicitly excludes deleted and generated laps, and rejects pit-in and pit-out laps. It selects the minimum official lap time for each driver and qualifying phase. If the fastest valid lap lacks telemetry, the app reports the gap. Car and position feeds are sliced with one padding sample on either end and synchronized against official lap start in session time.

Preparation sorts timestamps, removes duplicate rows and nonfinite samples, and discards out-of-range car values. Coverage checks reject laps with more than three seconds between retained interior samples or more than one second missing at an endpoint. The frontend reports incomplete coverage so unknown stretches are visible as a data-quality issue.

Position uses FastF1's X and Y tenths of a metre. Each reconstructed lap is centered around its planar bounding-box midpoint and plotted with equal aspect. Car speed is integrated with the trapezoid rule to derive plotting distance. Samples are interpolated to approximately eight-metre intervals. Continuous channels use linear interpolation. Brake and gear hold the most recent state. Longitudinal acceleration is the derivative of speed after uniform 5 Hz interpolation and Savitzky–Golay smoothing. Brake indicates application state.

Driver traces align by fractional distance through each lap and are projected onto the reference lap's distance axis. The elapsed-time delta is comparison minus reference. Positive values mean the comparison is behind. Position offsets and different lines can cause local alignment error.

## Section clustering

Each window groups approximately 60 metres. The final window may be shorter. Features are mean speed, acceleration, throttle, and brake-on share. StandardScaler gives those four features comparable weight. K-Means uses deterministic seeding and 20 initializations. Optional DBSCAN uses radius 0.85 in standardized feature space and at least three samples per dense region. Noise remains a separate unassigned class.

Silhouette is calculated only when two or more valid clusters exist and there are more assigned windows than clusters. DBSCAN noise is excluded from scoring, so its silhouette is conditional on coverage. Cluster profiles use rules based on relative speed, brake share, and acceleration. The circuit map shows whether the labelled windows form coherent physical regions. Cluster IDs are local to each run.

## Speed estimation

The Random Forest estimates contemporaneous speed. Its features are throttle, brake state, cumulative planar position progress, and smoothed curvature. Progress derives from cumulative chord length of the original position stream. Curvature uses a locally smoothed, uniformly spaced positional path. Both are interpolated to the native car-sample timestamps. The speed-integrated distance axis is exclusively for presentation. Elapsed time, gear, acceleration, speed history and cluster labels are excluded from the feature matrix.

The evaluation uses up to 24 usable laps within the selected session and phase. Selection prioritizes one valid lap per driver before taking additional laps. A deterministic 75/25 group split assigns entire driver–lap groups to either train or test, so no individual lap appears in both. Reported MAE and RMSE weight each test sample equally. Compare both with a median-speed model fit on the training samples.

This is an estimate with observed controls and geometry. Full-lap progress and smoothing require the completed trajectory. The split can include the same driver or weather regime in both sets, and the results characterize the selected session and circuit. The method is intended for retrospective analysis.

## Data precision and availability

Formula 1 position and car feeds are sampled asynchronously. Timing offsets, gaps, quantisation, interpolation, and elevation omitted from the planar map can all influence the reconstruction. The coordinate unit describes the format and carries no survey-accuracy guarantee. Avoid interpreting the map as a survey-grade racing line or using it to measure small lateral offsets. Treat integrated distance and local comparative deltas as estimates.

FastF1 offers historical timing through its configured sources. Cache contents and archive access vary by session. Recent or uncached sessions may require an F1 TV subscription and FastF1 authentication. ApexTrace never requests credentials in the dashboard.
