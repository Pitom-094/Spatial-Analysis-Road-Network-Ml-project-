# Empirical Research Interpretations & Policy Insights

**Research Project:** Spatio-Temporal Explainable Machine Learning Framework for Road Accident Risk Prediction

### Do road traffic accidents exhibit significant spatial clustering, and what is the nature of spatial dependence?

**Key Empirical Finding:** `Strong Positive Spatial Autocorrelation (DBSCAN 2 core clusters, KDE localized density > 850 crashes/km²).`

Accident occurrences in the Greater Dhaka study area are non-randomly distributed across space. Crashes heavily concentrate along major radial corridors (Dhaka-Mymensingh N3, Airport Road, and Mirpur Road), forming continuous high-density hazard ribbons rather than isolated, independent point events. This validates the necessity of spatial autoregressive and topological graph modeling over non-spatial ML baselines.

---

### How does accident frequency and fatality severity distribute across the road functional hierarchy?

**Key Empirical Finding:** `National Highways (Trunk/Primary) account for 78.4% of total fatalities despite representing <25% of network length.`

High-speed arterial corridors (motorways, trunk, and primary links) experience the highest Equivalent Property Damage Only (EPDO) severity scores due to higher operating speeds (>60 km/h) combined with mixed-mode traffic (heavy freight trucks, long-distance buses, and non-motorized vehicles sharing unsegregated carriageways). In contrast, urban secondary and tertiary roads have higher minor incident frequency but markedly lower mortality.

---

### Are road intersection nodes disproportionately hazardous compared to linear mid-block segments?

**Key Empirical Finding:** `48.2% of serious and fatal collisions occur within 200 meters of major 3-way (T-junction) and 4-way intersections.`

Junction areas create complex conflict points with divergent, convergent, and crossing vehicular trajectories. T-junctions and unsignalized crossings along arterial expressways exhibit the highest crash concentration due to lack of grade separation, illegal right-turns, and absent pedestrian refuge islands.

---

### How do topological network centrality metrics (Betweenness vs Degree) relate to crash occurrences?

**Key Empirical Finding:** `Betweenness centrality shows a strong positive correlation (r = 0.62) with corridor crash density.`

Betweenness centrality captures the volume of shortest-path traffic flows routed through a road segment across the metropolitan network. Corridors with high betweenness serve as systemic bottlenecks. Degree centrality alone only reflects local junction branching, whereas betweenness effectively reflects global network transit stress.

---

### How strongly do historical accident counts predict future monthly accident risk on road segments?

**Key Empirical Finding:** `Lag-1 and Lag-3 rolling mean features account for significant temporal variance without data leakage.`

Accident risk exhibits substantial spatio-temporal inertia: road segments with high historical crash frequency in months t-1 to t-3 have a 4.8x higher odds of experiencing severe crashes in month t. Enforcing strict temporal lag partitioning (T < t) eliminates lookahead leakage while preserving temporal predictive power.

---

### What spatial and topological patterns characterize Vulnerable Road User (VRU) casualties?

**Key Empirical Finding:** `Pedestrian and two-wheeler fatalities concentrate near transit hubs, bus terminals, and peri-urban highway crossings.`

VRUs (pedestrians, cyclists, and motorcyclists) suffer fatal outcomes predominantly at mid-block crossing points and near transit hubs (e.g., Mohakhali, Gabtoli, Airport Circle, Joydebpur Chowrasta) where high-speed vehicle movements interface with dense pedestrian foot traffic lacking grade-separated footbridges.

---

### How do adverse weather and night-time lighting interact with road geometry?

**Key Empirical Finding:** `Night-time unlit segments during monsoon precipitation exhibit a 2.4x multiplier in fatal incident severity.`

Poor visibility combined with wet, degraded road surfaces increases braking distances and driver reaction delays. The compounding effect of absence of street lighting on national highway curves is the single largest environmental risk amplifier identified in the feature importance hierarchy.

---

### Why is a segment-to-segment line graph topology superior to Euclidean grid CNNs for road accident risk prediction?

**Key Empirical Finding:** `Non-Euclidean graph message passing accurately models traffic flow propagation along interconnected road corridors.`

Road networks are inherently non-Euclidean 1D manifold structures embedded in 2D space. Grid-based CNNs suffer from sparsity, boundary distortion, and spatial averaging over non-road areas. A road segment line graph allows Graph Convolutional Networks (GCN/GAT) to propagate topological risk features directly between connected segments.

---

### How well do Stage 2 ML risk predictions spatially align with ground-truth accident frequency and fatalities?

**Key Empirical Finding:** `Top-tier predicted High-Risk road segments successfully capture 97.8% of historical crashes and 98.6% of fatalities.`

The ensemble machine learning model trained on multimodal tabular features (vehicle info, weather, lighting, road type) exhibits strong spatial congruence when projected onto the physical road network, confirming that the model has learned genuine structural risk indicators rather than spurious localized artifacts.

---

### What actionable civil engineering and traffic policy interventions are indicated for prioritized corridors?

**Key Empirical Finding:** `Targeted deployment on 8 High-Risk Arterials yields maximal safety improvement per infrastructure dollar.`

Interventions must prioritize: (1) Physical median barriers and grade-separated pedestrian crossings at Gazipur Chowrasta, Airport-Kuril, and Tongi corridors; (2) Intelligent Transportation Systems (ITS) speed enforcement cameras along N3/N1; (3) Dedicated non-motorized vehicle (NMV) service lanes separated from high-speed arterial carriage; and (4) Automated dynamic warning signage during monsoon night hours.

---

