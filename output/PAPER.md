

[page 1]

Feature Article:
DOI. No. 10.1109/MAES.2023.3268020
Incremental Deinterleaving of Radar Emitters
Stefan Scholl
and Stefan Br€uggenwirth
, Fraunhofer Institute for High
Frequency Physics and Radar Techniques (FHR), 53343 Wachtberg, Germany
INTRODUCTION
Systems for electronic support (ES) aim to detect and
identify radar emitters present in the electromagnetic
spectrum. For that purpose, three main processing steps
can be identiﬁed: detection of radar pulses, pulse deinter-
leaving, and emitter classiﬁcation (including speciﬁc emit-
ter identiﬁcation). This article considers the task of
deinterleaving, which groups detected radar pulses, that
belong to the same emitter. Successful deinterleaving is a
prerequisite for accurate emitter classiﬁcation.
Typically, deinterleaving is based on pulse descriptor
words (PDW) [16]. A PDW contains a set of several prop-
erties for each detected radar pulse, such as time-of-arrival
(TOA), radio frequency (RF), angle-of-arrival (AOA), or
pulse width (PW).
ES systems usually collect a batch of pulses or PDW
data for some period of observation time, for example,
some hundred milliseconds. After this time, the deinterlea-
ver processes the batch of PDWs and forwards them to the
emitter classiﬁer. After that, the PDWs of the next period
of observation time are collected and processed. We refer
to
this
processing
scheme
as
nonincremental
(see
Figure 1). Nonincremental processing introduces a delay
in the reaction time of system, that is, the time from the
ﬁrst reception of an emitter to the emitter recognition:
Radar emitters can only be detected after the observation
time period has ﬁnished. The deinterleaver reaction time
is in average approximately half the observation time plus
the deinterleaver processing time.
To reduce the reaction time, a deinterleaver is required
to output its result more frequently—not only at the end of
the observation time. Such an deinterleaver is called
incremental and must be able to handle additional pulses
after an intermediate deinterleaving result has been output.
In this article, we consider the ultimate case, where
deinterleaving is performed after each pulse. We call this
pulse-to-pulse incremental deinterleaving. Pulse-to-pulse
deinterleaving enables maximal fast reaction on the occur-
rence of radar emitters. It allows to detect an emitter
already during its ﬁrst illumination of the receiver rather
than only at the end of the observation time. Figure 1
depicts the difference between nonincremental and pulse-
to-pulse incremental deinterleaving concepts.
RELATED WORK AND CONTRIBUTION
Early works on deinterleaving put a strong focus on utiliz-
ing TOA data to detect typical patterns of pulse repetition
intervals (PRI) [5], [10]. These approaches based on PRI
relies on time difference histograms. These histogram
methods require the knowledge of many pulses before
deinterleaving can take place. Therefore, these methods
are not well suited for incremental processing.
Other approaches include clustering algorithms to group
pulses with similar PDW properties, for example, PW and
RF. However, popular clustering algorithms, such as k-
means or agglomerative clustering, are not suited for deinter-
leaving. These algorithms require in their basic variants the
number of clusters (i.e., the number of radar emitters) to be
known in advance, which is typically not available.
More
advanced
clustering
algorithms,
such
as
DBSCAN, do not require the number of clusters in
advance and have been successfully applied to deinter-
leaving
[14], [15]. However, the algorithm in Mottier
et al. [15] apparently uses very long observation times in
the order of seconds, which is contrary to incremental
processing. In Mahmod, [14] a partially incremental
approach is presented, but it requires a training phase with
a standard nonincremental DBSCAN and is therefore also
not able to perform pulse-to-pulse deinterleaving.
Algorithms that can naturally perform incremental
clustering are neural nets based on adaptive resonance the-
ory (ART). These networks have been applied to deinter-
leaving in
[9] and
[1], but are trained with several
epochs. It means, that all pulses from an observation
Authors’ current address: Stefan Scholl and Stefan
Br€uggenwirth are with the Fraunhofer Institute for
High Frequency Physics and Radar Techniques (FHR),
Wachtberg 53343, Germany (e-mail: stefan.scholl@fhr.
fraunhofer.de; stefan.brueggenwirth@fhr.fraunhofer.de).
Manuscript received 19 May 2022, revised 21 December
2022; accepted 6 April 2023, and ready for publication
26 April 2023.
Review handled by Peter Willett.
0885-8985/23/$26.00  2023 IEEE
26
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 2]

period need to be processed in several iterations, which
excludes incremental operation.
Recently, deep learning has gained increasing interest
for deinterleaving. Examples for these new approaches are
the TOA-based deinterleaver with recurrent neural nets in
[20], a segmentation approach inspired by image processing
with a U-Net in [17] or autoencoder-based TOA deinter-
leaving in work [13]. However, none of these methods con-
sider incremental processing.
In [18], an FPGA implementation of a simple clustering
algorithm for deinterleaving of radar pulses has been pre-
sented. This algorithm can perform pulse-to-pulse incremen-
tal deinterleaving. However, the work focuses on FPGA
implementation and evaluation is restricted to a single sim-
ple three-emitter radar scene with undistorted PDWs. There-
fore, it remains unclear how good this simple algorithm
performs in complex and realistic radar scenes, especially
when large fractions of false alarm (FA) pulses are present.
FA pulses denote detected pulses that occur due to
receiver noise and do not belong to an actual transmitter.
FA pulses occur in considerable fractions, when the detec-
tion threshold is set to a low value for high receiver sensi-
tivity. Typical ES systems require to tolerate some
amount of FA pulses.
In this article, we investigate deinterleaving algo-
rithms, that are suitable for pulse-to-pulse incremental
deinterleaving. We present three algorithms as follows:
 a new version of incremental DBSCAN,
 an algorithm based on the leader approach, and
 a fuzzy ART (FART) deinterleaver.
The algorithms are designed with focus on manageable
complexity for implementation in real-world applications.
We further thoroughly compare the algorithms using complex
radar scenes. The evaluation data are generated by simulation,
that includes real-world radar emitter parametrizations and a
realistic sensor model (e.g., inclusion of jitter, missing pulses,
and FA pulses). We ﬁrst show that incremental deinterleaving
can provide a clustering quality close to the best nonincremen-
tal methods. Then we compare the three presented incremen-
tal algorithms with varying amount of FA pulses to disclose
the performance differences.
ALGORITHMS FOR PULSE-TO-PULSE DEINTERLEAVING
INCREMENTAL DBSCAN
DBSCAN [7] is a density-based clustering algorithm. A
data point is considered dense, if it has more than min pts
neighboring points within a radius of eps (where min pts
and eps are algorithm parameters). To determine if a point
is dense, distances to all other points need to be calculated
in order to ﬁnd the points in the eps neighborhood. This
process is commonly termed range query and contributes
most
to
the
complexity
of
DBSCAN.
Originally,
DBSCAN was designed for ofﬂine, that is, nonincremen-
tal, use. Some implementations of DBSCAN use the fol-
lowing two phase approach. First, they determine which
points are dense using range queries. Second, they group
neighboring dense points within a radius of eps to clusters
and add border points (nondense points within the eps
neighborhood of a dense cluster point).
Image licensed by Ingram Publishing
Figure 1.
Processing schedule for pulse-to-pulse incremental versus nonincremental deinterleaving.
AUGUST 2023
IEEE A&E SYSTEMS MAGAZINE
27
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 3]

An incremental version of DBSCAN has been pro-
posed in [6]. This algorithm can successively add new
data points and updates the clustering immediately.
The algorithm outputs the same results as the nonincre-
mental DBSCAN. However, its computational effort
can be very high, because the algorithm aims to update
the status (dense or not) of all points, that have already
been processed, by executing multiple range queries.
Therefore, the complexity is largely dependent on the
geometric structure of the already processed points.
Thus, the algorithm in [6] has potentially very high
complexity for adding a new point, which may prohibit
real-time implementations.
For deinterleaving small deviations on the results of
DBSCAN can be tolerated. Hence, we design a new incre-
mental DBSCAN algorithm, that may output slightly devi-
ating results from the original DBSCAN, but has much
lower complexity.
Algorithm 1. Incremental DBSCAN for a new pulse
Input: new point: p
Input: list of already processed points: DB
Input: highest cluster index: c
Input: DBSCAN parameters: min pts ¼ 6 and eps
Ouput: label of new point: labelðpÞ
1: Set of neighbors N  RangeQueryðDB; p; epsÞ
2: if jNj < min pts then
3:
" new point is noise
4:
labelðpÞ  Noise
5: else
6:
if all labelðNÞ ¼ Noise then
7:
" create new cluster
8:
c  c þ 1
9:
labelðpÞ  c
10:
else
11:
" add to existing cluster
12:
labelðpÞ  any nonnoise label from N
13:
end if
14: end if
15: DB  DB [ p
We propose a new incremental DBSCAN algorithm
for deinterleaving, shown in Algorithm 1. The pro-
posed algorithm ﬁrst calculates a single range query
for the new pulse. Then one of three cases is identi-
ﬁed: the pulse is noise, the pulse creates a new cluster
or the new pulse belongs to an existing cluster. It
tracks a list of already processed pulses, denoted by
DB, that is empty at the beginning of a observation
time. In contrast to
[6] the incremental effort reduces
to just one single range query for a new pulse. The
new algorithm cannot handle border points or merge
clusters. However, this limitations reduce the overall
accuracy of the algorithm only marginally, as will be
shown in the “Results” section.
INCREMENTAL LEADER ALGORITHM
The incremental leader algorithm has been inspired by the
“leader” approach in [11] and is similar to the approach of
Bailie and Leeser [18]. The basic idea of the leader algo-
rithm is very simple. It assigns a new data point to an
existing cluster, if the point is close to the cluster center.
Otherwise it creates a new cluster. Closeness is measured
as a distance, for example, the Euclidean distance. In the
original leader approach, the cluster centers are ﬁxed to
the ﬁrst data point [11].
For practical operation as a deinterleaver, some exten-
sions to the original leader approach are needed. First, it is
required to prevent the creation of false clusters due to FA
pulses. Moreover, it is advantageous to allow adaptions of
the cluster centers, rather than ﬁxing them to the ﬁrst pulse
only. Regular updates of the cluster centers based on new
pulses increase the algorithm’s accuracy.
The leader algorithm presented in Algorithm 2 follows
these requirements. For a new pulse, ﬁrst the distances to
all existing clusters are calculated (for the ﬁrst pulse the
list of existing cluster centers is empty). Then the pulse is
assigned to a cluster, that is in range of the predeﬁned
radius eps. If no cluster is in range a new cluster is created.
The cluster centers are updated regularly with new pulses
by exponential averaging.
Algorithm 2. Incremental leader algorithm for a
new pulse
Input: new point: p
Input: list of current cluster centers: z
Input: highest cluster index: c
Input: algorithm parameters: a ¼ 0:2, eps
Ouput: label of new point: labelðpÞ
1: d  minðdistanceðp; zÞÞ
2: zk  argminðdistanceðp; zÞÞ
3: if d  eps then
4:
" add to existing cluster k and update cluster
center zk
5:
labelðpÞ  k
6:
zk  ð1  aÞzk þ ap
7: else
8:
" create new cluster
9:
c  c þ 1
10:
labelðpÞ  c
11:
zc  p
12: end if
13: Remove clusters with less than six pulses after
some time
To suppress false clusters from FA pulses, we track
the number of pulses in a cluster. If after some ﬁxed
amount of time the number of pulses in a new cluster is
still small, we remove the cluster. In this article, a cluster
is rejected if it contains less than six pulses after 50 ms.
Incremental Deinterleaving of Radar Emitters
28
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 4]

This ensures a high robustness to FA pulses, while pre-
venting LPRF radars or radars with moderate frequency
agility from being falsely rejected.
A considerable advantage of the leader algorithm is its
very low complexity. The leader algorithm does not
require to store any past pulse information or pulse his-
tory. It only keeps track of the clusters and stores for each
cluster: its center, a pulse counter, and the TOA of the
most recent pulse. The main complexity arises from the
calculation of the distances between the new pulse and the
cluster centers. This extremely low complexity is well
suited for implementation on embedded systems with
modest computing power. Nevertheless, the leader algo-
rithm provides surprisingly good clustering quality for
deinterleaving, as will be shown in the “Results” section.
INCREMENTAL ART
ART has been proposed in [8] as self-organizing neural net-
work, that can be used for clustering purposes. ART networks
process data sequentially and therefore lend themselves per-
fectly for incremental clustering. Since the original ART net-
work cannot process real values, we apply FART [4].
FART is an extension of ART, that can handle real
valued inputs. Its basic structure is depicted in Figure 2. It
consists of two main layers that are densely connected.
The input layer represents the features, whereas the recog-
nition layer represents the categories, that is, the detected
clusters. The number of categories in the recognition layer
can change dynamically. The algorithm typically starts
with an empty recognition layer and adds new categories
over time. The dense connections between the neurons
hold the weights for each category. For each new data
point, FART propagates the data from the input to the rec-
ognition layer in order to obtain the winning category that
matches best (category choice). In a second step, the net-
work propagates the winning category back to the input
layer in order to decide if the winning category is accepted
or a new category has to be created.
Algorithm 3. Fuzzy ART deinterleaving for a new
pulse
Input: new point p with M
features p1; . . .; pM,
pi 2 ½0; 1
Input: current weights wj for category j
Input: ART vigilance threshold r
Input: ART learning rate b ¼ 0:1
Input: ART choice parameter a = 0.01
Ouput: label of new point: labelðpÞ
1: complement coding: I ¼ ðp1; . . .; pM; 1  p1; . . .; 1
pMÞ
2: category choice: TjðIÞ ¼
jminðI;wjÞj
aþjwjj
3: select winner category: TJ ¼ maxðTjðIÞÞ
4: if jminðI;wJ Þj
jIj
 r then
5:
output labelðpÞ  J
6:
weight update:
wnew
J
¼ b  minðI; wold
J Þ þ ð1  bÞ  wold
J
7: else
8:
set TJðIÞ ¼ 1
9:
if TjðIÞ ¼ 1 for all j then
10:
create new category q: wq ¼ I
11:
output labelðpÞ  q
12:
else
13:
goto step 3 (select new winner)
14:
end if
15: end if
16: Remove clusters with less than six pulses after
some time
Figure 2.
ART network, here for inputs with two features.
Scholl and Br€uggenwirth
AUGUST 2023
IEEE A&E SYSTEMS MAGAZINE
29
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 5]

FART processes a new data point p in ﬁve steps as
follows.
1) Preprocessing: The features pi of a new data point
p ¼ ðp1; . . .; pMÞ need to be normalized to the inter-
val [0,1] according to a predeﬁned valid feature
range. For the case of pulse deinterleaving, the data
point contains the features of one pulse to be used
for clustering, for example, p ¼ ðRFnorm;PWnormÞ.
2) Complement coding
I ¼ ðp1; . . .; pM; 1  p1; . . .; 1  pMÞ:
Complement coding is required to counter the
problem of category proliferation in FART, as
analyzed in [4]. Since the weight vectors of the
categories can only decrease during training,
FART tends to excessively create more and more
categories over time. Normalizing the input vec-
tor to a constant L1 norm via complement coding
mitigates that problem. Note that complement
coding doubles the dimensionality M of the input
data.
3) Category choice
TjðIÞ ¼ min I; wj




a þ wj


where, wj is the weight vector of category j, ini-
tialized to the all-one vector at the beginning of
the observation time, and a the choice parameter,
jminðI; wjÞj denotes the L1 norm of the element-
wise minimum operation for the vectors I and wj.
This step calculates the choice functions T for
each category, that serve as a similarity measure
between the new data point and the categories.
4) The category J with the highest choice function T is
selected as winner
TJ ¼ max TjðIÞ


:
5) Vigilance test
min I; wJ
ð
Þ
j
j
Ij j
 r:
If the vigilance test is fulﬁlled, the network is said
to be in resonance and the category J is output as
result. Finally, the weights are updated: wnew
J
¼
b  minðI; wold
J Þ þ ð1  bÞ  wold
J .
If the vigilance test is not fulﬁlled TJ is set to
1 in order to suppress this category. Then the
processing continues with step 4, that is, it deter-
mines another winner. In the case all categories
have already been tested and set to 1, a new cat-
egory is created with initial weights wq ¼ I.
A detailed description of the proposed FART algo-
rithm for deinterleaving is shown in Algorithm 3.
The original FART algorithm is very sensitive to FA
pulses, for which quickly false categories may be created.
To suppress these false categories, we apply the same
method as used for the leader algorithm (see the
“Incremental Leader Algorithm” section), where a cate-
gory is rejected based on the number of pulses in some
period of time. This ensures a high robustness to FA
pulses also for FART.
The FART deinterleaver described previously does
not use training over several epochs, but it uses the current
pulse to immediately train the network during operation
incrementally. For that purpose we set the learning rate b
to 1.0 whenever a new category is created and to 0.1 in all
other cases (fast-commit slow-recode operation [4]).
PERFORMANCE EVALUATION
SIMULATED DATA FOR EVALUATION
Meaningful evaluation of deinterleaving algorithms is a
demanding task. This is because radar emitters may have
different operational behavior, employ parameter agility
and have different antenna scan patterns (e.g., tracking or
searching). Moreover does the number of interleaved
emitters
heavily
inﬂuence
the
performance
of
the
deinterleaver.
Real-world data for algorithm evaluation may be hard
to obtain and does not have any ground truth pulse labels
required for algorithm evaluation. An alternative to real-
world data is simulated data.
In this article, we use a large amount of diverse simu-
lation data for thorough algorithm evaluation. Our simula-
tor models different complex radar scenes in a 3D theatre
environment and emulates the reception of PDW data in
an ES receiver. It supports 80 different radar systems, that
are modeled according to real-world radar systems. A
radar system parametrization includes the following:
 antenna pattern and output power,
 frequency and agility type,
 PW and PW agility type,
 PRI and PRI agility,
 intrapulse modulation,
 scan patterns (e.g., rotating, helical, raster, track-
while scan, and single-target-tracking).
Agility can include typical patterns, such as scan–to-
scan, burst-to-burst, and pulse-to-pulse agility for RF and
Incremental Deinterleaving of Radar Emitters
30
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 6]

PW, and switch and dwell, stagger and jitter for PRI. The
data for parametrization is according to data from unclas-
siﬁed sources, such as manufacturer data sheets or [19]
nonpublic parameters are estimated according to best
practice design. In addition, the simulator models free
space loss, radar horizon, and supports moving platforms.
The ES receiver model includes missing pulses, FA pulses
(arise from internal receiver noise), and jitter on all
extracted PDW parameters. An example simulation the-
atre of a complex radar scene is depicted in Figure 3.
For evaluation the simulator creates in total 4000
scenes, where each scene holds the PDWs of a observation
time of 100 ms. The scenes are recorded at different
receiver positions in the theatre of Figure 3. The instanta-
neous bandwidth of the receiver is 2.5 GHz, while the
receiver center frequency is varying randomly from scene
to scene between 0 and 20 GHz. The PDW parameter jitter
for the sensor model follows a Gaussian distribution with
s ¼ 1 for AOA, s ¼ 0:1MHz for RF, and s ¼ 0:02 ms
for PW. Each scene consist of up to nine interleaved emit-
ters. In addition, the receiver false alarm rate (FAR) is var-
ied between 100 and 50,000 FA pulses per second in order
to evaluate the inﬂuence of noise in the data on the algo-
rithms. Figure 4 shows one exemplary scene with an
observation time of 100 ms and six interleaved emitters.
EVALUATION METRIC
Since the simulated PDW data used for evaluation are
annotated with ground truth labels, a supervised clustering
metric can be used for evaluation. In this article, we use
the adjusted rand index (ARI) [12]. The basic rand index
(RI) measures the similarity between the calculated cluster
assignment and the ground truth cluster assignment. For
that purpose the RI considers the data points pairwise and
compares, if the two points belong to the same cluster in
both assignments.
The RI is deﬁned as
RI ¼ a þ b
N
2
 
where, N is the number of data points, a denotes the num-
ber of data pairs, where both points belong to the same
cluster in both the calculated and the ground truth assign-
ment and b the number of data pairs, where both points
belong to a different cluster in both assignments.
However, the basic RI does not take into account the
clustering quality, that can be achieved by purely random
cluster assignments. ARI, therefore, introduces an addi-
tional adjustment of RI for chance, such that the mean
value of ARI is 0 for random assignments and 1 for per-
fectly correct assignments
ARI ¼
RI  E RI
ð
Þ
max RI
ð
Þ  E RI
ð
Þ
where EðÞ denotes the expectation value. For further
details on the ARI, see [12].
When radar pulse data are used for clustering, the clusters
often have very different sizes. This is because radars may
have very different PRIs ranging from below 100 (LPRF) to
some 100,000 (HPRF) pulses per second. The ARI, however,
evaluates the clusters on pulse level. Therefore, HPRF radars
usually dominate the result for the ARI over LPRF radars. To
account for this imbalance in the number of pulses per radar,
Figure 3.
Simulated ES theatre (top view of 3D world) with various radar types: navigational, weather, air trafﬁc control, civil and military air, and
ground surveillance (emitter positions randomized). For clarity not all antenna beams are shown. During simulation, the beams perform rota-
tions, sector scans, track-while-scan, or other speciﬁed scan behaviors. The four red circles depict the used receiver positions. The receiver
height is 10 km, which corresponds to a radar horizon of roughly 400 km to ground based emitters and >400 km to airborne emitters.
Scholl and Br€uggenwirth
AUGUST 2023
IEEE A&E SYSTEMS MAGAZINE
31
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 7]

we propose a new balancing technique for ARI. It guarantees,
that each radar emitter has equal inﬂuence on the ARI regard-
less of the number of pulses. The proposed balanced ARI is
calculated as follows.
1) Calculate the ARI on only a random subset of the
pulses. The subset is chosen such that all emitters
have equal number of pulses. This process is
repeated several times with different random sub-
sets to obtain several ARI values.
2) All obtained ARI values are averaged to obtain the bal-
anced ARI, that does not depend on the cluster sizes.
RESULTS
The three presented incremental algorithms are evaluated
with the simulated PDW data described in the previous sec-
tion. We perform deinterleaving on each of the 4000 scenes
with 100 ms duration for both nonincremental and incremen-
tal processing. Nonincremental algorithms perform deinter-
leaving at the end of each scene and therefore can access all
PDWs at once. Incremental algorithms must process each
pulse of the scene in sequential order and must provide imme-
diate deinterleaving results, according to Figure 1.
Two sets of input features for clustering are analyzed
as follows. The ﬁrst uses RF and PW, the second AOA
and PW. The deinterleaving results are compared to
ground truth data using the balanced ARI. The presented
ARI values are averages over all 4000 simulated scenes.
INCREMENTAL VERSUS NONINCREMENTAL
DEINTERLEAVING
Figure 5 shows the comparison for different incremental
and nonincremental clustering algorithms. We consider
three nonincremental clustering algorithms suitable for
deinterleaving. DBSCAN, HDBSCAN [3], and OPTICS
[2]. Among these nonincremental approaches, DBSCAN
performs best. Interestingly also all three proposed incre-
mental algorithms achieve a similar ARI as the best nonin-
cremental
algorithm.
This
ﬁrst
result
shows
that
incremental deinterleaving does not necessarily imply a
signiﬁcant loss on deinterleaving accuracy.
INCREMENTAL DEINTERLEAVING WITH RF AND PW
Figure 6 presents the comparison of the incremental algo-
rithms. The PDW features for clustering are RF and PW.
Four cases are investigated, that have different amounts of
FA pulses. The amount of FA pulses is measured by the
FAR, that is, the number of FA pulses per second. In
Figure 4.
Example of a simulated PDW scene (100 ms) with six radars in the X-band (ground truth coloring). FA pulses are colored in gray.
Incremental Deinterleaving of Radar Emitters
32
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 8]

addition, we provide the average fraction of FA pulses in a
scene, which can be calculated from the simulated scenes.
 FAR 100: in average 5% FA pulses.
 FAR 1000: in average 30% FA pulses.
 FAR 10,000: in average 60% FA pulses.
 FAR 50,000: in average 85% FA pulses.
Figure 6 shows that all algorithms can handle a FAR
of
1000
well.
Incremental
leader
and
incremental
DBSCAN can tolerate even a FAR of 10,000, where the
majority of pulses are FA. This shows, that all algorithms
are robust against a considerable amount of noise with
ART being slightly more sensitive to noise.
Most of the cases where accurate clustering fails are
due to extensive RF agility. In general, the clustering
algorithms can handle a small amount of agility well,
for example, if the agile pulses fall into the same cluster.
However, for highly agile systems pulses are spread
among several clusters, which reduces the accuracy of the
deinterleaver. This is typically the case for wide RF agil-
ity. To overcome this problem, we consider to replace the
RF features with AOA in the following.
INCREMENTAL DEINTERLEAVING WITH AOA AND PW
AOA can serve as a strong feature, because it does not
depend on the emitted radar waveform itself. However, it
should be mentioned that obtaining AOA information usu-
ally requires additional hardware effort. The combination
of AOA and PW can avoid the problem of RF agility and
deliver very good results. Figure 7 shows, that the
Figure 5.
Incremental versus nonincremental algorithms of RF and PW: Incremental deinterleaving works nearly as good as nonincremental
deinterleaving.
Figure 6.
Incremental clustering of RF and PW with different amount of FA pulses (nonincremental DBSCAN is included as a reference).
Scholl and Br€uggenwirth
AUGUST 2023
IEEE A&E SYSTEMS MAGAZINE
33
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 9]

proposed deinterleavers achieve ARI values above 0.9 and
also work well for an FAR of 1000.
REACTION TIME
The intent of incremental processing is to reduce the reac-
tion time of the deinterleaver, that is, the time between an
emitter is ﬁrst received to the time when the deinterleaver
outputs a result. Table 1 lists the improvement in the reac-
tion time, which depends on the PRF. Again we assume a
comparably short batch observation time of 100 ms and a
minimum amount of six pulses to detect a cluster. For this
case incremental processing can reduce the average reac-
tion time from 50 ms to values between a few ten micro-
seconds to a few milliseconds. Note that for other system
setups with shorter observation time, the improvement in
reaction time can be smaller.
ALGORITHM PARAMETERS ROBUSTNESS
Clustering algorithms typically have some user param-
eters, that need to be tuned by the developer. Some
parameters are uncritical, that is, their choice has only
very
little
inﬂuence
on
the
clustering
result,
for example, min pts (DBSCAN), a (leader), or the
choice parameter (FART) (cf., Algorithms 1, 2, and 3).
Other parameters potentially have a larger impact on
the result. These are as follows:
 DBSCAN: eps radius;
 Leader: eps radius;
 FART: vigilance threshold r.
Figure 7.
Incremental clustering of AOA and PW with different amount of FA pulses.
Figure 8.
Parameter robustness analysis for clustering with AOA and PW
(FAR=100).
Table 1.
Estimated Reaction Time for an Observation Time of
100 ms and a Minimum Number of Six Pulses to
Detect a Cluster
Deinterleaver
PRF
1 kHz
10 kHz
100 kHz
Nonincremental
50 ms
50 ms
50 ms
Incremental
6 ms
0.6 ms
0.06 ms
Incremental Deinterleaving of Radar Emitters
34
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 10]

Figure 8 shows a robustness analysis for these parameters.
It shows the balanced ARI of the three algorithms, when
their parameters are varied. The experiments show, that
for DBSCAN and the leader algorithm good results can be
achieved with a wide range of eps values. However,
FART proves to be comparably sensitive to the accurate
choice of the vigilance parameter.
RUNTIME COMPARISON
For practical operation, also the implementation complex-
ity of the algorithms is important. This is especially true
for incremental operation, where fast implementations are
required in order to fully exploit the algorithm reaction
times analyzed previously.
The runtime for the presented algorithms depends on
several factors as follows.
 Incremental DBSCAN needs to compare new pulses
to every already processed pulse. Therefore, the
runtime of incremental DBSCAN is heavily depen-
dent on the number of already processes pulses.
 The Leader algorithm compares new pulses with
already found clusters. Thus, the runtime depends
mainly on the number of already detected clusters.
 FART runtime also depends on the number of
detected clusters, similar to the leader algorithm.
However, FART requires additional effort for the
vigilance test, that is often carried out repeatedly for
each new pulse. Especially when a new category is
to be created, it is required to perform a vigilance
test for every category ﬁrst.
Although a real-time implementation of the algorithms
is out of scope for this article, we present some results on
the runtime of the algorithms on a desktop PC (Intel Xeon
W-2223 CPU in single core operation) using a Python/
Numpy implementation. We are well aware that in practi-
cal systems optimized implementations may be used, such
as C/C++ or FPGA implementations, that can largely out-
perform Python implementations. Nevertheless, the results
presented in this section provide ﬁrst insights in CPU run-
time complexity for the presented incremental deinter-
leaving algorithms.
The analysis considers the runtime for processing a
new pulse (i.e., its incremental deinterleaving step).
Figure 9 shows the average runtime in milliseconds for
the incremental processing of one new pulse. The pre-
sented runtime values are averages over 1000 simulated
scenes (see the “Simulated Data for Evaluation” section)
for incremental deinterleaving with features PW and RF.
The results are shown as a function of the number of
pulses in a scene.
It can be clearly observed that the runtime of incre-
mental DBSCAN depends on the total number of pulses in
a scene, which conﬁrms the expectations described above.
Incremental leader and FART deinterleaving are not
dependent on the total number of pulses.
The fastest implementations are the leader (for all
pulse densities) and incremental DBSCAN algorithms (for
low pulse densities only).
Besides the runtime differences of the three algo-
rithms, it can be observed, that the required processing
time for the fastest algorithm (leader) is around 50 ms.
This
runtime
enables
real-time
operation
for
pulse
densities of 20,000 pulses per second in average with
our nonoptimized Python implementation. Accelerated
Figure 9.
Runtime comparison for the processing of a new pulse, that is, one incremental deinterleaving step (Python implementation).
Scholl and Br€uggenwirth
AUGUST 2023
IEEE A&E SYSTEMS MAGAZINE
35
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 


[page 11]

implementations with C/C++ or on an FPGA platform can
provide further speed-up to enable real-time processing in
scenarios with very high pulse densities.
CONCLUSION
In this article, we illustrated the approach of incremental
deinterleaving, which immediately assigns cluster associa-
tions to each incoming radar pulse instead of batchwise
processing. This allows for much faster reaction times to
new emitters, which is a critical requirement in many appli-
cations. We illustrated three algorithms that allow for incre-
mental processing. The incremental version of DBSCAN is
a density-based clustering approach. The leader algorithm
stores for each pulse cluster its center position, a pulse
counter and the most recent TOA. It is very low complexity
and hence well suited for embedded implementations. The
fuzzy ART approach is based on a speciﬁc type of neural
network that naturally operates in an incremental fashion,
by training the network with each incoming pulse. Our eval-
uations in a complex, synthetic electromagnetic environ-
ment show, that the performance in terms of the ARI of all
three presented algorithms is comparable to nonincremental
approaches, and robust against different amounts of FA
pulses. As evaluations with our experimental implementa-
tions indicate, the beneﬁt of the approach lies in its reduced
reaction time over traditional batch-based approaches.
REFERENCES
[1]
A. W. Ata’a and S. N. Abdullah, “Deinterleaving of radar
signals and PRF identiﬁcation algorithms,” IET Radar,
Sonar Navigation, vol. 1, no. 5, pp. 340–347, 2007, doi:
10.1049/iet-rsn:20070037.
[2]
M. Ankerst, M. M. Breunig, H.-P. Kriegel, and J. Sander,
“OPTICS: Ordering points to identify the clustering
structure,” in Proc. ACM SIGMOD Int. Conf. Manage.
Data, 1999, pp. 49–60, doi: 10.1145/304182.304187.
[3]
R. J. G. B. Campello, D. Moulavi, A. Zimek, and J.
Sander, “Hierarchical density estimates for data clustering,
visualization, and outlier detection,” ACM Trans. Knowl.
Discov. Data, vol. 10 no. 1, pp. 1–51, 2015, doi: 10.1145/
2733381.
[4]
G. A. Carpenter, S. Grossberg, and D. B. Rosen, “Fuzzy
ART: Fast stable learning and categorization of analog pat-
terns by an adaptive resonance system,” Neural Netw.,
vol. 4, no. 6, pp. 759–771, 1991, doi: 10.1016/0893-6080
(91)90056-B.
[5]
D. J. Milojevic and B. M. Popovic, “Improved algorithm
for the deinterleaving of radar pulses,” IEE Proc. F—
Radar Signal Process., vol. 139, no. 1, pp. 98–104, 1992,
doi: 10.1049/ip-f-2.1992.0012.
[6]
M. Ester, Hans-Peter Kriegel, J€org Sander, M. Wimmer,
and X. Xu, “Incremental clustering for mining in a data
warehousing environment,” in Proc. 24 rd Int. Conf. Very
Large Data Bases, 1998, pp. 323–333.
[7]
M. Ester, Hans-Peter Kriegel, J€org Sander, and X. Xu, “A
density-based algorithm for discovering clusters in large
spatial databases with noise,” in Proc. Second Int. Conf.
Knowl. Discov. Data Mining, 1996, pp. 226–231.
[8]
Gail A. Carpenter and S. Grossberg, “A massively parallel
architecture for a self-organizing neural pattern recognition
machine,” Comput.Vis.,Graph.,Image Process., vol. 37,no.1,
pp.54–115,1987,doi:10.1016/S0734-189X(87)80014-2.
[9]
E. Granger, Y. Savaria, P. Lavoie, and Marc-Andre Cantin,
“A comparison of self-organizing neural networks for fast
clustering of radar pulses,” Signal Process., vol. 64, no. 3,
pp. 249–269, 1998, doi: 10.1016/S0165-1684(97)00194-1.
[10]
H. K. Mardia, “New techniques for the deinterleaving of
repetitive sequences,” IEE Proc. F—Radar Signal Pro-
cess., vol. 136, no. 4, pp. 149–154, 1989, doi: 10.1049/ip-
f-2.1989.0025.
[11]
J. A. Hartigan, Clustering Algorithms, 99th ed. Hoboken,
NJ, USA: Wiley, 1975.
[12]
L. Hubert and P. Arabie, “Comparing partitions,” J. Clas-
siﬁcation, vol. 2, no. 1, pp. 193–218, 1985, doi: 10.1007/
BF01908075.
[13]
X. Li, Z. Liu, and Z. Huang, “Deinterleaving of pulse
streams
with
denoising
autoencoders,”
IEEE
Trans.
Aerosp. Electron. Syst., vol. 56, no. 6, pp. 4767–4778,
Dec. 2020, doi: 10.1109/TAES.2020.3004208.
[14]
S. Mahmod, “Deinterleaving pulse trains with DBSCAN
and FART,” Examensarbete, Uppsala University, Division
of Systems and Control, 2019.
[15]
M. Mottier, G. Chardon, and F. Pascal, “Deinterleaving
and clustering unknown RADAR pulses,” in Proc. IEEE
Radar Conf., 2021, pp. 1–6, doi: 10.1109/RadarConf
2147009.2021.9455272.
[16]
S. Robertson, “Practical ESM analysis,” in Artech House
Electronic Warfare Library. Norwood, MA, USA: Artech
House, 2019.
[17]
S. Gasperini, M. Paschali, C. Hopke, D. Wittmann, and
N.
Navab, “Signal
clustering
with
class-independent
segmentation,” in Proc. IEEE Int. Conf. Acoust., Speech
Signal Process., 2020, pp. 3982–3986.
[18]
S. Bailie and M. Leeser, “Incremental clustering applied to
radar deinterleaving: A parameterized FPGA implemen-
tation,” in Proc. ACM/SIGDA 20th Int. Symp. Field Pro-
grammable Gate Arrays, 2012, pp. 25–28, doi: 10.1145/
2145694.2145699.
[19]
J. Wise, Radar Emitter Database, 2021. [Online]. Avail-
able: www.radars.org.uk
[20]
Z. Liu and P. S. Yu, “Classiﬁcation, denoising, and deinter-
leaving of pulse streams with recurrent neural networks,”
IEEE Trans. Aerosp. Electron. Syst., vol. 55, no. 4, pp. 1624–
1639, Aug. 2019, doi: 10.1109/TAES.2018.2874139.
Incremental Deinterleaving of Radar Emitters
36
IEEE A&E SYSTEMS MAGAZINE
AUGUST 2023
Authorized licensed use limited to: JILIN UNIVERSITY. Downloaded on April 15,2026 at 08:50:47 UTC from IEEE Xplore.  Restrictions apply. 
