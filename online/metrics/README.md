# Online Handwriting Metrics

## DTW

dtw.py implements exact Dynamic Time Warping for generated and reference
pen-coordinate trajectories.

For point sequences \(P=(p_1,\ldots,p_N)\) and
\(Q=(q_1,\ldots,q_M)\), the point cost is the Euclidean distance:

\[
c(i,j)=\lVert p_i-q_j\rVert_2
\]

The accumulated DTW cost follows:

\[
D(i,j)=c(i,j)+\min\{D(i-1,j),D(i,j-1),D(i-1,j-1)\}
\]

Following the SDT evaluation protocol, the score for each sample is
normalized by the ground-truth trajectory length \(M\):

\[
\mathrm{DTW}_{norm}(P,Q)=\frac{D(N,M)}{M}
\]

The dataset score is the mean over all generated/reference pairs. The metric
therefore returns a lower-is-better value and is less sensitive to differences
in trajectory length.

The SDT reference implementation uses FastDTW as an approximation. This module
uses exact dynamic programming by default, so its absolute values can differ
slightly from fastdtw radius-1 results while measuring the same cost and
normalization protocol.

References:

- Sakoe and Chiba, Dynamic Programming Algorithm Optimization for Spoken Word
  Recognition, IEEE TASSP, 1978.
- Berndt and Clifford, Using Dynamic Time Warping to Find Patterns in Time
  Series, KDD Workshop, 1994.
- Dai et al., Disentangling Writer and Character Styles for Handwriting
  Generation, CVPR 2023. Appendix A.1.1 specifies length normalization by the
  real online trajectory length.
