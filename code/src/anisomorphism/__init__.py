"""Anisomorphism-aware cross-lingual alignment for African languages.

Implementation accompanying "Re-Evaluating Anisomorphism-Aware Cross-Lingual
Alignment for Six African Languages: A Held-Out Correction".

The package separates the diagnostics (which survive the revision) from the
alignment protocol (which the revision corrects). In particular
`run_alignment` is the submitted in-sample pipeline and `run_alignment_split`
is the held-out protocol the paper describes.
"""
__version__ = '1.0.0'

from .gpu import DEVICE, USE_GPU, device_report
from .corpora import (LANGS, FLORES_CODES, generate_corpus, load_yoruba_adages,
                      load_flores200, load_original_corpora)
from .utils import (normalise, normalise_ref, procrustes, orth_error, csls,
                    precision_at_1, p1_subset, refine, cayley_step, pca_whiten,
                    sinkhorn, wilson_ci)
from .diagnostics import (isometry_gap, spectral_distortion, anisotropy_index,
                          anisotropy_index_eff, spectral_effective_rank,
                          spectral_effective_rank_cov, truncated_gromov_hausdorff,
                          anisotropy_lower_bound, spectral_lower_bound,
                          isometry_gap_remainder, second_moment_spectrum,
                          run_diagnostic)
from .alignment import (EMBED_CONFIG, DIM, make_embeddings, run_alignment,
                        run_alignment_split, evaluate_with_splits,
                        supervision_ladder)
from .causal import CausalAnisomorphismSCM

__all__ = [n for n in dir() if not n.startswith('_')]
