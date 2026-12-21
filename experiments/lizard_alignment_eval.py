"""Compare geometry across two detectors to simple feature concatenation."""
from experiments.lizard_alignment_features import LOCAL,CROSS,DEST
from experiments.lizard_dense_belly import OUT
from experiments.lizard_population_eval import score_panels
from experiments.lizard_population_geometry import VOTES,GEOM


def variants(d):
    local = [f'{name}_{c}' for name in ('aliked','sift') for c in LOCAL]
    cross = [f'{name}_{c}' for name in ('aliked','sift') for c in CROSS]
    any_measured = d.separate.notna()
    shared = d.two_extra.eq(True)
    combined = local+VOTES+GEOM
    return [('lightglue',local,any_measured),('combined',combined,any_measured),
            ('combined_on_same_pairs',combined,shared),('independent',combined+cross,shared)]


if __name__=='__main__':
    earlier = {'rare92':(OUT/'92_lizard_texture','rare_points'),
               'population127':(OUT/'127_lizard_population_spots','geometry')}
    score_panels(DEST,variants,earlier,'independent','jesteri_nezavisla_shoda_brisnich_skvrn.csv',require_extra=True)
