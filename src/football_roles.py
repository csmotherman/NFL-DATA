"""Shared role attribution for descriptive football facts.

A QB role here means dropback actor, not proof of roster position or starter.
"""
def assign_qb(p):
    a=p.passer_player_id.astype("string")
    r=p.rusher_player_id.astype("string")
    scramble=p.qb_scramble.eq(1).fillna(False)
    conflict=scramble&a.notna()&r.notna()&a.ne(r).fillna(False)
    q=a.fillna(r.where(scramble)).mask(conflict)
    return q,conflict
