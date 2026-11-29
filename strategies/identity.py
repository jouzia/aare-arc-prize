"""Baseline strategy that copies its input unchanged."""
class IdentityStrategy:
    name="identity"
    def solve(self,input_grid):
        return [row[:] for row in input_grid]
STRATEGY=IdentityStrategy()
