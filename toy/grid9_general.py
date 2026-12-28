"""Train the shared predictor with the E backbone on a specified Grid9 level."""
import argparse
from functools import partial
from pathlib import Path

from toy.general_product import make_geometry, SharedDynamics
from toy.grid9_product import fit
from toy.grid9_spread import GridE


class GeneralGrid(GridE):
    def __init__(self, latent=32, enc_hidden=128, pred_hidden=256, *, blocks, widths=None):
        super().__init__(latent, enc_hidden, pred_hidden)
        self.geometry = make_geometry(latent, blocks, widths)
        self.predictor = SharedDynamics(latent, 2)

    def predict(self, z, action):
        return self.geometry.advance(z.float(), self.predictor(z, action, self.geometry))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--level', choices=[f'l{i}' for i in range(6)], default='l3')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--blocks', type=int, required=True)
    p.add_argument('--widths', type=int, nargs='+', help='Optional K factor widths summing to 32')
    p.add_argument('--reference', type=Path, default=Path('grid9E32.YsqaIwTS/runs'))
    p.add_argument('--eager', action='store_true')
    args = p.parse_args()
    name = f'{args.level}_s{args.seed}'
    fit(args.root/f'k{args.blocks}'/name, args.seed, args.reference/name/'epoch30.pt',
        not args.eager, level=args.level, factory=partial(GeneralGrid, blocks=args.blocks, widths=args.widths))
