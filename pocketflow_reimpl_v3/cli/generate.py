import argparse
from ..generation.generator import PocketFlowGenerator


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--pocket', required=True)
    p.add_argument('--num-gen', type=int, default=5)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--max-atoms', type=int, default=12)
    p.add_argument('--hidden-dim', type=int, default=128)
    p.add_argument('--atom-temperature', type=float, default=1.2)
    p.add_argument('--pos-temperature', type=float, default=1.1)
    p.add_argument('--bond-temperature', type=float, default=1.0)
    return p


def main():
    args = build_parser().parse_args()
    gen = PocketFlowGenerator(
        device=args.device,
        hidden_dim=args.hidden_dim,
        temperature_atom=args.atom_temperature,
        temperature_pos=args.pos_temperature,
        temperature_bond=args.bond_temperature,
    )
    metrics = gen.generate_many(args.pocket, args.num_gen, args.out_dir, max_atoms=args.max_atoms)
    print(f'[OK] Results saved to: {args.out_dir}')
    print(metrics)


if __name__ == '__main__':
    main()
