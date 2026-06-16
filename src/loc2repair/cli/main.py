from __future__ import annotations

from .env import load_env_from_repo_root, normalize_loc_repair_env
from .parser import build_parser


def main() -> int:
    load_env_from_repo_root()
    normalize_loc_repair_env()
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
