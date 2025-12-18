import logging


def config_logging_format(rank: int) -> None:
    """config logging format

    Args:
        rank (int): process rank
    """

    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.ERROR,
        format=f"Rank[{rank}] %(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
