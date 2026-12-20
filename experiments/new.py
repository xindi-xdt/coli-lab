"""Create a numbered experiment from the local template."""

import argparse
import re
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "number", nargs="?", type=int, help="experiment number (default: one after the highest)"
    )
    args = parser.parse_args()

    experiments = Path(__file__).resolve().parent
    number = args.number
    if number is None:
        existing_numbers = (
            int(path.name)
            for path in experiments.iterdir()
            if re.fullmatch(r"[0-9]{3}", path.name)
        )
        number = max(existing_numbers, default=0) + 1

    if not 1 <= number <= 999:
        parser.error("experiment number must be between 1 and 999")

    destination = experiments / f"{number:03d}"
    try:
        destination.mkdir()
    except FileExistsError:
        parser.error(f"experiments/{destination.name} already exists")
    except OSError as error:
        parser.error(str(error))

    try:
        shutil.copytree(
            experiments / "template",
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(".gitkeep", ".DS_Store", "__pycache__"),
        )
        # Jupyter has no __file__, so supply the folder name when copying the notebook.
        notebook = destination / "run.ipynb"
        source = notebook.read_text(encoding="utf-8")
        notebook.write_text(source.replace("__EXPERIMENT_NUMBER__", destination.name), encoding="utf-8")
    except OSError as error:
        shutil.rmtree(destination)
        parser.error(f"could not copy the experiment template: {error}")

    print(f"Created experiments/{destination.name}/")


if __name__ == "__main__":
    main()
