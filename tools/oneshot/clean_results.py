"""Remove result directories that are not listed in a keep file."""

import argparse
import os
import shutil
from pathlib import Path


def read_keep_directories(
	keep_file: Path, results_dir: Path, *, verbose: bool = False
) -> set[Path]:
	"""Read keep paths and resolve symlinks before comparing them."""
	keep_directories: set[Path] = set()
	with keep_file.open("r", encoding="utf-8") as source:
		for line_number, line in enumerate(source, start=1):
			entry = line.strip()
			if not entry or entry.startswith("#"):
				continue

			path = Path(entry)
			if not path.is_absolute():
				path = results_dir / path
			path = path.resolve()
			try:
				path.relative_to(results_dir)
			except ValueError:
				if verbose:
					print(f"Ignoring keep path outside results directory: {path}")
				continue

			if not path.is_dir():
				if verbose:
					print(f"Ignoring missing/non-directory keep path on line {line_number}: {path}")
				continue
			keep_directories.add(path)
			if verbose:
				print(f"Keeping directory: {path}")
	return keep_directories


def find_removal_roots(
	results_dir: Path, keep_directories: set[Path], *, verbose: bool = False
) -> list[Path]:
	"""Find deletable trees, pruning traversal as soon as a branch is irrelevant."""
	ancestors = {
		ancestor
		for keep_directory in keep_directories
		for ancestor in (keep_directory, *keep_directory.parents)
		if ancestor == results_dir or results_dir in ancestor.parents
	}
	removal_roots: list[Path] = []

	def visit(current_path: Path) -> None:
		try:
			with os.scandir(current_path) as entries:
				for entry in entries:
					if not entry.is_dir(follow_symlinks=False):
						continue
					directory = Path(entry.path)
					if directory in keep_directories:
						if verbose:
							print(f"Keeping directory and its contents: {directory}")
						continue
					if directory in ancestors:
						visit(directory)
					else:
						removal_roots.append(directory)
						if verbose:
							print(f"Marking directory tree for removal: {directory}")
		except OSError:
			# Never schedule a directory for removal if it could not be inspected.
			return

	if results_dir not in keep_directories:
		visit(results_dir)
	return sorted(removal_roots, key=str)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Delete result directories not protected by a keep-paths file."
	)
	parser.add_argument("results_dir", help="results directory to clean")
	parser.add_argument("dirs_to_keep", help="text file containing directories to keep")
	parser.add_argument(
		"-v", "--verbose", action="store_true", help="print details while planning cleanup"
	)
	parser.add_argument(
		"-i",
		"--interactive",
		action="store_true",
		help="show all planned deletions and ask for confirmation before proceeding",
	)
	parser.add_argument(
		"--dry-run", action="store_true", help="show planned deletions without deleting anything"
	)
	args = parser.parse_args()

	results_dir = Path(args.results_dir).resolve()
	keep_file = Path(args.dirs_to_keep).resolve()
	if not results_dir.is_dir():
		parser.error(f"results directory does not exist or is not a directory: {results_dir}")
	if not keep_file.is_file():
		parser.error(f"dirs-to-keep file does not exist or is not a file: {keep_file}")

	if args.verbose:
		print(f"Reading keep paths from: {keep_file}")
	keep_directories = read_keep_directories(
		keep_file, results_dir, verbose=args.verbose
	)
	if args.verbose:
		print(f"Scanning relevant branches under: {results_dir}")
	removal_roots = find_removal_roots(
		results_dir, keep_directories, verbose=args.verbose
	)

	if args.verbose or args.dry_run or args.interactive:
		label = "Would remove" if args.dry_run else "Will remove"
		print(f"{label} {len(removal_roots)} directories:")
		for directory in removal_roots:
			print(f"  {directory}")

	if args.dry_run:
		print("Dry run: no files or directories were deleted.")
		return
	if args.interactive and removal_roots:
		try:
			confirmation = input("Proceed with removal? [y/N] ").strip().lower()
		except EOFError:
			confirmation = ""
		if confirmation not in {"y", "yes"}:
			print("Cleanup cancelled.")
			return

	for directory in removal_roots:
		shutil.rmtree(directory)
		if args.verbose:
			print(f"Deleted: {directory}")
	if args.verbose:
		print("Cleanup complete.")


if __name__ == "__main__":
	main()
