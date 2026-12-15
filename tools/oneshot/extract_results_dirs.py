"""Extract unique result directories from Python command lines in a file."""

import argparse
import shlex
import sys
from pathlib import Path
from typing import Optional, Set

EXCLUDE_ROOTS = {
	"mac": Path("/Users/ever/influence-shaping"),
	"hpc": Path("/nfs/stak/users/gonzaeve"),
}


def extract_directories(
	text: str, *, verbose: bool = False, exclude: Optional[Set[str]] = None
) -> list[str]:
	"""Return sorted unique directories from lines shaped like ``python TOOL DIR``."""
	directories: set[str] = set()
	for line_number, line in enumerate(text.splitlines(), start=1):
		try:
			parts = shlex.split(line, comments=True)
		except ValueError as error:
			if verbose:
				print(f"Skipping line {line_number}: could not parse shell quoting ({error})")
			continue

		if len(parts) < 3 or parts[0] != "python":
			if verbose:
				print(f"Skipping line {line_number}: does not match 'python [tool] [directory]'")
			continue

		specified_path = Path(parts[2])
		# Treat any final path component containing a dot as a filename, including
		# files from logs that no longer exist on disk.
		is_file = "." in specified_path.name
		if is_file:
			result_path = specified_path.parent
			if verbose:
				print(f"Line {line_number}: {specified_path} is a file; using parent {result_path}")
		else:
			result_path = specified_path
			if verbose:
				print(f"Line {line_number}: found directory {result_path}")
		directories.add(str(result_path))

	if verbose:
		print("Reducing trial paths to the directory containing the trial")
	trial_directories: set[str] = set()
	for directory in directories:
		path = Path(directory)
		trial_index = next(
			(
				index
				for index, component in enumerate(path.parts)
				if component.startswith("trial_") and component[len("trial_"):].isdigit()
			),
			None,
		)
		if trial_index is None:
			trial_directories.add(directory)
		else:
			parent_path = Path(*path.parts[:trial_index])
			trial_directories.add(str(parent_path))
			if verbose:
				print(f"Reducing {directory} to {parent_path} (trial directory)")
	directories = trial_directories

	if verbose:
		print("Removing directories already covered by a listed parent")
	# Keep the original set intact during this pass so the result does not depend
	# on processing order. A directory is redundant if any ancestor is listed too.
	directory_paths = {Path(directory) for directory in directories}
	filtered_directories: set[str] = set()
	for directory in directories:
		path = Path(directory)
		# Path.parents contains ancestors (but not path itself), e.g. a/b/c -> a/b, a.
		covering_parent = next((parent for parent in path.parents if parent in directory_paths), None)
		if covering_parent is None:
			filtered_directories.add(directory)
		elif verbose:
			print(f"Removing {directory}: covered by parent {covering_parent}")

	if verbose:
		print(f"{len(filtered_directories)} directories remain after parent pruning")

	if exclude:
		if verbose:
			print(f"Excluding directories from: {', '.join(sorted(exclude))}")
		excluded_directories: set[str] = set()
		for directory in filtered_directories:
			path = Path(directory)
			matching_root = next(
				(
					name
					for name in exclude
					if path == EXCLUDE_ROOTS[name] or EXCLUDE_ROOTS[name] in path.parents
				),
				None,
			)
			if matching_root is None:
				excluded_directories.add(directory)
			elif verbose:
				print(f"Removing {directory}: under {matching_root} root {EXCLUDE_ROOTS[matching_root]}")
		filtered_directories = excluded_directories

	if verbose:
		print(f"Final directory count: {len(filtered_directories)}; sorting output")
	return sorted(filtered_directories)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Extract unique result directories from python command lines."
	)
	parser.add_argument("input_file", help="file containing command lines to inspect")
	parser.add_argument(
		"-o",
		"--output",
		metavar="FILE",
		help="write the sorted directories to FILE (default: print to stdout)",
	)
	parser.add_argument(
		"-v", "--verbose", action="store_true", help="print progress while processing"
	)
	parser.add_argument(
		"--exclude",
		nargs="*",
		choices=list(EXCLUDE_ROOTS),
		default=[],
		metavar="{" + ",".join(EXCLUDE_ROOTS) + "}",
		help=(
			"exclude result paths under one or more roots: "
			"mac=/Users/ever/influence-shaping, hpc=/nfs/stak/users/gonzaeve"
		),
	)
	parser.add_argument(
		"--dry-run", action="store_true", help="print output instead of writing the output file"
	)
	args = parser.parse_args()
	if len(args.exclude) > len(EXCLUDE_ROOTS) or len(set(args.exclude)) != len(args.exclude):
		parser.error("--exclude accepts each option at most once")

	input_path = Path(args.input_file)
	if args.verbose:
		print(f"Reading input file: {input_path}")
	with input_path.open("r", encoding="utf-8") as source:
		results = extract_directories(
			source.read(), verbose=args.verbose, exclude=set(args.exclude)
		)

	output_text = "".join(f"{directory}\n" for directory in results)
	if args.dry_run or args.output is None:
		if args.verbose:
			print("OUTPUT:", flush=True)
		sys.stdout.write(output_text)
		return

	output_path = Path(args.output)
	if args.verbose:
		print(f"Writing {len(results)} directories to: {output_path}")
	command = shlex.join([sys.executable, *sys.argv])
	with output_path.open("w", encoding="utf-8") as destination:
		destination.write(f"# This file was auto-generated by the following command: {command}\n")
		destination.write(output_text)
	if args.verbose:
		print("Done")


if __name__ == "__main__":
	main()
