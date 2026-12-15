"""Add or remove one leading hashtag from hashtag-prefixed lines."""

import argparse
import sys
from pathlib import Path


def adjust_line(line: str, action: str) -> str:
	"""Adjust one line when it begins with one or more hashtag symbols."""
	if not line.startswith("#"):
		return line

	if action == "add":
		return "#" + line

	adjusted = line[1:]
	if not adjusted.startswith("#"):
		# When removing the final hashtag, don't leave Markdown's separator space.
		adjusted = adjusted.lstrip(" ")
	return adjusted


def adjust_text(text: str, action: str) -> str:
	"""Apply the requested adjustment to every line, preserving line endings."""
	return "".join(adjust_line(line, action) for line in text.splitlines(keepends=True))


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Add or remove one leading hashtag on hashtag-prefixed lines."
	)
	parser.add_argument("file", help="file to process")
	parser.add_argument("action", choices=("add", "remove"), help="adjustment to make")
	parser.add_argument(
		"-o", "--output", help="write the result to this file instead of overwriting the input"
	)
	parser.add_argument(
		"--dry-run",
		action="store_true",
		help="write the result to the terminal without writing to a file",
	)
	args = parser.parse_args()

	input_path = Path(args.file)
	with input_path.open("r", encoding="utf-8", newline="") as source:
		adjusted_text = adjust_text(source.read(), args.action)

	if args.dry_run:
		sys.stdout.write(adjusted_text)
		return

	output_path = Path(args.output) if args.output else input_path
	with output_path.open("w", encoding="utf-8", newline="") as destination:
		destination.write(adjusted_text)


if __name__ == "__main__":
	main()
