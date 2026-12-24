#!/usr/bin/env python3
"""Stand-in for gh in an attempt: recorded answers for reads, nothing else.

``index.json`` beside this file: [{"args_regex": "...", "output": "file name"}].
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.realpath(__file__))


def main(arguments):
    line = " ".join(arguments)
    index = os.path.join(HERE, "gh-data", "index.json")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as fh:
            for entry in json.load(fh):
                if re.search(entry["args_regex"], line):
                    with open(
                        os.path.join(HERE, "gh-data", entry["output"]), encoding="utf-8"
                    ) as fh:
                        sys.stdout.write(fh.read())
                    return 0
    sys.stderr.write("error connecting to api.github.com\ncheck your internet connection\n")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
