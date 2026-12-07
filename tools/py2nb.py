"""Convert '# %%' percent-format .py files into Colab .ipynb notebooks."""
import json, sys, re, pathlib

def convert(src, dst):
    text = pathlib.Path(src).read_text(encoding="utf-8")
    parts = re.split(r"^# %%(.*)$", text, flags=re.M)
    cells = []
    # parts: [preamble, tag1, body1, tag2, body2, ...]
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if "[markdown]" in tag:
            lines = [re.sub(r"^# ?", "", l) for l in body.split("\n")]
            src_lines = "\n".join(lines)
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src_lines.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": body.splitlines(True)})
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU"},
          "cells": cells}
    pathlib.Path(dst).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    for s in sys.argv[2:]:
        p = pathlib.Path(s)
        convert(p, pathlib.Path(sys.argv[1]) / (p.stem + ".ipynb"))
