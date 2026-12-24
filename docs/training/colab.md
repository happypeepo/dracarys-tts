# Training on Colab

**Status:** the setup script runs on macOS from an unpacked bundle. Nothing here has run on a Colab
machine yet.

You develop on the Mac and run the same `hv` commands on Colab. Checkpoints and metrics go to Google
Drive, so a lost session costs only the steps since the last checkpoint.

## In the browser

1. Run `make colab-bundle` and upload `hv-speech.tgz` to a Drive folder named `hv-speech`. Once the
   repository is public, set `REPO_URL` in the notebook instead.
2. Open `notebooks/colab/train.ipynb` in Colab, choose a GPU runtime, and run all cells.
3. After a disconnect, run all cells again. Training resumes by itself.

`scripts/colab_setup.sh` installs exactly what `uv.lock` pins, CUDA PyTorch included, and ignores
Colab's preinstalled packages. That is a download of a few gigabytes per new runtime, in return for
identical versions everywhere.

A bundle carries no Git history, so `run.json` records its code as "no commit". Clone a commit for any
run you mean to report.

## From the terminal

Google's [Colab CLI](https://github.com/googlecolab/google-colab-cli) supports macOS. From its
documentation, not tried here:

```bash
colab new -s hv --gpu T4
colab drivemount -s hv
colab exec -s hv -f notebooks/colab/train.ipynb
colab stop -s hv
```

There are also an official [VS Code extension](https://github.com/googlecolab/colab-vscode) and an
[MCP server](https://github.com/googlecolab/colab-mcp).

## Rules

Paid sessions use compute units, so start them yourself. Do not fake activity to keep a runtime alive.
