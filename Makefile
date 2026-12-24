.PHONY: check smoke colab-bundle

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest

smoke:
	rm -rf runs/smoke
	uv run hv train asr --config configs/asr/smoke.toml --out runs/smoke

# Everything Git would track, for Colab while the repository has no remote.
colab-bundle:
	git ls-files -co --exclude-standard | tar -czf hv-speech.tgz -T -
	@echo "Upload hv-speech.tgz to the hv-speech folder in Google Drive."
