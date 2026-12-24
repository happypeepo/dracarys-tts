import json
from itertools import product

import pytest
import torch

from hv_speech.asr import train as T
from hv_speech.asr.model import CTCModel, ctc_loss, greedy_decode
from hv_speech.evaluation.metrics import edit_distance, error_rate, text_error_rates


def config(**optim):
    return T.TrainConfig.model_validate({
        "seed": 1, "eval_every": 5,
        "model": {"n_mels": 20, "channels": 8, "hidden": 96, "layers": 1, "dropout": 0.1},
        "data": {"kind": "synthetic", "min_symbols": 3, "max_symbols": 6, "noise": 0.3},
        "optim": {"steps": 10, "batch_size": 4, "learning_rate": 1e-2, "warmup_steps": 5} | optim,
    })  # fmt: skip


def test_edit_distance():
    assert [edit_distance(a, b) for a, b in [("", "ab"), ("abc", "abc"), ("kitten", "sitting")]] \
        == [2, 0, 3]  # fmt: skip
    assert error_rate(["ab", "cd"], ["ab", "c"]) == 0.25
    with pytest.raises(ValueError):
        error_rate([""], ["a"])


def test_diacritic_errors_are_separated():
    r = text_error_rates(["valar morghūlis"], ["valar morghulis"])
    assert (r["wer"], r["wer_no_diacritics"], r["cer_no_diacritics"]) == (0.5, 0, 0)
    assert r["cer"] == pytest.approx(1 / 15)


def test_ctc_loss_equals_brute_force_over_all_alignments():
    log_probs = torch.randn(1, 4, 3, generator=torch.Generator().manual_seed(0)).log_softmax(-1)
    target = [1, 2]
    total = torch.logsumexp(torch.stack([
        sum(log_probs[0, t, s] for t, s in enumerate(path))
        for path in product(range(3), repeat=4)
        if [s for i, s in enumerate(path) if s and (i == 0 or path[i - 1] != s)] == target
    ]), 0)  # fmt: skip
    # PyTorch's "mean" divides by the target length.
    assert ctc_loss(log_probs, torch.tensor([4]), [target]) == pytest.approx(-total.item() / 2)


def test_ctc_rejects_clips_that_are_too_short():
    log_probs = torch.zeros(1, 2, 3).log_softmax(-1)
    ctc_loss(log_probs, torch.tensor([2]), [[1, 2]])
    with pytest.raises(ValueError, match="cannot align"):
        ctc_loss(log_probs, torch.tensor([2]), [[1, 1]])  # a repeat needs a blank between


def test_greedy_decode_merges_repeats_and_drops_blanks():
    path = torch.tensor([[1, 1, 0, 1, 2, 2, 0, 3]])
    log_probs = torch.nn.functional.one_hot(path, 4).float()
    assert greedy_decode(log_probs, torch.tensor([7])) == [[1, 1, 2]]


@pytest.mark.parametrize("length", [5, 6, 7, 8, 33])
def test_padding_does_not_change_the_output(length):
    torch.manual_seed(0)
    model = CTCModel(n_mels=10, vocab=7, channels=4, hidden=8, layers=2).eval()
    short, long = torch.randn(length, 10), torch.randn(50, 10)
    batch = torch.nn.utils.rnn.pad_sequence([short, long], batch_first=True)
    together, lengths = model(batch, torch.tensor([length, 50]))
    alone, alone_length = model(short[None], torch.tensor([length]))
    assert lengths[0] == alone_length[0] == alone.shape[1]
    torch.testing.assert_close(together[0, : lengths[0]], alone[0], atol=1e-5, rtol=0)


def test_model_learns_the_synthetic_task_on_held_out_items(tmp_path):
    result = T.train(config(steps=250, batch_size=16, learning_rate=1.5e-2).model_copy(
        update={"eval_every": 250}), tmp_path, device="cpu")  # fmt: skip
    assert result["synthetic_per"] < 0.05


def test_interrupted_run_ends_identical_to_an_uninterrupted_one(tmp_path):
    c = config(accumulate=2)
    T.train(c, tmp_path / "whole", device="cpu")
    T.train(c, tmp_path / "parts", device="cpu", stop_at=5)
    # A crash can log steps after the last checkpoint, and cut the final line short.
    with (tmp_path / "parts" / "metrics.jsonl").open("a") as f:
        f.write(json.dumps({"step": 6, "loss": 0}) + '\n{"step": 7, "lo')
    T.train(c, tmp_path / "parts", device="cpu", resume=True)

    runs = [torch.load(tmp_path / n / "last.pt", weights_only=True) for n in ("whole", "parts")]
    for name, value in runs[0]["model"].items():
        assert torch.equal(value, runs[1]["model"][name]), name
    logs = [(tmp_path / n / "metrics.jsonl").read_text().splitlines() for n in ("whole", "parts")]
    losses = [[(r["step"], r["loss"]) for r in map(json.loads, log)] for log in logs]
    assert losses[0] == losses[1] and len(losses[0]) == 10


def test_restart_after_dying_before_the_first_checkpoint(tmp_path):
    (tmp_path / "metrics.jsonl").write_text('{"step": 1, "loss": 0}\n')
    T.train(config(steps=2), tmp_path, device="cpu")
    steps = [json.loads(r)["step"] for r in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert steps == [1, 2]


def test_resume_can_move_to_a_card_that_needs_loss_scaling(tmp_path, monkeypatch):
    # Colab may hand out a bf16 GPU first and a T4 next. A CPU scaler stands in for the T4's.
    T.train(config(), tmp_path, device="cpu", stop_at=5)
    scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *a, **k: scaler("cpu", init_scale=8.0))
    T.train(config(), tmp_path, device="cpu", resume=True)
    sessions = json.loads((tmp_path / "run.json").read_text())["sessions"]
    assert [s["first_step"] for s in sessions] == [1, 6]


def test_batch_probe_reports_when_it_hit_its_own_limit(monkeypatch):
    monkeypatch.setattr(T, "pick_device", lambda _: torch.device("cpu"))
    assert T.largest_batch(config(), limit=4) == (4, False)
    real, sizes = T.ctc_loss, []

    def full_at_four(log_probs, lengths, targets):
        sizes.append(len(targets))
        if len(targets) >= 4:
            raise torch.OutOfMemoryError
        return real(log_probs, lengths, targets)

    monkeypatch.setattr(T, "ctc_loss", full_at_four)
    assert T.largest_batch(config()) == (2, True)
    assert sizes == [1, 2, 4]


def test_runs_are_never_overwritten_or_resumed_by_accident(tmp_path):
    T.train(config(steps=1), tmp_path, device="cpu")
    with pytest.raises(FileExistsError, match="--resume"):
        T.train(config(steps=1), tmp_path, device="cpu")
    with pytest.raises(ValueError, match="different config"):
        T.train(config(steps=2), tmp_path, device="cpu", resume=True)
    with pytest.raises(FileNotFoundError):
        T.train(config(), tmp_path / "new", device="cpu", resume=True)


def test_nothing_left_to_train_is_an_error(tmp_path):
    T.train(config(steps=1), tmp_path, device="cpu")
    with pytest.raises(ValueError, match="nothing to train"):
        T.train(config(steps=1), tmp_path, device="cpu", resume=True)
    with pytest.raises(ValueError, match="nothing to train"):
        T.train(config(), tmp_path / "new", device="cpu", stop_at=0)


def test_missing_device_is_an_error():
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    with pytest.raises(RuntimeError, match="not available"):
        T.pick_device("cuda")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_mps_agrees_with_cpu():
    torch.manual_seed(0)
    model = CTCModel(n_mels=20, vocab=49, channels=8, hidden=16, layers=1).eval()
    mels, lengths, targets = T.synthetic_batch(config(), "train", 0)
    grads = []
    for device in ("cpu", "mps"):
        model = model.to(device)
        model.zero_grad()
        loss = ctc_loss(*model(mels.to(device), lengths), targets)
        loss.backward()
        grads.append((loss.item(), model.conv1.weight.grad.cpu().clone()))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-4)
    torch.testing.assert_close(grads[0][1], grads[1][1], atol=1e-4, rtol=1e-3)
