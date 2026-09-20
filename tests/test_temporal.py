"""Causal ordering, memory handling and checkpoints of the temporal model. Needs PyTorch."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from transaction_risk.models import temporal  # noqa: E402

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def events(rows):
    return pd.DataFrame(
        [
            {
                "transaction_id": f"T{n:03d}",
                "source_account": source,
                "destination_account": destination,
                "timestamp": T0 + pd.Timedelta(minutes=minutes),
                "amount_minor": 1000 + 37 * n,
                "currency": "USD",
                "payment_type": "ach",
                "dataset_id": "test",
            }
            for n, (source, destination, minutes) in enumerate(rows)
        ]
    )


def model(**overrides):
    config = temporal.TemporalConfig(**overrides)
    torch.manual_seed(0)
    network = temporal._Network(config).eval()
    return temporal.TemporalModel(config, network, 3.0, 1.0, None, "temporal-test")


ROWS = [("A", "B", 0), ("B", "C", 70), ("A", "B", 140), ("C", "A", 150), ("A", "C", 260)]


def test_a_bucket_is_scored_before_it_enters_memory():
    m = model()
    base = m.score(m.stream(events(ROWS)))
    # Changing an event leaves every earlier event, and others in its own bucket, unchanged.
    changed = events(ROWS)
    changed.loc[2, "amount_minor"] = 999_999
    other = m.score(m.stream(changed))
    np.testing.assert_allclose(other[[0, 1, 3]], base[[0, 1, 3]], rtol=1e-6)
    assert not np.isclose(other[2], base[2])  # its own attributes
    assert not np.isclose(other[4], base[4])  # later: through memory and neighbours


def test_later_events_do_not_change_earlier_scores():
    m = model()
    full = m.score(m.stream(events([*ROWS, ("D", "A", 400), ("A", "D", 500)])))
    past = m.score(m.stream(events(ROWS)))
    np.testing.assert_allclose(full[: len(ROWS)], past, rtol=1e-6)


def test_memory_starts_empty_for_each_run_and_is_updated_within_one():
    m = model()
    stream = m.stream(events(ROWS))
    first = m.score(stream)
    np.testing.assert_array_equal(m.score(stream), first)
    memory = temporal.Memory(stream.accounts, m.config)
    assert not memory.state.any()
    m.score(stream, memory=memory)
    assert memory.state.any()


def test_memory_checkpoint_resumes_exactly(tmp_path):
    m = model()
    stream = m.stream(events(ROWS))
    whole = m.score(stream)
    memory = temporal.Memory(stream.accounts, m.config)
    head = m.score(stream, stop=2, memory=memory)
    torch.save(memory.snapshot(stream), tmp_path / "memory.pt")
    saved = torch.load(tmp_path / "memory.pt", weights_only=True)
    restored = temporal.Memory.restore(saved, stream)
    tail = m.score(stream, memory=restored)
    np.testing.assert_array_equal(np.where(np.isnan(head), tail, head), whole)
    assert np.isnan(tail[:2]).all()


def test_checkpoint_resumes_on_a_longer_stream_and_refuses_another_history():
    m = model()
    # D only receives before the checkpoint and pays afterwards, which renumbers the accounts.
    early = [("A", "D", 0), ("B", "C", 70)]
    later = [*early, ("D", "A", 140), ("E", "B", 200), ("C", "D", 260)]
    short, full = m.stream(events(early)), m.stream(events(later))
    memory = temporal.Memory(short.accounts, m.config)
    m.score(short, memory=memory)
    saved = memory.snapshot(short)
    resumed = m.score(full, memory=temporal.Memory.restore(saved, full))
    np.testing.assert_allclose(resumed[2:], m.score(full)[2:], rtol=1e-6)

    changed = events(later)
    changed.loc[0, "amount_minor"] = 5
    with pytest.raises(ValueError, match="different history"):
        temporal.Memory.restore(saved, m.stream(changed))
    joined = events([*early, ("A", "B", 75)])  # lands in an already scored bucket
    with pytest.raises(ValueError, match="different history"):
        temporal.Memory.restore(saved, m.stream(joined))


def test_ablations_switch_off_memory_and_time():
    stream_rows = events(ROWS)
    no_memory = model(use_memory=False)
    memory = temporal.Memory(3, no_memory.config)
    no_memory.score(no_memory.stream(stream_rows), memory=memory)
    assert not memory.state.any()
    no_time = model(use_time=False)
    assert not no_time.network.time(torch.tensor([10.0, 5000.0])).any()


def test_short_training_never_reads_labels_outside_its_masks():
    rows = [(f"A{i % 7}", f"A{(i + 1 + i % 3) % 7}", 45 * i) for i in range(160)]
    frame = events(rows)
    labels = np.array([int(i % 11 == 0) for i in range(160)])
    train_mask = np.arange(160) < 100
    validation_mask = (np.arange(160) >= 100) & (np.arange(160) < 130)
    config = temporal.TemporalConfig(max_epochs=2, step_events=32)
    flipped = np.where(train_mask | validation_mask, labels, 1 - labels)
    a, history = temporal.train_temporal_model(frame, labels, train_mask, validation_mask, config)
    b, _ = temporal.train_temporal_model(frame, flipped, train_mask, validation_mask, config)
    np.testing.assert_array_equal(a.score(a.stream(frame)), b.score(b.stream(frame)))
    assert len(history) == 2


def test_saved_model_reproduces_scores(tmp_path):
    m = model()
    frame = events(ROWS)
    m.save(tmp_path / "model.pt")
    again = temporal.TemporalModel.load(tmp_path / "model.pt")
    np.testing.assert_array_equal(again.score(again.stream(frame)), m.score(m.stream(frame)))


def test_temporal_model_joins_a_trained_run(run_dir, tmp_path):
    import shutil

    from transaction_risk import pipeline

    path = tmp_path / "run"
    shutil.copytree(run_dir, path)
    pipeline.train_temporal(path, {"max_epochs": 1})
    result = pipeline.evaluate(path)
    assert list(result["models"]) == ["rules", "tabular", "graph", "temporal"]
    predictions = pd.read_csv(path / "predictions.csv")
    rows = predictions.groupby("model")["transaction_id"].apply(set)
    assert rows["temporal"] == rows["graph"]
    assert pipeline.is_complete(path)
